"""Generate from a BPT MCF checkpoint (bpt_mcf_checkpoint_final.pt).

    python inference_bpt.py                          # default prompt, temp=0.8
    python inference_bpt.py --interactive            # REPL with status/exit
    python inference_bpt.py --temperature 0.6        # lower temperature
    python inference_bpt.py --prompt "The Kybalion:" # custom seed
    python inference_bpt.py --max-tokens 500         # longer output
    python inference_bpt.py --checkpoint other.pt    # specific checkpoint
"""

import torch
import torch.nn as nn
import argparse, sys


# ── Model (identical to train_bpt.py) ────────────────────────────────

class MCF_RHM_Cell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gate_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.gate_p = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.candidate = nn.Linear(input_dim + hidden_dim, hidden_dim)

    def forward(self, x_t, h_prev):
        combined = torch.cat([x_t, h_prev], dim=-1)
        r = torch.sigmoid(self.gate_r(combined))
        p = torch.sigmoid(self.gate_p(combined))
        cand = torch.tanh(self.candidate(torch.cat([x_t, r * h_prev], dim=-1)))
        return (1 - p) * h_prev + p * cand


class MCF_LanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, n_layers=3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.cells = nn.ModuleList([
            MCF_RHM_Cell(embed_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(n_layers)
        ])
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.out = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, batch_size, device):
        return [torch.zeros(batch_size, self.hidden_dim, device=device)
                for _ in range(self.n_layers)]

    def forward(self, idx, hidden=None):
        B, T = idx.shape
        x = self.embed(idx)
        if hidden is None:
            hidden = self.init_hidden(B, idx.device)
        outputs = []
        for t in range(T):
            inp = x[:, t, :]
            for l, cell in enumerate(self.cells):
                hidden[l] = cell(inp, hidden[l])
                inp = hidden[l]
            outputs.append(inp)
        logits = self.out(torch.stack(outputs, dim=1))
        return logits, hidden


# ── Engine ───────────────────────────────────────────────────────────

class BPTInferenceEngine:
    def __init__(self, checkpoint_path, device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.stoi = ckpt["stoi"]
        self.itos = ckpt["itos"]
        self.vocab_size = ckpt["vocab_size"]

        cfg = ckpt.get("config", {})
        self.model = MCF_LanguageModel(
            vocab_size=self.vocab_size,
            embed_dim=cfg.get("embed_dim", 256),
            hidden_dim=cfg.get("hidden_dim", 512),
            n_layers=cfg.get("n_layers", 3),
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.step = ckpt.get("step", "?")
        self.val_ppl = ckpt.get("val_ppl", None)
        self.val_loss = ckpt.get("val_loss", None)

        print(f"[BPT Engine] step={self.step}  |  "
              f"ppl={self.val_ppl:.2f}" if self.val_ppl else f"[BPT Engine] step={self.step}")

    def encode(self, s):
        return [self.stoi.get(c, 0) for c in s]

    def decode(self, ids):
        return "".join(self.itos.get(i, "?") for i in ids)

    @torch.no_grad()
    def generate(self, prompt_str, max_tokens=200, temperature=1.0):
        prompt_ids = self.encode(prompt_str)
        idx = torch.tensor([prompt_ids], device=self.device)

        logits, hidden = self.model(idx)
        generated = list(prompt_ids)

        next_input = idx[:, -1:]
        for _ in range(max_tokens):
            logits, hidden = self.model(next_input, hidden)
            probs = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
            next_id = torch.multinomial(probs, 1)
            generated.append(next_id.item())
            next_input = next_id

        return self.decode(generated)


# ── CLI ──────────────────────────────────────────────────────────────

def interactive(engine):
    print("\nBPT Interactive Session   type  status  or  exit\n")
    while True:
        try:
            p = input(">> ")
        except (EOFError, KeyboardInterrupt):
            break
        if p.lower() == "exit":
            break
        if p.lower() == "status":
            ppl_str = f"{engine.val_ppl:.2f}" if engine.val_ppl is not None else "?"
            loss_str = f"{engine.val_loss:.3f}" if engine.val_loss is not None else "?"
            print(f"  step: {engine.step}")
            print(f"  val ppl: {ppl_str}")
            print(f"  val loss: {loss_str}")
            print(f"  vocab: {engine.vocab_size}")
            continue
        text = engine.generate(p if p.strip() else " ", max_tokens=200, temperature=0.8)
        print(text)


def main():
    parser = argparse.ArgumentParser(description="BPT MCF inference")
    parser.add_argument("--checkpoint", default="bpt_mcf_checkpoint_final.pt")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--interactive", "-i", action="store_true")
    args = parser.parse_args()

    engine = BPTInferenceEngine(args.checkpoint)

    if args.interactive:
        interactive(engine)
    else:
        prompt = args.prompt or "ROMEO:"
        text = engine.generate(prompt, max_tokens=args.max_tokens,
                               temperature=args.temperature)
        print(text)


if __name__ == "__main__":
    main()
