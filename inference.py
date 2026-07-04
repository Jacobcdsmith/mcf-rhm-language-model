import torch
from experimental.rhm_language_model import RHMLanguageModel


class RHMInferenceEngine:
    def __init__(self, model_path="rhm_checkpoint.pt", device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        self.idx_to_char = checkpoint.get("idx_to_char", None)
        self.char_to_idx = checkpoint.get("char_to_idx", None)

        vocab_size = len(self.char_to_idx) if self.char_to_idx else 50257

        self.model = RHMLanguageModel(
            vocab_size=vocab_size,
            hidden_dim=512,
            input_dim=1296
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.summary = checkpoint.get("summary", {})

        print(f"[RHM Engine] Loaded model | CI: {self.summary.get('consciousness_index', '?')}")

    def generate(self, prompt_ids, max_steps=100, temperature=1.0):
        self.model.eval()

        with torch.no_grad():
            if len(prompt_ids.shape) == 1:
                prompt_ids = prompt_ids.unsqueeze(0)
            prompt_ids = prompt_ids.to(self.device)

            generated = prompt_ids[0].tolist()
            h = torch.zeros(1, self.model.hidden_dim, device=self.device)

            for t in range(len(generated) - 1):
                inp = prompt_ids[:, t]
                emb = self.model.token_embedding(inp)
                h, _ = self.model.rhm(emb, h)

            for _ in range(max_steps):
                inp = torch.tensor([[generated[-1]]], device=self.device)
                emb = self.model.token_embedding(inp)
                h, _ = self.model.rhm(emb, h)

                logits = self.model.projection_to_vocab(h) / temperature
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                generated.append(next_token.item())

        return generated

    def generate_text(self, prompt_str, max_steps=200, temperature=1.0):
        if self.char_to_idx is None:
            raise ValueError("No char mapping available. Train with text data first.")

        prompt_ids = [self.char_to_idx.get(c, 0) for c in prompt_str]
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)
        generated_ids = self.generate(prompt_tensor, max_steps, temperature)
        generated_text = "".join(self.idx_to_char.get(i, "?") for i in generated_ids)
        return generated_text


def interactive_session(model_path="rhm_checkpoint.pt"):
    engine = RHMInferenceEngine(model_path)
    print("\nRHM Interactive Session (type 'exit' to quit, 'status' for metrics)\n")

    while True:
        prompt = input(">> ")
        if prompt.lower() == "exit":
            break
        elif prompt.lower() == "status":
            s = engine.summary
            for k, v in s.items():
                print(f"  {k}: {v}")
            continue

        text = engine.generate_text(prompt, max_steps=200)
        print(text)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_session()
    else:
        engine = RHMInferenceEngine()
        out = engine.generate_text("ROMEO:")
        print(out)
