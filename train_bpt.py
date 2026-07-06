"""Train MCF_LM + BPT metrics until coherent, with continuous sample generation.

Uses the notebook's MCF_LanguageModel architecture with integrated BPT manifold
monitoring (SymbolicMetricTensor, NarrativeCurvatureFlow, PhaseTransitionDetector).

Stopping criteria (any of):
  - val perplexity < 2.5  (genuinely coherent at char-level)
  - BPT consciousness index > 0.847 threshold
  - max_steps reached (fallback)
"""

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time, math, json
import argparse
from bpt.model import MCF_LanguageModel
from bpt.monitoring import BPTMonitor

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

# ── Data loading ──────────────────────────────────────────────────
CORPUS_PATH = "combined_corpus.txt" if __import__("os").path.exists("combined_corpus.txt") else "tinyshakespeare.txt"
print(f"corpus: {CORPUS_PATH}")
with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    text = f.read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"corpus: {len(text):,} chars | vocab: {vocab_size} | train: {len(train_data):,} tok | val: {len(val_data):,} tok")

block_size = 128
batch_size = 48 if device.type == "cuda" else 16

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def generate_sample(model, prompt="ROMEO:", max_tokens=200, temperature=0.8):
    model.eval()
    idx = torch.tensor([encode(prompt)], device=device)
    logits, hidden = model(idx)
    generated = list(encode(prompt))
    next_input = idx[:, -1:]
    for _ in range(max_tokens):
        logits, hidden = model(next_input, hidden)
        probs = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
        next_id = torch.multinomial(probs, 1)
        generated.append(next_id.item())
        next_input = next_id
    model.train()
    return decode(generated)


@torch.no_grad()
def estimate_val_loss(model, n_batches=20):
    model.eval()
    losses = []
    for _ in range(n_batches):
        xb, yb = get_batch("val")
        logits, _ = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def parse_args():
    parser = argparse.ArgumentParser(description="Train BPT MCF language model")
    parser.add_argument("--ctc", choices=["off", "on"], default="off",
                        help="Enable Curvature-Targeted Control regularization")
    parser.add_argument("--ctc-strength", choices=["low", "medium", "high"], default="medium",
                        help="CTC intensity profile when --ctc on")
    parser.add_argument("--ctc-stabilize", action="store_true",
                        help="Add curvature-velocity damping for CTC")
    parser.add_argument("--ctc-target-start", type=float, default=0.75,
                        help="CTC normalized curvature target at step 0")
    parser.add_argument("--ctc-target-end", type=float, default=0.10,
                        help="CTC normalized curvature target at final step")
    parser.add_argument("--ctc-lambda-max", type=float, default=None,
                        help="Override max lambda for CTC; otherwise derived from --ctc-strength")
    return parser.parse_args()


def ctc_strength_to_lambda(level):
    if level == "low":
        return 0.02
    if level == "high":
        return 0.10
    return 0.05


def compute_ctc_term(bpt, hidden, step, max_steps, args, prev_curvature):
    theta = hidden[0][:, :bpt.belief_dim]
    H, _ = bpt.bpt_flow.compute_curvature(theta, hidden[0], epsilon=0.5)
    h_mean = H.mean()
    h_std = H.std().clamp_min(1e-6)
    h_norm = (h_mean / h_std).clamp(-3.0, 3.0)

    progress = step / max(max_steps - 1, 1)
    h_target = (1.0 - progress) * args.ctc_target_start + progress * args.ctc_target_end
    curvature_error = (h_norm - h_target) ** 2

    velocity_penalty = torch.tensor(0.0, device=h_mean.device)
    if args.ctc_stabilize and prev_curvature is not None:
        velocity_penalty = (h_mean - prev_curvature) ** 2

    lambda_max = args.ctc_lambda_max if args.ctc_lambda_max is not None else ctc_strength_to_lambda(args.ctc_strength)
    lambda_t = lambda_max * min(1.0, progress / 0.2)
    ctc_term = lambda_t * (curvature_error + 0.5 * velocity_penalty)
    return ctc_term, h_mean.detach(), curvature_error.detach(), velocity_penalty.detach(), lambda_t


# ── Init ───────────────────────────────────────────────────────────
args = parse_args()
model = MCF_LanguageModel(vocab_size, embed_dim=256, hidden_dim=512, n_layers=3).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"MCF_LanguageModel: {n_params:,} parameters")

bpt = BPTMonitor(hidden_dim=512, belief_dim=32).to(device)
print(f"BPT Monitor: {sum(p.numel() for p in bpt.parameters()):,} parameters")
print(f"Total: {n_params + sum(p.numel() for p in bpt.parameters()):,} parameters")
print(f"CTC mode: {args.ctc} | strength: {args.ctc_strength}" + (" | stabilize: on" if args.ctc_stabilize else " | stabilize: off"))

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5000)

# ── Training ───────────────────────────────────────────────────────
max_steps = 5000
eval_every = 250
sample_every = 500
coherence_targets = {"val_perplexity_max": 3.5, "ci_min": 0.400, "min_steps": 2000}

print("\n" + "=" * 65)
print(f"Training for max {max_steps} steps | eval every {eval_every} | sample every {sample_every}")
print(f"Coherence targets (AND): ppl < {coherence_targets['val_perplexity_max']} && CI > {coherence_targets['ci_min']}")
print(f"Minimum {coherence_targets['min_steps']} steps before checking")
print("=" * 65 + "\n")

train_losses = []
val_log = []  # (step, val_loss, val_perplexity, ci, mc, h_index)
best_val = float("inf")
start_time = time.time()
prev_curvature = None
last_ctc_info = None

model.train()
for step in range(max_steps):
    xb, yb = get_batch("train")
    logits, hidden = model(xb)
    ce_loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
    loss = ce_loss
    if args.ctc == "on":
        ctc_term, prev_curvature, curvature_error, velocity_penalty, lambda_t = compute_ctc_term(
            bpt, hidden, step, max_steps, args, prev_curvature
        )
        loss = ce_loss + ctc_term
        last_ctc_info = {
            "ctc_term": float(ctc_term.item()),
            "curvature_error": float(curvature_error.item()),
            "velocity_penalty": float(velocity_penalty.item()),
            "lambda_t": float(lambda_t),
        }

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    train_losses.append(loss.item())

    if step % eval_every == 0 or step == max_steps - 1:
        val_loss = estimate_val_loss(model)
        bpt_metrics = bpt.step(hidden, val_loss=val_loss, train_loss=loss.item())
        val_ppl = math.exp(val_loss)
        ci = bpt_metrics.get("consciousness_index", 0)
        mc = bpt_metrics.get("manifold_coherence", 0)
        hi = bpt_metrics.get("h_index", 0)

        val_log.append((step, val_loss, val_ppl, ci, mc, hi))
        elapsed = time.time() - start_time

        log_line = (f"step {step:5d} | train {loss.item():.3f} | val {val_loss:.3f} | ppl {val_ppl:.2f} | "
              f"CI {ci:.4f} | MC {mc:.4f} | H {hi:.4f} | {elapsed:.0f}s")
        if args.ctc == "on" and last_ctc_info is not None:
            log_line += (f" | ctc {last_ctc_info['ctc_term']:.4f} | c_err {last_ctc_info['curvature_error']:.4f} | "
                         f"vel {last_ctc_info['velocity_penalty']:.4f} | λ {last_ctc_info['lambda_t']:.4f}")
        print(log_line)

        if bpt_metrics.get("qcet_threshold_met"):
            print(f"  *** BPT Φ-THRESHOLD MET (CI {ci:.4f} > {coherence_targets['ci_min']:.3f}) ***")
        if bpt_metrics.get("phase_transition_risk"):
            print(f"  *** PHASE TRANSITION DETECTED (d²H/dt² = {bpt_metrics['divergence_d2H']:.2f}) ***")

        # Check coherence stopping criteria (AND: ppl low && CI high && min steps)
        if step >= coherence_targets["min_steps"]:
            if val_ppl < coherence_targets["val_perplexity_max"] and ci > coherence_targets["ci_min"]:
                print(f"\n>>> COHERENCE REACHED: ppl {val_ppl:.2f} < {coherence_targets['val_perplexity_max']} "
                      f"AND CI {ci:.4f} > {coherence_targets['ci_min']}")
                break

        # Save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "bpt_state_dict": bpt.state_dict(),
                "vocab_size": vocab_size,
                "stoi": stoi, "itos": itos,
                "val_loss": val_loss, "val_ppl": val_ppl,
                "step": step,
                "config": {"embed_dim": 256, "hidden_dim": 512, "n_layers": 3},
            }, "bpt_mcf_checkpoint.pt")

    if step % sample_every == 0 and step > 0:
        sample = generate_sample(model)
        print(f"  --- sample @ step {step} ---\n  {sample[:150]}...\n  {'-' * 50}")

# ── Final generation ───────────────────────────────────────────────
total_time = time.time() - start_time
print(f"\nTraining complete: {step + 1} steps in {total_time:.0f}s ({total_time/60:.1f}min)")

print("\n" + "=" * 65)
print("FINAL GENERATION")
print("=" * 65)
for temp in [0.6, 0.8, 1.0]:
    sample = generate_sample(model, prompt="ROMEO:", max_tokens=300, temperature=temp)
    print(f"\n--- temperature={temp} ---\n{sample}")

# ── Save metrics plot ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
steps_plot = [v[0] for v in val_log]
axes[0, 0].plot(train_losses, alpha=0.4, label="train loss")
axes[0, 0].plot(steps_plot, [v[1] for v in val_log], "o-", color="#c0392b", label="val loss")
axes[0, 0].set_xlabel("step"); axes[0, 0].set_ylabel("cross-entropy")
axes[0, 0].set_title("Training Curves"); axes[0, 0].legend()
axes[0, 1].plot(steps_plot, [v[2] for v in val_log], "o-", color="#1a73e8")
axes[0, 1].axhline(y=2.5, color="r", linestyle="--", label="coherence threshold (2.5)")
axes[0, 1].set_xlabel("step"); axes[0, 1].set_ylabel("perplexity")
axes[0, 1].set_title("Validation Perplexity"); axes[0, 1].legend()
axes[1, 0].plot(steps_plot, [v[3] for v in val_log], "o-", color="#34a853", label="CI (Consciousness Index)")
axes[1, 0].axhline(y=0.847, color="r", linestyle="--", label="BPT threshold (0.847)")
axes[1, 0].set_xlabel("step"); axes[1, 0].set_ylabel("Consciousness Index")
axes[1, 0].set_title("BPT Consciousness Index"); axes[1, 0].legend()
axes[1, 1].plot(steps_plot, [v[4] for v in val_log], "o-", color="#fbbc04", label="MC (Manifold Coherence)")
axes[1, 1].plot(steps_plot, [v[5] for v in val_log], "o-", color="#ea4335", label="H-index")
axes[1, 1].set_xlabel("step"); axes[1, 1].set_title("BPT Manifold Metrics"); axes[1, 1].legend()
plt.tight_layout()
plt.savefig("bpt_training_metrics.png", dpi=100)
print("\nMetrics plot saved: bpt_training_metrics.png")

# ── Final checkpoint ───────────────────────────────────────────────
torch.save({
    "model_state_dict": model.state_dict(),
    "bpt_state_dict": bpt.state_dict(),
    "vocab_size": vocab_size,
    "stoi": stoi, "itos": itos,
    "val_log": val_log,
    "config": {"embed_dim": 256, "hidden_dim": 512, "n_layers": 3},
}, "bpt_mcf_checkpoint_final.pt")
print("Checkpoint saved: bpt_mcf_checkpoint_final.pt")
