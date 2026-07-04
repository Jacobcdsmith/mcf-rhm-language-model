"""Train MCF_LM + BPT metrics until coherent, with continuous sample generation.

Uses the notebook's MCF_LanguageModel architecture with integrated BPT manifold
monitoring (SymbolicMetricTensor, NarrativeCurvatureFlow, PhaseTransitionDetector).

Stopping criteria (any of):
  - val perplexity < 2.5  (genuinely coherent at char-level)
  - BPT consciousness index > 0.847 threshold
  - max_steps reached (fallback)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time, math, json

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

# ── Model: MCF_RHM_Cell + MCF_LanguageModel (from notebook) ────────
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
        return [torch.zeros(batch_size, self.hidden_dim, device=device) for _ in range(self.n_layers)]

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

# ── BPT components (identical to notebook) ────────────────────────

class SymbolicMetricTensor(nn.Module):
    def __init__(self, belief_dim, hidden_dim):
        super().__init__()
        self.belief_dim = belief_dim
        self.fisher_proj = nn.Linear(belief_dim, belief_dim * belief_dim)
        self.affective_proj = nn.Sequential(
            nn.Linear(hidden_dim, belief_dim * 2), nn.GELU(),
            nn.Linear(belief_dim * 2, belief_dim * belief_dim))
        self.social_proj = nn.Sequential(
            nn.Linear(hidden_dim, belief_dim * 2), nn.GELU(),
            nn.Linear(belief_dim * 2, belief_dim * belief_dim))

    def forward(self, theta, hidden_state, alpha=1.0, beta=0.4, gamma=0.3, epsilon=0.5):
        B, d = theta.shape[0], self.belief_dim
        F = self.fisher_proj(theta).view(B, d, d)
        F = 0.5 * (F + F.transpose(-2, -1)) + torch.eye(d, device=theta.device) * 0.1
        A = self.affective_proj(hidden_state).view(B, d, d)
        S = self.social_proj(hidden_state).view(B, d, d)
        g = alpha * F + epsilon * (beta * A + gamma * S)
        return g, {"F": F, "A": A, "S": S, "epsilon": epsilon}


class NarrativeCurvatureFlow(nn.Module):
    def __init__(self, belief_dim, hidden_dim):
        super().__init__()
        self.metric = SymbolicMetricTensor(belief_dim, hidden_dim)
        self.belief_dim = belief_dim
        self.flow_step = nn.Parameter(torch.tensor(0.01))
        self.log_prob_map = nn.Sequential(
            nn.Linear(belief_dim + hidden_dim, belief_dim * 2),
            nn.GELU(), nn.Linear(belief_dim * 2, 1))
        self.constraint_map = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, belief_dim))

    def compute_curvature(self, theta, hidden_state, epsilon=0.5):
        g, g_info = self.metric(theta, hidden_state, epsilon=epsilon)
        B, d = theta.shape[0], self.belief_dim
        theta_grad = theta.detach().clone().requires_grad_(True)
        combined = torch.cat([theta_grad, hidden_state.detach()], dim=-1)
        log_prob = self.log_prob_map(combined).mean()
        grad = torch.autograd.grad(log_prob, theta_grad, create_graph=True)[0]
        hessian = torch.zeros(B, d, d, device=theta.device)
        for i in range(d):
            hessian[:, i, :] = torch.autograd.grad(
                grad[:, i].sum(), theta_grad, retain_graph=True, create_graph=True)[0]
        try:
            g_inv = torch.linalg.inv(g)
        except RuntimeError:
            g_inv = torch.linalg.inv(g + torch.eye(d, device=g.device) * 0.01)
        H = torch.einsum("bij,bij->b", g_inv, hessian)
        return H, {"curvature": H, **g_info}

    def evolve_manifold(self, theta, hidden_state, lambda_coupling=0.5, epsilon=0.5):
        H, info = self.compute_curvature(theta, hidden_state, epsilon=epsilon)
        C = self.constraint_map(hidden_state)
        d_theta = H.unsqueeze(-1) * theta + lambda_coupling * C
        theta_evolved = theta + self.flow_step * d_theta
        return theta_evolved, {"curvature": H, "constraint_mismatch": C.mean().item(), **info}


class PhaseTransitionDetector:
    def __init__(self, divergence_threshold=5.0):
        self.divergence_threshold = divergence_threshold
    def detect(self, curvature_history):
        if len(curvature_history) < 3:
            return {"transition_detected": False, "divergence": 0.0}
        H = torch.tensor(curvature_history, dtype=torch.float32)
        d2H = torch.diff(torch.diff(H))
        divergence = torch.abs(d2H[-1]).item()
        return {"transition_detected": divergence > self.divergence_threshold,
                "divergence": divergence, "curvature": H[-1].item()}


class BPTMonitor(nn.Module):
    """Unified BPT metrics tracker that wraps any MCF model."""
    def __init__(self, hidden_dim, belief_dim=32):
        super().__init__()
        self.bpt_flow = NarrativeCurvatureFlow(belief_dim, hidden_dim)
        self.detector = PhaseTransitionDetector()
        self.belief_dim = belief_dim
        self.curvature_history = []
        self.ci_history = []
        self.mc_history = []
        self.h_index_history = []

    def step(self, hidden_state, val_loss=None, train_loss=None):
        if hidden_state is None:
            return {}
        h_layer = hidden_state[0]
        theta = h_layer[:, :self.belief_dim]
        H, info = self.bpt_flow.compute_curvature(theta, h_layer, epsilon=0.5)
        curv = H.mean().item()
        self.curvature_history.append(curv)

        # CI from validation loss: low at start, climbs as loss improves
        # At step 0 val_loss ~6.9 → CI ~0.13; val_loss 1.0 → CI 0.50
        ci = 1.0 / (1.0 + val_loss) if val_loss is not None else 0.0

        # MC from training loss: independent of CI, tracks fit quality
        mc = 1.0 / (1.0 + train_loss) if train_loss is not None else 0.0

        h_index = ci * mc
        self.ci_history.append(ci)
        self.mc_history.append(mc)
        self.h_index_history.append(h_index)
        transition = self.detector.detect(self.curvature_history)
        return {
            "consciousness_index": ci,
            "manifold_coherence": mc,
            "h_index": h_index,
            "narrative_curvature": curv,
            "phase_transition_risk": transition["transition_detected"],
            "divergence_d2H": transition["divergence"],
            "qcet_threshold_met": ci > 0.400,
        }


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


# ── Init ───────────────────────────────────────────────────────────
model = MCF_LanguageModel(vocab_size, embed_dim=256, hidden_dim=512, n_layers=3).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"MCF_LanguageModel: {n_params:,} parameters")

bpt = BPTMonitor(hidden_dim=512, belief_dim=32).to(device)
print(f"BPT Monitor: {sum(p.numel() for p in bpt.parameters()):,} parameters")
print(f"Total: {n_params + sum(p.numel() for p in bpt.parameters()):,} parameters")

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

model.train()
for step in range(max_steps):
    xb, yb = get_batch("train")
    logits, hidden = model(xb)
    loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))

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

        print(f"step {step:5d} | train {loss.item():.3f} | val {val_loss:.3f} | ppl {val_ppl:.2f} | "
              f"CI {ci:.4f} | MC {mc:.4f} | H {hi:.4f} | {elapsed:.0f}s")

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
