import torch
import torch.nn as nn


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

        ci = 1.0 / (1.0 + val_loss) if val_loss is not None else 0.0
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
