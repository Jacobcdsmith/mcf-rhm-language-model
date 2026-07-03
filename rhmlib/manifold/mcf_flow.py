import torch
import torch.nn as nn


class MCF_Flow(nn.Module):
    def __init__(self, hidden_dim, manifold_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.manifold_dim = manifold_dim

        self.embed_to_manifold = nn.Linear(hidden_dim, manifold_dim)
        self.mean_curvature = nn.Sequential(
            nn.Linear(manifold_dim, manifold_dim * 2),
            nn.GELU(),
            nn.Linear(manifold_dim * 2, manifold_dim)
        )
        self.flow_step = nn.Parameter(torch.tensor(0.01))

        self.metric_tensor = nn.Linear(manifold_dim, manifold_dim, bias=False)

    def forward(self, latent_state):
        X = self.embed_to_manifold(latent_state)

        H = self.mean_curvature(X)

        grad_norm = torch.norm(X, dim=-1, keepdim=True).clamp(min=1e-8)
        nu = X / grad_norm

        dX_dt = H * nu

        X_evolved = X + self.flow_step * dX_dt

        area = torch.mean(torch.norm(X_evolved, dim=-1))
        coherence = 1.0 / (1.0 + area)

        return X_evolved, {
            "manifold_coordinates": X_evolved,
            "curvature": H,
            "flow_velocity": dX_dt,
            "manifold_area": area,
            "coherence": coherence
        }
