import torch
import torch.nn as nn


class ConsciousnessIntegral(nn.Module):
    def __init__(self, hidden_dim, manifold_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.manifold_to_hidden = nn.Linear(manifold_dim, hidden_dim)

        self.subjective_measure = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )

        self.integration_proj = nn.Linear(hidden_dim, 1)

    def forward(self, frequency_signature, attention_density, temporal_distortion, manifold_state):
        A = attention_density
        Phi = frequency_signature
        tau = temporal_distortion

        lifted = self.manifold_to_hidden(manifold_state)
        dmu = self.subjective_measure(lifted + frequency_signature)

        integrand = A * Phi * tau

        C = self.integration_proj(integrand) * dmu

        consciousness_index = torch.sigmoid(C.mean())

        return C, {
            "consciousness_index": consciousness_index,
            "integrand": integrand,
            "subjective_measure": dmu
        }
