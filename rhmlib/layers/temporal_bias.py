import torch
import torch.nn as nn


class TemporalBias(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.tau_network = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

        self.time_embed = nn.Embedding(1024, hidden_dim)

        self.register_buffer('step_counter', torch.zeros(1, dtype=torch.long))

    def forward(self, state):
        batch = state.shape[0]
        step = self.step_counter.item()
        t_embed = self.time_embed(
            torch.full((batch,), min(step, 1023), dtype=torch.long, device=state.device)
        )

        combined = state + t_embed

        tau = self.tau_network(combined)

        self.step_counter += 1

        return tau, {
            "temporal_distortion": tau,
            "internal_step": step,
            "biased_state": combined
        }

    def reset(self):
        self.step_counter.zero_()
