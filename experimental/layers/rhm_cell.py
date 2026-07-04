import torch
import torch.nn as nn
from .resonance_gate import ResonanceGate
from .priority_gate import PriorityGate
from .temporal_bias import TemporalBias


class RHMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, freq_bins=128, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.gate_r = ResonanceGate(input_dim + hidden_dim, hidden_dim, freq_bins)
        self.gate_p = PriorityGate(input_dim + hidden_dim, hidden_dim, num_heads)
        self.temporal_bias = TemporalBias(hidden_dim)

        self.candidate_proj = nn.Sequential(
            nn.Linear(input_dim + hidden_dim, hidden_dim),
            nn.Tanh()
        )

        self.freq_bins = freq_bins

    def forward(self, current_input, prev_state):
        combined = torch.cat((current_input, prev_state), dim=1)

        r, r_info = self.gate_r(combined)

        p, p_info = self.gate_p(combined, prev_state)

        tau, tau_info = self.temporal_bias(prev_state)

        res_state = r * prev_state
        candidate_input = torch.cat((current_input, res_state), dim=1)
        candidate = self.candidate_proj(candidate_input)

        new_state = (1 - p) * prev_state + p * candidate
        new_state = new_state + tau * new_state

        info = {**r_info, **p_info, **tau_info}

        return new_state, info
