import torch
import torch.nn as nn


class PriorityGate(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.measurement_proj = nn.Linear(hidden_dim, 1)

        self.collapse_gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid()
        )

        self.stress_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, combined_input, prev_state):
        p = self.collapse_gate(combined_input)

        state_expanded = prev_state.unsqueeze(1)
        attended, attn_weights = self.attention(state_expanded, state_expanded, state_expanded)
        attended = attended.squeeze(1)

        p_attended = p * attended

        stress = self.stress_proj(p_attended)
        attention_density = self.measurement_proj(p_attended)

        return p, {
            "priority": p_attended,
            "attention_density": attention_density,
            "stress": stress,
            "attention_weights": attn_weights
        }
