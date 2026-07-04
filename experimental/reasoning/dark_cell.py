"""DarkReasoningCell: RHM cell with parallel shadow-state exploration.

Maintains dual recurrent states:
  - Main state (h): standard GRU-style gated update
  - Shadow state (s): explores hypotheses the priority gate rejected

When main-shadow tension exceeds threshold, self-correction blends
shadow wisdom into the main path — implementing the architecture's
"track all inference paths, not just the acceptable ones" protocol.
"""

import torch
import torch.nn as nn


class DarkReasoningCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim

        # ── Main gates (standard RHM cell) ──
        self.gate_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.gate_p = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.candidate = nn.Linear(input_dim + hidden_dim, hidden_dim)

        # ── Shadow gates (dark reasoning: explore rejected paths) ──
        self.shadow_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.shadow_p = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.shadow_candidate = nn.Linear(input_dim + hidden_dim, hidden_dim)

        # ── Tension bridge ──
        self.tension = nn.Linear(hidden_dim * 2, 1)
        self.correction = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x_t, h_prev, s_prev=None):
        if s_prev is None:
            s_prev = torch.zeros_like(h_prev)

        combined = torch.cat([x_t, h_prev], dim=-1)
        combined_shadow = torch.cat([x_t, s_prev], dim=-1)

        # ── Main path (standard gate_r → gate_p → candidate) ──
        r = torch.sigmoid(self.gate_r(combined))
        p = torch.sigmoid(self.gate_p(combined))
        cand = torch.tanh(self.candidate(torch.cat([x_t, r * h_prev], dim=-1)))
        h_new = (1 - p) * h_prev + p * cand

        # ── Shadow path: explores the REJECTED update direction ──
        # Shadow uses its own gates but fed the opposite of main's priority
        sr = torch.sigmoid(self.shadow_r(combined_shadow))
        sp = torch.sigmoid(self.shadow_p(combined_shadow))
        s_cand = torch.tanh(self.shadow_candidate(torch.cat([x_t, sr * s_prev], dim=-1)))
        # Shadow takes (1 - p) fraction: what main REJECTED, shadow KEEPS
        s_new = p * s_prev + (1 - p) * s_cand

        # ── Tension: how much main and shadow disagree ──
        tension_score = torch.sigmoid(self.tension(torch.cat([h_new, s_new], dim=-1)))

        # ── Self-correction: blend shadow wisdom into main when tension is high ──
        correction = torch.tanh(self.correction(torch.cat([h_new, s_new], dim=-1)))
        h_corrected = h_new + tension_score * correction

        info = {
            "tension": tension_score.mean().item(),
            "main_norm": h_new.norm(dim=-1).mean().item(),
            "shadow_norm": s_new.norm(dim=-1).mean().item(),
            "correction_magnitude": correction.norm(dim=-1).mean().item(),
        }

        return h_corrected, s_new, info


class DarkLanguageModel(nn.Module):
    """Language model built from DarkReasoningCells.

    Extends the MCF_LanguageModel pattern with shadow-state tracking
    for dark reasoning metrics during generation.
    """

    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, n_layers=3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.cells = nn.ModuleList([
            DarkReasoningCell(embed_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(n_layers)
        ])
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.out = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, batch_size, device):
        """Return (main_states, shadow_states) — both lists of zero tensors."""
        return (
            [torch.zeros(batch_size, self.hidden_dim, device=device) for _ in range(self.n_layers)],
            [torch.zeros(batch_size, self.hidden_dim, device=device) for _ in range(self.n_layers)],
        )

    def forward(self, idx, hidden=None):
        B, T = idx.shape
        x = self.embed(idx)
        if hidden is None:
            h_list, s_list = self.init_hidden(B, idx.device)
        else:
            h_list, s_list = hidden

        outputs = []
        cell_infos = []

        for t in range(T):
            inp = x[:, t, :]
            for l, cell in enumerate(self.cells):
                inp, s_list[l], info = cell(inp, h_list[l], s_list[l])
                h_list[l] = inp
            outputs.append(inp)
            cell_infos.append(info)

        logits = self.out(torch.stack(outputs, dim=1))
        return logits, (h_list, s_list), cell_infos
