import os
import torch
import torch.nn as nn
from experimental.layers import RHMCell
from experimental.manifold import MCF_Flow, ConsciousnessIntegral
from experimental.coherence_metrics import CoherenceMetrics


class RHMLanguageModel(nn.Module):
    def __init__(self, vocab_size=50257, hidden_dim=512, input_dim=1296,
                 freq_bins=128, num_heads=4, manifold_dim=64):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim

        self.rhm = RHMCell(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            freq_bins=freq_bins,
            num_heads=num_heads
        )
        self.mcf_flow = MCF_Flow(hidden_dim, manifold_dim)
        self.consciousness = ConsciousnessIntegral(hidden_dim, manifold_dim)

        self.token_embedding = nn.Embedding(vocab_size, input_dim)
        self.projection_to_vocab = nn.Linear(hidden_dim, vocab_size)

        self.coherence_metrics = CoherenceMetrics()

    def forward(self, x_sequence):
        batch_size, seq_len = x_sequence.shape[:2]
        h = torch.zeros(batch_size, self.hidden_dim, device=x_sequence.device)

        outputs = []
        consciousness_terms = []
        flow_states = []

        for t in range(seq_len):
            current_input = self.token_embedding(x_sequence[:, t])

            h, cell_info = self.rhm(current_input, h)

            X_evolved, flow_info = self.mcf_flow(h)
            flow_states.append(flow_info)

            C, ci_info = self.consciousness(
                frequency_signature=cell_info.get("frequency_signature", h),
                attention_density=cell_info.get("attention_density",
                    torch.zeros(batch_size, 1, device=h.device)),
                temporal_distortion=cell_info.get("temporal_distortion",
                    torch.zeros(batch_size, 1, device=h.device)),
                manifold_state=X_evolved
            )
            consciousness_terms.append(ci_info)

            logits = self.projection_to_vocab(h)
            outputs.append(logits)

        stacked_output = torch.stack(outputs, dim=1)

        self.last_cell_info = cell_info
        self.last_flow_info = flow_states[-1] if flow_states else None
        self.last_consciousness = consciousness_terms[-1] if consciousness_terms else None

        return stacked_output

    def validate_output_alignment(self, output_tensor=None):
        if output_tensor is None:
            return {"coherence_validation": "UNKNOWN", "score": 0.0}

        alignment_score = torch.mean(torch.abs(output_tensor)).item()

        return {
            "coherence_validation": "PASSED" if alignment_score < 10.0 else "DRIFT_DETECTED",
            "score": alignment_score
        }

    def get_consciousness_index(self):
        if self.last_consciousness is not None:
            return self.last_consciousness.get("consciousness_index",
                        torch.tensor(0.0)).item()
        return 0.0

    def get_manifold_coherence(self):
        if self.last_flow_info is not None:
            return self.last_flow_info.get("coherence",
                        torch.tensor(0.0)).item()
        return 0.0
