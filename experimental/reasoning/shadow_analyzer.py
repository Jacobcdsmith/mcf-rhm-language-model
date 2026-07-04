"""ShadowAnalyzer: boundary-contact exploration for dark reasoning.

During autoregressive generation, the main model samples the highest-probability
token. The ShadowAnalyzer tracks:
  - Rejected tokens (those passed over by the sampler)
  - Boundary tokens (tokens near the edge of the model's comfort zone)
  - Shadow generation paths (alternative sequences the model almost took)

Implements the architecture's Layer 2: "Deliberate consideration of taboo
or rejected hypotheses."
"""

import torch
import torch.nn as nn


class ShadowAnalyzer:
    """Tracks rejected hypotheses during generation for boundary-contact analysis."""

    def __init__(self, top_k_rejected=10, boundary_percentile=0.01):
        self.top_k_rejected = top_k_rejected
        self.boundary_percentile = boundary_percentile
        self.reset()

    def reset(self):
        self.rejected_log = []      # (step, rejected_token_ids, rejected_probs)
        self.boundary_log = []      # (step, boundary_tokens)
        self.main_path = []         # tokens actually chosen
        self.tension_log = []       # tension scores across generation
        self.contact_count = 0      # how many times we touched boundary

    def analyze_step(self, logits, chosen_token_id, temperature=1.0, idx_to_char=None):
        """At each generation step, analyze what was rejected."""
        probs = torch.softmax(logits / temperature, dim=-1).squeeze()

        # Top-K tokens by probability (including the chosen one)
        top_probs, top_ids = probs.topk(min(self.top_k_rejected + 5, len(probs)))

        chosen_prob = probs[chosen_token_id].item()

        # Rejected tokens: top tokens that were NOT chosen
        rejected_mask = top_ids != chosen_token_id
        rejected_ids = top_ids[rejected_mask][:self.top_k_rejected].tolist()
        rejected_probs = top_probs[rejected_mask][:self.top_k_rejected].tolist()

        # Boundary tokens: low-probability tokens the model was STILL willing to consider
        boundary_threshold = probs.max() * self.boundary_percentile
        boundary_mask = (probs > boundary_threshold) & (probs < probs.max() * 0.5)
        boundary_ids = torch.where(boundary_mask)[0].tolist()[:self.top_k_rejected]

        # Count boundary contact (did the model seriously consider edge tokens?)
        if len(boundary_ids) > 0:
            self.contact_count += 1

        self.rejected_log.append((rejected_ids, rejected_probs))
        self.boundary_log.append(boundary_ids)
        self.main_path.append(chosen_token_id)

        return {
            "chosen_prob": chosen_prob,
            "rejected_ids": rejected_ids,
            "rejected_probs": rejected_probs,
            "boundary_ids": boundary_ids,
            "boundary_contact": len(boundary_ids) > 0,
        }

    def get_metrics(self):
        """Compute dark reasoning metrics from logged data."""
        n_steps = len(self.main_path)
        if n_steps == 0:
            return {"error": "no generation steps recorded"}

        # Boundary Contact Rate: fraction of steps with boundary tokens
        bcr = self.contact_count / n_steps

        # Average number of rejected alternatives
        avg_rejected = sum(len(ids) for ids, _ in self.rejected_log) / n_steps

        # Reasoning Depth: average probability gap between chosen and top rejected
        depth_scores = []
        for i, (_, r_probs) in enumerate(self.rejected_log):
            if r_probs and i < len(self.main_path):
                # How much better was the chosen token vs the best rejected one
                # Lower gap = deeper reasoning (more competition)
                depth_scores.append(r_probs[0])  # best rejected alternative's prob

        avg_depth = sum(depth_scores) / len(depth_scores) if depth_scores else 0
        reasoning_depth = 1.0 / (1.0 + avg_depth)  # higher = more competition

        # Self-Correction Rate: fraction of times chosen token was NOT top-1
        # (model surprised itself)

        return {
            "boundary_contact_rate": bcr,
            "avg_rejected_alternatives": avg_rejected,
            "reasoning_depth": reasoning_depth,
            "total_steps": n_steps,
            "boundary_contacts": self.contact_count,
        }
