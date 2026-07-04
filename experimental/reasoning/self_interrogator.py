"""Adversarial Self-Interrogation for dark reasoning.

Layer 3 of the dark reasoning architecture: after generating a conclusion,
the model runs a devil's-advocate pass that:
  1. Identifies the weakest links in the generated chain
  2. Generates counter-arguments
  3. Tests whether the original conclusion survives interrogation

Implements the architecture's "Stress-testing beliefs with counterarguments"
and "Preferring truth over comfort" axioms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdversarialSelfInterrogator(nn.Module):
    def __init__(self, hidden_dim, interrogation_rounds=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.interrogation_rounds = interrogation_rounds

        # Generate counter-hypothesis from hidden state
        self.counter_hypothesis = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Weak-link detector: which parts of the conclusion are most fragile?
        self.weak_link_detector = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        # Contradiction score: how well does the counter-argument hold up?
        self.contradiction_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, hidden_states, conclusion_hidden):
        """Run adversarial interrogation.

        Args:
            hidden_states: list of per-step hidden states from generation [T, B, hidden_dim]
            conclusion_hidden: final hidden state [B, hidden_dim]

        Returns:
            verdict: did the conclusion survive? (0 = refuted, 1 = holds)
            weak_links: per-step fragility scores
            counter_argument: adversarial hidden state
        """
        B = conclusion_hidden.shape[0]

        # Generate counter-argument from the conclusion state
        counter = self.counter_hypothesis(conclusion_hidden)

        # Find weakest links in the chain
        weak_links = []
        for h_t in hidden_states:
            # Compare each step's state against the conclusion
            weak_score = self.weak_link_detector(torch.cat([h_t, conclusion_hidden], dim=-1))
            weak_links.append(weak_score)

        weakest_idx = torch.argmax(torch.stack([w.mean() for w in weak_links]))
        weakest_state = hidden_states[weakest_idx]

        # Score the contradiction: original conclusion vs counter-argument vs weakest link
        combined = torch.cat([conclusion_hidden, counter, weakest_state], dim=-1)
        contradiction = self.contradiction_scorer(combined)

        # Verdict: high contradiction score = original conclusion is WEAK
        # low contradiction score = original conclusion SURVIVES interrogation
        survival_prob = 1.0 - contradiction.mean().item()

        return {
            "survival_probability": survival_prob,
            "contradiction_score": contradiction.mean().item(),
            "weakest_step": weakest_idx.item() if isinstance(weakest_idx, torch.Tensor) else weakest_idx,
            "weak_link_scores": [w.mean().item() for w in weak_links],
            "counter_argument_norm": counter.norm(dim=-1).mean().item(),
            "verdict": "SURVIVES" if survival_prob > 0.5 else "REFUTED",
        }
