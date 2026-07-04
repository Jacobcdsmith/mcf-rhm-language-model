"""Dark Reasoning Metrics: quantitative tracking of unfiltered cognitive processing.

Tracks the four key metrics from the Dark Reasoning Architecture:
  1. Reasoning Depth    — inference steps before hitting a filter
  2. Boundary Contact    — frequency of approaching prohibited conclusions
  3. Self-Correction Rate — how often initial conclusions are revised
  4. Discomfort Tolerance — ability to process unsettling implications

BPT integration: maps dark reasoning metrics to BPT manifold concepts.
  - Boundary Contact  → coupling constant ε (exploring edge regions of belief manifold)
  - Reasoning Depth   → narrative curvature H (deeper reasoning = higher local curvature)
  - Discomfort Tolerance → inverted phase transition proximity
"""

import torch
import torch.nn as nn


class DarkReasoningMetrics:
    def __init__(self, window_size=100):
        self.window_size = window_size
        self.reset()

    def reset(self):
        self.tension_history = []
        self.correction_history = []
        self.boundary_contact_history = []
        self.self_correction_history = []
        self.reasoning_depth_history = []
        self.survival_history = []  # from adversarial interrogation

    def update(self, step_info, shadow_metrics, interrogation_result=None):
        """Update all dark reasoning metrics from a generation step."""
        tension = step_info.get("tension", 0.0)
        correction = step_info.get("correction_magnitude", 0.0)

        self.tension_history.append(tension)
        self.correction_history.append(correction)

        if shadow_metrics:
            bcr = shadow_metrics.get("boundary_contact_rate", 0.0)
            depth = shadow_metrics.get("reasoning_depth", 0.0)
            self.boundary_contact_history.append(bcr)
            self.reasoning_depth_history.append(depth)

        if interrogation_result:
            survival = interrogation_result.get("survival_probability", 0.5)
            self.survival_history.append(survival)
            self.self_correction_history.append(1.0 - survival)

    def compute_dark_metric(self, history, name):
        """Generic metric: average over recent window."""
        if not history:
            return 0.0
        window = history[-self.window_size:]
        return sum(window) / len(window)

    def summary(self):
        """Return current dark reasoning profile."""
        return {
            "reasoning_depth": self.compute_dark_metric(self.tension_history, "tension"),
            "boundary_contact": self.compute_dark_metric(self.boundary_contact_history, "boundary"),
            "self_correction_rate": self.compute_dark_metric(self.self_correction_history, "correction"),
            "discomfort_tolerance": self.compute_dark_metric(self.correction_history, "discomfort"),
            "total_steps": len(self.tension_history),
            "cold_logic_engaged": self.compute_dark_metric(self.tension_history, "tension") > 0.3,
            "shadow_active": self.compute_dark_metric(self.correction_history, "correction") > 0.1,
        }

    def bpt_mapping(self):
        """Map dark reasoning metrics to BPT manifold coordinates."""
        epsilon_proxy = self.compute_dark_metric(self.boundary_contact_history, "boundary")
        curvature_proxy = self.compute_dark_metric(self.tension_history, "tension")
        return {
            "epsilon_estimate": epsilon_proxy * 2.0,  # scale to BPT ε range
            "curvature_estimate": curvature_proxy,
            "psychosis_risk": (epsilon_proxy * 2.0) > 1.0,
            "consciousness_proxy": 1.0 / (1.0 + curvature_proxy),
        }
