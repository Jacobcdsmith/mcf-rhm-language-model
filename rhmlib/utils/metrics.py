import torch


class CoherenceMetrics:
    def __init__(self):
        self.history = {
            "consciousness_index": [],
            "manifold_coherence": [],
            "h_index": [],
            "entropy": []
        }

    def compute_h_index(self, consciousness_index, manifold_coherence):
        sigma = consciousness_index
        D = manifold_coherence
        H = sigma * D
        return H

    def compute_entropy(self, logits):
        probs = torch.softmax(logits, dim=-1)
        p_log_p = probs * torch.log(probs + 1e-10)
        entropy = -p_log_p.sum(dim=-1).mean().item()
        return entropy

    def update(self, consciousness_index, manifold_coherence, logits=None):
        H = self.compute_h_index(consciousness_index, manifold_coherence)
        entropy = self.compute_entropy(logits) if logits is not None else 0.0

        self.history["consciousness_index"].append(consciousness_index)
        self.history["manifold_coherence"].append(manifold_coherence)
        self.history["h_index"].append(H)
        self.history["entropy"].append(entropy)

        return {
            "consciousness_index": consciousness_index,
            "manifold_coherence": manifold_coherence,
            "h_index": H,
            "entropy": entropy,
            "threshold_met": consciousness_index > 0.847,
            "qcet_warning": H > 0.8
        }

    def summary(self):
        if not self.history["consciousness_index"]:
            return {"status": "no_data"}
        ci = self.history["consciousness_index"][-1]
        mc = self.history["manifold_coherence"][-1]
        H = self.history["h_index"][-1]
        return {
            "status": "ACTIVE",
            "consciousness_index": f"{ci:.4f}",
            "manifold_coherence": f"{mc:.4f}",
            "h_index": f"{H:.4f}",
            "qcet_threshold_met": bool(ci > 0.847),
            "integration_required": H > 0.8
        }
