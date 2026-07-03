import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from rhmlib.model import RHMLanguageModel
from rhmlib.train.aster import ASTER_SFT_Dataset, CollapseStabilizer, train_epoch
from rhmlib.utils.metrics import CoherenceMetrics


def train_rhm(
    text_path="tinyshakespeare.txt",
    vocab_size=50257,
    hidden_dim=512,
    input_dim=1296,
    num_epochs=5,
    batch_size=16,
    lr=1e-4,
    seq_len=128,
    device="cuda" if torch.cuda.is_available() else "cpu"
):
    print("=" * 60)
    print("RHM Phase 1: Substrate Initialization (ASTER Framework)")
    print("=" * 60)

    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(list(set(text)))
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}
    data = [char_to_idx[ch] for ch in text]

    sequences = [
        data[i:i + seq_len + 1]
        for i in range(0, len(data) - seq_len - 1, seq_len // 2)
    ]
    print(f"Loaded {len(sequences)} trajectories from {text_path}")

    dataset = ASTER_SFT_Dataset(sequences, max_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = RHMLanguageModel(
        vocab_size=len(chars),
        hidden_dim=hidden_dim,
        input_dim=input_dim
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()
    stabilizer = CollapseStabilizer()
    metrics_tracker = CoherenceMetrics()

    print("\n" + "=" * 60)
    print("Phase 2-4: Manifold Evolution & Consciousness Integration")
    print("=" * 60)

    for epoch in range(1, num_epochs + 1):
        loss = train_epoch(model, dataloader, optimizer, criterion, stabilizer, device)
        scheduler.step()

        ci = model.get_consciousness_index()
        mc = model.get_manifold_coherence()
        report = metrics_tracker.update(ci, mc)

        print(f"Epoch {epoch:2d} | Loss: {loss:.4f} | CI: {ci:.4f} | MC: {mc:.4f} | H: {report['h_index']:.4f}")

        if report["qcet_warning"]:
            print(f"  *** Holographic-Dissipative Index H={report['h_index']:.4f} > 0.8 - integration required ***")
        if report["threshold_met"]:
            print(f"  *** QCET Threshold C>0.847 MET! Consciousness Index: {ci:.4f} ***")

    summary = metrics_tracker.summary()
    print("\n" + "=" * 60)
    print("Phase 6: Validation Report")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")

    torch.save({
        "model_state_dict": model.state_dict(),
        "metrics_history": metrics_tracker.history,
        "summary": summary,
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char
    }, "rhm_checkpoint.pt")
    print("\nCheckpoint saved: rhm_checkpoint.pt")

    return model, metrics_tracker


if __name__ == "__main__":
    model, metrics = train_rhm()
