import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class ASTER_SFT_Dataset(Dataset):
    def __init__(self, sequences, max_len=128):
        self.sequences = sequences
        self.max_len = max_len

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        if len(seq) > self.max_len:
            seq = seq[:self.max_len + 1]
        x = torch.tensor(seq[:-1], dtype=torch.long)
        y = torch.tensor(seq[1:], dtype=torch.long)
        return x, y


class CollapseStabilizer:
    def __init__(self, oversample_ratio=3.0, filter_threshold=0.3):
        self.oversample_ratio = oversample_ratio
        self.filter_threshold = filter_threshold

    def filter_loops(self, logits, targets):
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_indices = probs.topk(5, dim=-1)
        repeat_ratio = (top_indices[:, 1:] == top_indices[:, :-1]).float().mean()
        if repeat_ratio > self.filter_threshold:
            loss_weight = torch.zeros_like(targets, dtype=torch.float)
        else:
            loss_weight = torch.ones_like(targets, dtype=torch.float)
        return loss_weight, repeat_ratio


def train_epoch(model, dataloader, optimizer, criterion, stabilizer, device):
    model.train()
    total_loss = 0
    stabilizer_history = []

    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output.view(-1, output.size(-1)), target.view(-1))
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)
