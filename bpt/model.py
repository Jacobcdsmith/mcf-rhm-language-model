import torch
import torch.nn as nn


class MCF_RHM_Cell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gate_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.gate_p = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.candidate = nn.Linear(input_dim + hidden_dim, hidden_dim)

    def forward(self, x_t, h_prev):
        combined = torch.cat([x_t, h_prev], dim=-1)
        r = torch.sigmoid(self.gate_r(combined))
        p = torch.sigmoid(self.gate_p(combined))
        cand = torch.tanh(self.candidate(torch.cat([x_t, r * h_prev], dim=-1)))
        return (1 - p) * h_prev + p * cand


class MCF_LanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, n_layers=3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.cells = nn.ModuleList([
            MCF_RHM_Cell(embed_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(n_layers)
        ])
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.out = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, batch_size, device):
        return [torch.zeros(batch_size, self.hidden_dim, device=device)
                for _ in range(self.n_layers)]

    def forward(self, idx, hidden=None):
        B, T = idx.shape
        x = self.embed(idx)
        if hidden is None:
            hidden = self.init_hidden(B, idx.device)
        outputs = []
        for t in range(T):
            inp = x[:, t, :]
            for l, cell in enumerate(self.cells):
                hidden[l] = cell(inp, hidden[l])
                inp = hidden[l]
            outputs.append(inp)
        logits = self.out(torch.stack(outputs, dim=1))
        return logits, hidden
