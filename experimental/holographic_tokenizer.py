import torch
import torch.nn as nn
import torch.fft


class HolographicTokenizer(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)

        self.freq_modulator = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh()
        )

    def forward(self, token_ids):
        embeds = self.token_embedding(token_ids)

        mod = self.freq_modulator(embeds)
        holographic = embeds * (1.0 + 0.1 * mod)

        return holographic
