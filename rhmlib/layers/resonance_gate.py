import torch
import torch.nn as nn
import torch.fft


class ResonanceGate(nn.Module):
    def __init__(self, input_dim, hidden_dim, freq_bins=128):
        super().__init__()
        self.freq_bins = freq_bins
        self.hidden_dim = hidden_dim

        self.signal_proj = nn.Linear(input_dim, freq_bins)

        n_freq = freq_bins // 2 + 1

        self.mag_encoder = nn.Sequential(
            nn.Linear(n_freq, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        self.phase_encoder = nn.Sequential(
            nn.Linear(n_freq, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        self.integration = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

        self.freq_filters = nn.Parameter(torch.randn(n_freq) * 0.1)

    def forward(self, x):
        x = self.signal_proj(x)
        X_f = torch.fft.rfft(x, dim=-1)
        mag = torch.abs(X_f)
        phase = torch.angle(X_f)

        filters = torch.sigmoid(self.freq_filters)
        mag_resonant = mag * filters

        mag_feat = self.mag_encoder(mag_resonant)
        phase_feat = self.phase_encoder(phase)

        combined = torch.cat([mag_feat, phase_feat], dim=-1)
        phi = self.integration(combined)
        r = self.gate(phi)

        return r, {
            "magnitude": mag,
            "phase": phase,
            "filters": filters,
            "frequency_signature": phi
        }
