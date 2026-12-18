"""Model 1 - Vanilla Transformer (Vaswani et al., 2017). Reference model.

Idea: every time step (24 sensor values at one moment) is one token.
200 tokens -> Transformer encoder -> average -> class.
This is how the base paper reads the signal, so its score should be close
to the base paper's (macro-F1 about 0.31).
"""
import torch
import torch.nn as nn


class VanillaTransformer(nn.Module):
    def __init__(self, n_channels=24, seq_len=200, n_classes=8,
                 d_model=64, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(n_channels, d_model)                       # 24 values -> 64
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))         # learned position
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

    def forward(self, x):                     # x: (batch, 200, 24)
        h = self.embed(x) + self.pos
        h = self.encoder(h)                   # (batch, 200, 64)
        return self.head(h.mean(dim=1))       # (batch, 8)
