"""Model 2 - iTransformer (Liu et al., ICLR 2024). Also the "channel branch" of our model.

Idea: "inverted" Transformer. Each CHANNEL (its whole 2 s signal) is one token.
24 tokens -> attention learns which channels move together -> class.
"""
import torch.nn as nn


class ChannelEncoder(nn.Module):
    """Turns (batch, 200, 24) into 24 channel tokens of size d_model."""

    def __init__(self, n_channels=24, seq_len=200, d_model=64, n_heads=4,
                 n_layers=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(seq_len, d_model)    # whole series of one channel -> 64
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)

    def forward(self, x):                   # x: (batch, 200, 24)
        tokens = self.embed(x.transpose(1, 2))      # (batch, 24, 64)
        return self.encoder(tokens)                 # (batch, 24, 64)


class ITransformer(nn.Module):
    def __init__(self, n_channels=24, seq_len=200, n_classes=8,
                 d_model=64, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.channels = ChannelEncoder(n_channels, seq_len, d_model, n_heads, n_layers, dropout)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

    def forward(self, x):
        return self.head(self.channels(x).mean(dim=1))
