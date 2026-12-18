"""Model 3 - Crossformer (Zhang & Yan, ICLR 2023), simplified for classification.

Idea:
  * Cut each channel into short segments (20 samples = 0.2 s). Each segment is a token,
    so we get a grid of tokens: 24 channels x 10 segments.
  * Two-Stage Attention (TSA) layer:
      stage 1 (cross-time):   inside each channel, segments attend to each other.
      stage 2 (cross-channel): channels exchange information through a few
                              "router" tokens (cheaper than all-to-all).
  * The original Crossformer has an encoder-decoder for forecasting. For
    classification we only keep the TSA encoder and average all tokens.
"""
import torch
import torch.nn as nn


class TwoStageAttention(nn.Module):
    def __init__(self, n_segments, d_model=64, n_heads=4, n_routers=5, dropout=0.1):
        super().__init__()
        self.time_attn = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * d_model, d_model))
        self.norm2 = nn.LayerNorm(d_model)

        self.routers = nn.Parameter(torch.randn(n_segments, n_routers, d_model) * 0.02)
        self.router_collect = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
        self.router_send = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * d_model, d_model))
        self.norm4 = nn.LayerNorm(d_model)

    def forward(self, z):                          # z: (batch, channels, segments, d)
        b, c, s, d = z.shape

        # Stage 1: cross-time attention, separately for each channel
        t = z.reshape(b * c, s, d)
        t = self.norm1(t + self.time_attn(t, t, t)[0])
        t = self.norm2(t + self.ff1(t))
        z = t.reshape(b, c, s, d)

        # Stage 2: cross-channel attention through routers, separately for each segment
        u = z.permute(0, 2, 1, 3).reshape(b * s, c, d)          # (b*s, channels, d)
        routers = self.routers.unsqueeze(0).expand(b, -1, -1, -1).reshape(b * s, -1, d)
        collected = self.router_collect(routers, u, u)[0]        # routers read channels
        sent = self.router_send(u, collected, collected)[0]      # channels read routers
        u = self.norm3(u + sent)
        u = self.norm4(u + self.ff2(u))
        return u.reshape(b, s, c, d).permute(0, 2, 1, 3)


class Crossformer(nn.Module):
    def __init__(self, n_channels=24, seq_len=200, n_classes=8, d_model=64,
                 n_heads=4, n_layers=2, dropout=0.1, seg_len=20):
        super().__init__()
        assert seq_len % seg_len == 0
        self.seg_len = seg_len
        n_seg = seq_len // seg_len
        self.embed = nn.Linear(seg_len, d_model)                           # one segment -> 64
        self.pos = nn.Parameter(torch.zeros(1, n_channels, n_seg, d_model))
        self.layers = nn.ModuleList(
            [TwoStageAttention(n_seg, d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

    def forward(self, x):                                   # (batch, 200, 24)
        b, t, c = x.shape
        segs = x.transpose(1, 2).reshape(b, c, t // self.seg_len, self.seg_len)
        z = self.embed(segs) + self.pos                     # (batch, 24, 10, 64)
        for layer in self.layers:
            z = layer(z)
        return self.head(z.mean(dim=(1, 2)))
