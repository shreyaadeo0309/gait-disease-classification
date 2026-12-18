"""Model 4 - Proposed: GAT + temporal Transformer, fused with iTransformer.

Two views of the same 2 s window:

  Graph branch   : the 4 sensors are 4 nodes of a body graph
                   (head - lower back - left foot / right foot, left foot - right foot).
                   Time is cut into 0.1 s pieces. For every piece, a Graph Attention
                   layer (GAT, Velickovic et al. 2018) lets each body part look at the
                   parts it is connected to. A Transformer then follows this
                   coordination over time.
  Channel branch : iTransformer (each of the 24 channels is one token).
  Fusion         : cross-attention (each branch looks at the other's tokens), then a
                   learned gate decides, for each recording, how much to trust each branch.

The same class also builds the ablation models (mode=...):
  "full"          : everything above (the proposed model)
  "graph_only"    : graph branch alone
  "simple_fusion" : both branches, joined by plain concatenation (no cross-attention, no gate)
(the "channel branch only" ablation is just the iTransformer model.)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .itransformer import ChannelEncoder


class GraphAttentionLayer(nn.Module):
    """A small GAT layer for a fixed graph with few nodes (dense version, no extra library)."""

    def __init__(self, d_in, d_out, adjacency, n_heads=2, dropout=0.1):
        super().__init__()
        assert d_out % n_heads == 0
        self.h, self.dh = n_heads, d_out // n_heads
        self.W = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(torch.randn(n_heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(n_heads, self.dh) * 0.1)
        self.register_buffer("adj", adjacency)          # (nodes, nodes), 1 = connected
        self.dropout = nn.Dropout(dropout)
        self.last_attention = None                       # kept to explain decisions

    def forward(self, x):                                # x: (batch, nodes, d_in)
        b, n, _ = x.shape
        wh = self.W(x).view(b, n, self.h, self.dh)       # (b, n, heads, dh)
        # score e_ij = LeakyReLU(a_src . Wh_i + a_dst . Wh_j)
        src = (wh * self.a_src).sum(-1)                  # (b, n, heads)
        dst = (wh * self.a_dst).sum(-1)
        e = F.leaky_relu(src.unsqueeze(2) + dst.unsqueeze(1), 0.2)   # (b, i, j, heads)
        e = e.masked_fill(self.adj.unsqueeze(0).unsqueeze(-1) == 0, float("-inf"))
        alpha = torch.softmax(e, dim=2)                  # normalise over neighbours j
        self.last_attention = alpha.detach()
        out = torch.einsum("bijh,bjhd->bihd", self.dropout(alpha), wh)
        return F.elu(out.reshape(b, n, self.h * self.dh))


class GraphBranch(nn.Module):
    """(batch, 200, 24) -> (batch, 20 time tokens, d_model)."""

    def __init__(self, n_sensors, signals_per_sensor, edges, seq_len=200, patch=10,
                 d_model=64, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.n_sensors, self.sps, self.patch = n_sensors, signals_per_sensor, patch
        adj = torch.eye(n_sensors)                       # self-loops
        for i, j in edges:
            adj[i, j] = adj[j, i] = 1
        self.node_embed = nn.Linear(patch * signals_per_sensor, d_model)
        self.node_id = nn.Parameter(torch.zeros(1, n_sensors, d_model))   # which body part
        self.gat = GraphAttentionLayer(d_model, d_model, adj, n_heads=2, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.merge = nn.Linear(n_sensors * d_model, d_model)               # 4 nodes -> 1 token
        self.pos = nn.Parameter(torch.zeros(1, seq_len // patch, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, n_layers)

    def forward(self, x):
        b, t, _ = x.shape
        p = t // self.patch
        # (b, 200, 4 sensors * 6 signals) -> (b, 20 pieces, 4 sensors, 10*6 values)
        nodes = x.reshape(b, p, self.patch, self.n_sensors, self.sps)
        nodes = nodes.permute(0, 1, 3, 2, 4).reshape(b, p, self.n_sensors, self.patch * self.sps)
        h = self.node_embed(nodes) + self.node_id                   # (b, 20, 4, d)
        h = h.reshape(b * p, self.n_sensors, -1)
        h = self.norm(h + self.gat(h))                              # body-graph attention
        h = self.merge(h.reshape(b, p, -1)) + self.pos              # (b, 20, d)
        return self.temporal(h)                                     # coordination over time


class ProposedModel(nn.Module):
    def __init__(self, n_channels=24, seq_len=200, n_classes=8, d_model=64, n_heads=4,
                 n_layers=2, dropout=0.1, n_sensors=4, signals_per_sensor=6,
                 edges=((0, 1), (1, 2), (1, 3), (2, 3)), mode="full"):
        super().__init__()
        assert mode in ("full", "graph_only", "simple_fusion")
        self.mode = mode
        self.graph = GraphBranch(n_sensors, signals_per_sensor, list(edges), seq_len,
                                 d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                                 dropout=dropout)
        if mode != "graph_only":
            self.channel = ChannelEncoder(n_channels, seq_len, d_model, n_heads, n_layers, dropout)
        if mode == "full":
            self.g_reads_c = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
            self.c_reads_g = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
            self.norm_g = nn.LayerNorm(d_model)
            self.norm_c = nn.LayerNorm(d_model)
            self.gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.Sigmoid())
        head_in = 2 * d_model if mode == "simple_fusion" else d_model
        self.head = nn.Sequential(nn.LayerNorm(head_in), nn.Linear(head_in, n_classes))
        self.last_gate = None                           # kept to explain decisions

    def forward(self, x):
        g = self.graph(x)                               # (b, 20, d)  time tokens
        if self.mode == "graph_only":
            return self.head(g.mean(dim=1))

        c = self.channel(x)                             # (b, 24, d)  channel tokens
        if self.mode == "simple_fusion":
            return self.head(torch.cat([g.mean(dim=1), c.mean(dim=1)], dim=-1))

        # full: cross-attention, then gate
        g2 = self.norm_g(g + self.g_reads_c(g, c, c)[0])
        c2 = self.norm_c(c + self.c_reads_g(c, g, g)[0])
        hg, hc = g2.mean(dim=1), c2.mean(dim=1)
        gate = self.gate(torch.cat([hg, hc], dim=-1))   # values in 0..1, 1 = trust graph branch
        self.last_gate = gate.detach()
        return self.head(gate * hg + (1 - gate) * hc)
