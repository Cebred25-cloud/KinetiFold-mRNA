"""
gnn_encoder.py  —  KinetiFold-mRNA
L=4 edge-conditioned message-passing layers.
Output: per-node embeddings h (N,128) + mean-pooled graph embedding z (128,).
"""

import torch
import torch.nn as nn
from typing import Tuple


class MPLayer(nn.Module):
    """
    Single edge-conditioned message-passing layer.
      m_ij = MLP_msg(h_i || h_j || e_ij)
      h_i' = LN( MLP_upd(h_i || Σ m_ij) + proj(h_i) )
    """

    def __init__(self, node_dim: int, edge_dim: int, hidden: int, dropout: float = 0.2):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(node_dim, hidden, bias=False) if node_dim != hidden else nn.Identity()

    def forward(self, h: torch.Tensor,
                edge_index: torch.Tensor,
                edge_feats: torch.Tensor) -> torch.Tensor:
        N = h.size(0)
        hidden_dim = self.msg_mlp[-1].out_features

        if edge_index.size(1) == 0:
            agg = torch.zeros(N, hidden_dim, device=h.device)
        else:
            src, dst = edge_index[0], edge_index[1]
            msgs = self.msg_mlp(torch.cat([h[src], h[dst], edge_feats], dim=-1))
            agg  = torch.zeros(N, hidden_dim, device=h.device)
            agg.index_add_(0, dst, msgs)

        h_new = self.upd_mlp(torch.cat([h, agg], dim=-1))
        return self.norm(h_new + self.proj(h))


class GNNEncoder(nn.Module):
    """
    4-layer edge-conditioned MPNN.
    Input projection: node_in_dim → hidden_dim (128).
    Output: h (N,128),  z = mean_pool(h)  (128,).
    """

    def __init__(self, node_in_dim: int, edge_dim: int,
                 hidden_dim: int = 128, num_layers: int = 4, dropout: float = 0.2):
        super().__init__()
        self.input_proj = nn.Linear(node_in_dim, hidden_dim)
        self.layers = nn.ModuleList([
            MPLayer(hidden_dim, edge_dim, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        self.hidden_dim = hidden_dim

    def forward(self, node_feats: torch.Tensor,
                edge_index: torch.Tensor,
                edge_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(node_feats)
        for layer in self.layers:
            h = layer(h, edge_index, edge_feats)
        z = h.mean(dim=0)          # (hidden_dim,)
        return h, z
