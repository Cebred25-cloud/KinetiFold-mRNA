"""
recurrent.py  —  KinetiFold-mRNA
GRU/LSTM recurrent state module + StructureHead + TrajectoryHead.

  s_t  = GRU(z_t, s_{t-1})                     s_t ∈ R^256
  ctx  = [z_t || s_t]                           ctx ∈ R^384
  P_t  = StructureHead(h_t, ctx)                (N,N) contact probs
  d_t  = TrajectoryHead(h_t, ctx)               (N,)  SHAPE deltas
"""

import torch
import torch.nn as nn
from typing import Union, Tuple


class RecurrentStateModule(nn.Module):
    """GRU (default) or LSTM cell that carries folding memory across steps."""

    def __init__(self, input_dim: int = 128, hidden_dim: int = 256, cell: str = 'gru'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell_type  = cell.lower()
        if self.cell_type == 'gru':
            self.rnn = nn.GRUCell(input_dim, hidden_dim)
        elif self.cell_type == 'lstm':
            self.rnn = nn.LSTMCell(input_dim, hidden_dim)
        else:
            raise ValueError(f"cell must be 'gru' or 'lstm'")

    def zero_state(self, device: torch.device):
        h = torch.zeros(1, self.hidden_dim, device=device)
        if self.cell_type == 'lstm':
            return (h, torch.zeros_like(h))
        return h

    def forward(self, z: torch.Tensor, state):
        """z: (1, input_dim).  Returns new state (same shape as input state)."""
        if self.cell_type == 'gru':
            return self.rnn(z, state)
        else:
            h, c = self.rnn(z, state)
            return (h, c)

    def get_h(self, state) -> torch.Tensor:
        """Extract h vector from state (handles GRU/LSTM difference)."""
        if self.cell_type == 'lstm':
            return state[0].squeeze(0)
        return state.squeeze(0)


class StructureHead(nn.Module):
    """
    Predicts (N,N) contact probability matrix.
    pair_repr_ij = MLP(h_i || h_j || ctx)  →  sigmoid scalar
    Matrix is symmetrised; diagonal zeroed.
    """

    def __init__(self, node_dim: int = 128, ctx_dim: int = 384,
                 hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + ctx_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, h: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """h: (N, node_dim)  ctx: (ctx_dim,)  →  P: (N,N)"""
        N = h.size(0)
        hi = h.unsqueeze(1).expand(N, N, -1)
        hj = h.unsqueeze(0).expand(N, N, -1)
        c  = ctx.unsqueeze(0).unsqueeze(0).expand(N, N, -1)
        logits = self.mlp(torch.cat([hi, hj, c], dim=-1)).squeeze(-1)  # (N,N)
        logits = (logits + logits.T) / 2.0   # symmetrise
        logits.fill_diagonal_(-1e9)
        return torch.sigmoid(logits)


class TrajectoryHead(nn.Module):
    """Predicts per-nucleotide SHAPE reactivity delta d_t ∈ R^N."""

    def __init__(self, node_dim: int = 128, ctx_dim: int = 384, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(node_dim + ctx_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, h: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """h: (N, node_dim)  ctx: (ctx_dim,)  →  delta: (N,)"""
        N  = h.size(0)
        c  = ctx.unsqueeze(0).expand(N, -1)
        return self.mlp(torch.cat([h, c], dim=-1)).squeeze(-1)
