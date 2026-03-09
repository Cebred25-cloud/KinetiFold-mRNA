"""
kinetifoldrna.py  —  KinetiFold-mRNA  (top-level model)

Full trajectory forward pass:
  for t = 1..N:
    G_t  = PartialTranscriptGraph(seq[:t], C_t, shape_t)
    h_t, z_t = GNNEncoder(G_t)
    s_t  = GRU(z_t, s_{t-1})
    ctx  = [z_t || s_t]
    P_t  = StructureHead(h_t, ctx)
    d_t  = TrajectoryHead(h_t, ctx)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional

from .graph import PartialTranscriptGraph
from .gnn_encoder import GNNEncoder
from .recurrent import RecurrentStateModule, StructureHead, TrajectoryHead


class KinetiFoldmRNA(nn.Module):
    """
    Recurrent GNN for co-transcriptional mRNA folding trajectory prediction.

    Hyperparameters (proposal defaults):
        node_in_dim  : 12   (4 one-hot + 8 pos-enc; +1 if use_shape_input)
        edge_dim     : 8
        gnn_hidden   : 128
        gnn_layers   : 4
        rnn_hidden   : 256
        ctx_dim      : 384  (gnn_hidden + rnn_hidden)
        dropout      : 0.2
        cell         : 'gru'
    """

    def __init__(self,
                 node_in_dim: int  = 12,
                 edge_dim: int     = 8,
                 gnn_hidden: int   = 128,
                 gnn_layers: int   = 4,
                 rnn_hidden: int   = 256,
                 dropout: float    = 0.2,
                 cell: str         = 'gru',
                 use_shape_input: bool = False):
        super().__init__()
        self.use_shape_input = use_shape_input
        _nin     = node_in_dim + (1 if use_shape_input else 0)
        ctx_dim  = gnn_hidden + rnn_hidden    # 384

        self.gnn   = GNNEncoder(_nin, edge_dim, gnn_hidden, gnn_layers, dropout)
        self.rnn   = RecurrentStateModule(gnn_hidden, rnn_hidden, cell)
        self.s_head = StructureHead(gnn_hidden, ctx_dim, dropout=dropout)
        self.t_head = TrajectoryHead(gnn_hidden, ctx_dim, dropout=dropout)

        self.gnn_hidden = gnn_hidden
        self.rnn_hidden = rnn_hidden

    # ── helpers ──────────────────────────────────────────────────────────────

    def _build_graph(self, seq: str,
                     cm: Optional[np.ndarray],
                     shape: Optional[np.ndarray],
                     device: torch.device):
        g = PartialTranscriptGraph(
            seq,
            cm    = cm,
            shape = shape if self.use_shape_input else None,
        )
        nf, ei, ef = g.build()
        return nf.to(device), ei.to(device), ef.to(device)

    # ── forward (full trajectory for one sequence) ────────────────────────────

    def forward(self,
                seq: str,
                contact_matrices: Optional[List[np.ndarray]] = None,
                shape_per_step:   Optional[List[Optional[np.ndarray]]] = None
                ) -> Dict[str, List[torch.Tensor]]:
        """
        Args:
            seq               : Full RNA sequence of length N.
            contact_matrices  : List[N] of (t,t) contact matrices (one per step).
                                None → backbone-only graphs (inference / ablation).
            shape_per_step    : List[N] of (t,) SHAPE arrays or None.

        Returns dict with keys:
            'P'      : List[Tensor(t,t)]        contact probability matrices
            'delta'  : List[Tensor(t,)]         SHAPE reactivity delta predictions
            'hidden' : List[Tensor(rnn_hidden,)] GRU hidden states (detached)
        """
        N      = len(seq)
        device = next(self.parameters()).device
        state  = self.rnn.zero_state(device)

        P_list, d_list, h_list = [], [], []

        for t in range(1, N + 1):
            cm    = contact_matrices[t-1] if contact_matrices  else None
            shape = shape_per_step[t-1]   if shape_per_step    else None

            nf, ei, ef = self._build_graph(seq[:t], cm, shape, device)

            h_t, z_t = self.gnn(nf, ei, ef)          # (t,128), (128,)
            z_batch   = z_t.unsqueeze(0)              # (1,128)
            state     = self.rnn(z_batch, state)
            s_t       = self.rnn.get_h(state)         # (256,)

            ctx = torch.cat([z_t, s_t], dim=-1)       # (384,)
            P_t = self.s_head(h_t, ctx)               # (t,t)
            d_t = self.t_head(h_t, ctx)               # (t,)

            P_list.append(P_t)
            d_list.append(d_t)
            h_list.append(s_t.detach())

        return {'P': P_list, 'delta': d_list, 'hidden': h_list}

    # ── convenience inference methods ────────────────────────────────────────

    @torch.no_grad()
    def predict_structure(self, seq: str, threshold: float = 0.5) -> np.ndarray:
        """Run full trajectory; return final contact matrix as binary numpy array."""
        self.eval()
        out = self.forward(seq)
        return (out['P'][-1].cpu().numpy() > threshold).astype(np.int8)

    @torch.no_grad()
    def predict_trajectory(self, seq: str, threshold: float = 0.5) -> List[np.ndarray]:
        """Return predicted binary contact matrices at every elongation step."""
        self.eval()
        out = self.forward(seq)
        return [(P.cpu().numpy() > threshold).astype(np.int8) for P in out['P']]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Ablation variants ─────────────────────────────────────────────────────────

class KinetiFoldNoRNN(KinetiFoldmRNA):
    """
    Ablation: stateless predictor — GRU hidden state zeroed at every step.
    Isolates the contribution of recurrent state propagation.
    """

    def forward(self, seq, contact_matrices=None, shape_per_step=None):
        N      = len(seq)
        device = next(self.parameters()).device
        P_list, d_list, h_list = [], [], []

        for t in range(1, N + 1):
            cm    = contact_matrices[t-1] if contact_matrices else None
            nf, ei, ef = self._build_graph(seq[:t], cm, None, device)
            h_t, z_t = self.gnn(nf, ei, ef)

            s_zero = torch.zeros(self.rnn_hidden, device=device)
            ctx    = torch.cat([z_t, s_zero], dim=-1)
            P_list.append(self.s_head(h_t, ctx))
            d_list.append(self.t_head(h_t, ctx))
            h_list.append(s_zero)

        return {'P': P_list, 'delta': d_list, 'hidden': h_list}


class KinetiFoldNoTraj(KinetiFoldmRNA):
    """
    Ablation: Trajectory Head present but lambda_2=0 enforced in training loop.
    Equivalent to training on structure supervision only.
    """
    pass   # loss masking handled externally via lambda_2=0
