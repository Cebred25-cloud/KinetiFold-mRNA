"""
graph.py  —  KinetiFold-mRNA
Builds G_t = (V_t, E_t) for a partial transcript of length t.

Node features  (12-dim): 4-dim one-hot nucleotide + 8-dim sinusoidal pos-enc
                         (+1 optional SHAPE reactivity when conditioning)
Edge features  ( 8-dim): backbone bonds OR base-pair bonds
"""

import torch
import numpy as np
from typing import Optional, Tuple

NUC2IDX = {'A': 0, 'U': 1, 'G': 2, 'C': 3, 'T': 1, 'N': 0}
WC      = {('A','U'),('U','A'),('G','C'),('C','G')}
WOBBLE  = {('G','U'),('U','G')}

# Simplified Turner nearest-neighbour stacking energies (kcal/mol)
STACK = {
    ('AU','AU'):-0.9,('AU','UA'):-1.1,('AU','GC'):-2.1,('AU','CG'):-2.4,
    ('GC','GC'):-3.4,('GC','CG'):-3.3,('GC','AU'):-2.1,('GC','UA'):-2.4,
    ('CG','CG'):-2.9,('UA','UA'):-0.9,('GU','GU'):-0.5,('UG','UG'):-0.5,
}

NODE_DIM = 12
EDGE_DIM = 8


def one_hot_nuc(seq: str) -> torch.Tensor:
    t = torch.zeros(len(seq), 4)
    for i, c in enumerate(seq.upper()):
        t[i, NUC2IDX.get(c, 0)] = 1.0
    return t


def sinusoidal_pe(L: int, d: int = 8) -> torch.Tensor:
    pe  = torch.zeros(L, d)
    pos = torch.arange(L, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float) * (-np.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[:d//2])
    return pe


def stacking_energy(seq: str, i: int, j: int) -> float:
    if i < 1 or j >= len(seq) - 1:
        return 0.0
    p1 = seq[i].upper() + seq[j].upper()
    p2 = seq[i-1].upper() + seq[j+1].upper()
    return STACK.get((p1, p2), -0.5)


class PartialTranscriptGraph:
    """
    Builds the directed molecular graph for a partial transcript.

    Args:
        seq    : RNA string (length = t, the current elongation step)
        cm     : (t,t) binary contact matrix — adds base-pair edges when provided
        shape  : (t,) SHAPE reactivities in [0,1] — appended as node feature when provided
    """

    def __init__(self, seq: str,
                 cm: Optional[np.ndarray] = None,
                 shape: Optional[np.ndarray] = None):
        self.seq   = seq.upper().replace('T', 'U')
        self.L     = len(seq)
        self.cm    = cm
        self.shape = shape

    def build(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (node_feats, edge_index, edge_feats)."""
        nf = torch.cat([one_hot_nuc(self.seq), sinusoidal_pe(self.L)], dim=-1)  # (L,12)
        if self.shape is not None:
            nf = torch.cat([nf, torch.tensor(self.shape, dtype=torch.float).unsqueeze(1)], dim=-1)

        src_lst, dst_lst, ef_lst = [], [], []

        # Backbone edges (bidirectional i↔i+1)
        for i in range(self.L - 1):
            for s, d, btype in [(i, i+1, 0), (i+1, i, 1)]:
                src_lst.append(s); dst_lst.append(d)
                e = torch.zeros(EDGE_DIM)
                e[btype] = 1.0
                e[2] = 1.0 / max(self.L - 1, 1)   # normalised sequential distance
                ef_lst.append(e)

        # Base-pair edges from contact matrix
        if self.cm is not None:
            rows, cols = np.where(np.triu(self.cm, k=1) > 0)
            for i, j in zip(rows.tolist(), cols.tolist()):
                for s, d in [(i, j), (j, i)]:
                    src_lst.append(s); dst_lst.append(d)
                    e = torch.zeros(EDGE_DIM)
                    en = stacking_energy(self.seq, i, j)
                    e[3] = float(max(min(-en / 5.0, 1.0), 0.0))
                    e[4] = 1.0 if (self.seq[i], self.seq[j]) in WC     else 0.0
                    e[5] = 1.0 if (self.seq[i], self.seq[j]) in WOBBLE else 0.0
                    ef_lst.append(e)

        if not src_lst:
            return nf, torch.zeros(2, 0, dtype=torch.long), torch.zeros(0, EDGE_DIM)

        ei = torch.tensor([src_lst, dst_lst], dtype=torch.long)
        ef = torch.stack(ef_lst, dim=0)
        return nf, ei, ef
