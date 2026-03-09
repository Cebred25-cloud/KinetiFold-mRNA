"""
losses.py  —  KinetiFold-mRNA
Combined trajectory loss:
    L_total = λ1 · L_struct + λ2 · L_traj
    L_struct = (1/T) Σ_t BCE(P_t, C_t)
    L_traj   = (1/|M|) Σ_{t∈M} MSE(d̂_t, Δshape_t)   (masked where no SHAPE)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class KinetiFoldLoss(nn.Module):
    """
    Args:
        lambda1 : weight for structure BCE loss   (default 1.0)
        lambda2 : weight for trajectory MSE loss  (default 0.5, 0 in Phase 2)
        pos_weight : scalar up-weighting of positive (paired) positions in BCE
                     (contacts are sparse; typically ~5–20x more negatives)
    """

    def __init__(self, lambda1: float = 1.0, lambda2: float = 0.5,
                 pos_weight: float = 10.0):
        super().__init__()
        self.lambda1    = lambda1
        self.lambda2    = lambda2
        self.pos_weight = pos_weight

    def structure_loss(self,
                       P_list: List[torch.Tensor],
                       C_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            P_list : list of T predicted contact probability matrices (t,t each)
            C_list : list of T ground-truth binary contact matrices   (t,t each)
        Returns:
            scalar BCE averaged over all T steps.
        """
        total, count = torch.tensor(0.0), 0
        pw = torch.tensor(self.pos_weight, device=P_list[0].device)

        for P_t, C_t in zip(P_list, C_list):
            # Mask diagonal and upper/lower triangle (symmetric — only upper)
            mask = torch.triu(torch.ones_like(P_t, dtype=torch.bool), diagonal=1)
            p    = P_t[mask]
            c    = C_t[mask].float()
            loss = F.binary_cross_entropy(p, c,
                       weight=(c * (pw - 1) + 1),   # manual pos_weight
                       reduction='mean')
            total = total + loss
            count += 1

        return total / max(count, 1)

    def trajectory_loss(self,
                        d_list:    List[torch.Tensor],
                        shape_list: List[Optional[torch.Tensor]]) -> torch.Tensor:
        """
        Args:
            d_list    : list of T predicted SHAPE delta vectors (t,)
            shape_list: list of T ground-truth SHAPE deltas or None (masked out)
        Returns:
            scalar MSE averaged over available steps M, or 0 if M is empty.
        """
        total, count = torch.tensor(0.0), 0

        for d_pred, d_true in zip(d_list, shape_list):
            if d_true is None:
                continue
            loss  = F.mse_loss(d_pred, d_true.to(d_pred.device))
            total = total + loss
            count += 1

        if count == 0:
            return torch.tensor(0.0, requires_grad=True)

        return total / count

    def forward(self,
                P_list:    List[torch.Tensor],
                C_list:    List[torch.Tensor],
                d_list:    List[torch.Tensor],
                shape_list: List[Optional[torch.Tensor]]) -> dict:
        """
        Returns dict:
            'loss'         : total weighted loss (backward on this)
            'struct_loss'  : L_struct scalar
            'traj_loss'    : L_traj scalar
        """
        L_struct = self.structure_loss(P_list, C_list)
        L_traj   = self.trajectory_loss(d_list, shape_list)
        L_total  = self.lambda1 * L_struct + self.lambda2 * L_traj
        return {'loss': L_total, 'struct_loss': L_struct.detach(),
                'traj_loss': L_traj.detach()}
