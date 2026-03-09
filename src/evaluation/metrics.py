"""
metrics.py  —  KinetiFold-mRNA
All evaluation metrics from Table 6 of the proposal.

  F1              base-pair F1 on contact matrices
  MCC             Matthews Correlation Coefficient
  Trajectory RMSD mean base-pair distance across all timesteps
  Kinetic Trap F1 F1 specifically on the kinetic trap test set
  SHAPE Pearson r correlation between predicted & experimental SHAPE reactivities
"""

import numpy as np
from typing import List, Optional
from scipy.stats import pearsonr


# ── base-pair classification helpers ─────────────────────────────────────────

def _bp_counts(pred: np.ndarray, true: np.ndarray):
    """TP, FP, FN from upper-triangle of symmetric binary matrices."""
    mask = np.triu(np.ones_like(pred, dtype=bool), k=1)
    p = pred[mask].astype(bool)
    t = true[mask].astype(bool)
    TP = int(( p &  t).sum())
    FP = int(( p & ~t).sum())
    FN = int((~p &  t).sum())
    TN = int((~p & ~t).sum())
    return TP, FP, FN, TN


def compute_f1(pred: np.ndarray, true: np.ndarray) -> float:
    TP, FP, FN, _ = _bp_counts(pred, true)
    denom = 2 * TP + FP + FN
    return (2 * TP / denom) if denom > 0 else (1.0 if (FP + FN) == 0 else 0.0)


def compute_mcc(pred: np.ndarray, true: np.ndarray) -> float:
    TP, FP, FN, TN = _bp_counts(pred, true)
    num   = TP * TN - FP * FN
    denom = np.sqrt((TP+FP) * (TP+FN) * (TN+FP) * (TN+FN))
    return float(num / denom) if denom > 0 else 0.0


# ── trajectory RMSD ───────────────────────────────────────────────────────────

def trajectory_rmsd(pred_traj: List[np.ndarray],
                    true_traj: List[np.ndarray]) -> float:
    """
    Mean Hamming distance between predicted and simulated contact matrices
    across all timesteps (only overlapping pairs counted).
    """
    dists = []
    for P, C in zip(pred_traj, true_traj):
        t = min(P.shape[0], C.shape[0])
        p = np.triu(P[:t,:t], k=1).astype(bool)
        c = np.triu(C[:t,:t], k=1).astype(bool)
        n_pairs = t * (t - 1) // 2
        dists.append(int((p != c).sum()) / max(n_pairs, 1))
    return float(np.mean(dists))


# ── kinetic trap metrics ───────────────────────────────────────────────────────

def kinetic_trap_f1(pred_cm: np.ndarray, trap_cm: np.ndarray) -> float:
    """F1 of predicted structure vs. known kinetically trapped structure."""
    return compute_f1(pred_cm, trap_cm)


def trap_identification_rate(pred_cms: List[np.ndarray],
                              trap_cms: List[np.ndarray],
                              mfe_cms:  List[np.ndarray],
                              threshold: float = 0.5) -> float:
    """
    Fraction of sequences where model's predicted structure is closer
    to the known kinetic trap than to the MFE structure.
    'Closer' = higher F1.
    """
    identified = 0
    for pred, trap, mfe in zip(pred_cms, trap_cms, mfe_cms):
        f1_trap = compute_f1(pred > threshold, trap)
        f1_mfe  = compute_f1(pred > threshold, mfe)
        if f1_trap > f1_mfe:
            identified += 1
    return identified / max(len(pred_cms), 1)


# ── SHAPE Pearson r ───────────────────────────────────────────────────────────

def shape_pearson(pred_deltas: List[np.ndarray],
                  true_deltas: List[np.ndarray]) -> float:
    """Pearson r between all predicted and experimental SHAPE deltas (concatenated)."""
    all_pred, all_true = [], []
    for p, t in zip(pred_deltas, true_deltas):
        if p is None or t is None: continue
        L = min(len(p), len(t))
        all_pred.extend(p[:L].tolist())
        all_true.extend(t[:L].tolist())
    if len(all_pred) < 2:
        return 0.0
    r, _ = pearsonr(all_pred, all_true)
    return float(r)


# ── Full evaluation on a dataset ──────────────────────────────────────────────

def evaluate_dataset(model, samples, device='cuda',
                     threshold=0.5, is_kinetic_trap=False,
                     mfe_cms=None) -> dict:
    """
    Run model on a list of samples and return all metrics.

    samples: list of dicts with keys 'seq', 'contacts', optionally 'shape'
    Returns dict of metric scalars.
    """
    import torch
    f1s, mccs, trmsd = [], [], []
    pred_finals, true_finals = [], []

    model.eval()
    with torch.no_grad():
        for i, s in enumerate(samples):
            out  = model(s['seq'], s['contacts'])
            pred_traj = [(P.cpu().numpy() > threshold).astype(np.int8) for P in out['P']]
            true_traj = s['contacts']

            f1s.append(compute_f1(pred_traj[-1], true_traj[-1]))
            mccs.append(compute_mcc(pred_traj[-1], true_traj[-1]))
            trmsd.append(trajectory_rmsd(pred_traj, true_traj))
            pred_finals.append(pred_traj[-1])
            true_finals.append(true_traj[-1])

    results = {
        'F1':   float(np.mean(f1s)),
        'MCC':  float(np.mean(mccs)),
        'Traj_RMSD': float(np.mean(trmsd)),
    }

    if is_kinetic_trap and mfe_cms:
        results['Kinetic_Trap_F1'] = float(np.mean([
            kinetic_trap_f1(p, t) for p, t in zip(pred_finals, true_finals)
        ]))
        results['Trap_ID_Rate'] = trap_identification_rate(
            pred_finals, true_finals, mfe_cms, threshold
        )

    return results
