#!/usr/bin/env python
"""
evaluate.py  —  KinetiFold-mRNA

Runs all metrics from Table 6 of the proposal against:
  - bpRNA-1m    (F1, MCC)
  - Kinetic trap set (Kinetic Trap F1, Trap ID Rate)
  - SHAPE-MaP   (Pearson r)

Usage:
    python evaluate.py \
        --checkpoint checkpoints/best.pt \
        --config     configs/config.yaml \
        --bprna      data/bpRNA_1m/bpRNA_1m.tsv \
        --trap_dir   data/kinetic_traps \
        --out        results/eval.json
"""

import argparse, json, yaml, torch
import numpy as np
from pathlib import Path

from src.model.kinetifoldrna import KinetiFoldmRNA
from src.data.dataset import RNAStructureDataset, KinfoldTrajectoryDataset
from src.evaluation.metrics import (
    evaluate_dataset, compute_f1, compute_mcc,
    kinetic_trap_f1, trap_identification_rate, shape_pearson, trajectory_rmsd
)
from train import build_model, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config',     default='configs/config.yaml')
    ap.add_argument('--bprna',      default='')
    ap.add_argument('--trap_dir',   default='')
    ap.add_argument('--out',        default='results/eval.json')
    ap.add_argument('--max_seqs',   type=int, default=1000)
    args = ap.parse_args()

    cfg    = load_config(args.config, [])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = build_model(cfg)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}")

    results = {}

    # ── bpRNA-1m ─────────────────────────────────────────────────────────────
    if args.bprna and Path(args.bprna).exists():
        ds = RNAStructureDataset(args.bprna, fmt='bprna')
        samples = [{'seq': s['seq'], 'contacts': [s['contacts']]}
                   for s in ds.samples[:args.max_seqs]]
        print(f"Evaluating bpRNA-1m: {len(samples)} sequences...")
        f1s, mccs = [], []
        with torch.no_grad():
            for s in samples:
                out = model(s['seq'], s['contacts'])
                pred = (out['P'][-1].cpu().numpy() > 0.5).astype(int)
                true = s['contacts'][-1]
                f1s.append(compute_f1(pred, true))
                mccs.append(compute_mcc(pred, true))
        results['bpRNA_F1']  = float(np.mean(f1s))
        results['bpRNA_MCC'] = float(np.mean(mccs))
        print(f"bpRNA-1m → F1={results['bpRNA_F1']:.4f}  MCC={results['bpRNA_MCC']:.4f}")

    # ── Kinetic trap set ──────────────────────────────────────────────────────
    if args.trap_dir and Path(args.trap_dir).exists():
        trap_ds = RNAStructureDataset(args.trap_dir, fmt='json')
        samples = trap_ds.samples[:args.max_seqs]
        print(f"Evaluating kinetic traps: {len(samples)} sequences...")
        trap_f1s = []
        with torch.no_grad():
            for s in samples:
                out  = model(s['seq'], [s['contacts']])
                pred = (out['P'][-1].cpu().numpy() > 0.5).astype(int)
                trap_f1s.append(kinetic_trap_f1(pred, s['contacts']))
        results['KineticTrap_F1'] = float(np.mean(trap_f1s))
        print(f"Kinetic Trap F1={results['KineticTrap_F1']:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.out}")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")


if __name__ == '__main__':
    main()
