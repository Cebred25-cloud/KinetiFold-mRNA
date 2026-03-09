#!/usr/bin/env python
"""
predict.py  —  KinetiFold-mRNA  inference script

Predicts co-transcriptional folding trajectory for a single RNA sequence
or a FASTA file.

Usage:
    # Single sequence
    python predict.py --seq GGGAAACCC --checkpoint checkpoints/best.pt

    # FASTA file → JSON output
    python predict.py --fasta input.fasta --checkpoint checkpoints/best.pt \
                      --out predictions.json

    # Also write dot-bracket for final structure
    python predict.py --seq GGGAAACCC --checkpoint checkpoints/best.pt --dotbracket
"""

import argparse, json, torch
import numpy as np
from pathlib import Path
from train import build_model, load_config


def cm_to_dotbracket(cm: np.ndarray) -> str:
    N  = cm.shape[0]
    db = ['.'] * N
    for i in range(N):
        for j in range(i+1, N):
            if cm[i,j]:
                db[i] = '('
                db[j] = ')'
    return ''.join(db)


def load_fasta(path: str):
    seqs = []
    sid, buf = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if sid: seqs.append((sid, ''.join(buf).upper().replace('T','U')))
                sid, buf = line[1:].split()[0], []
            else: buf.append(line)
    if sid: seqs.append((sid, ''.join(buf).upper().replace('T','U')))
    return seqs


def predict_sequence(model, seq: str, device: str, threshold: float = 0.5):
    model.eval()
    with torch.no_grad():
        out = model(seq)
    traj = [(P.cpu().numpy() > threshold).astype(np.int8) for P in out['P']]
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config',     default='configs/config.yaml')
    ap.add_argument('--seq',        default='', help='Single RNA sequence')
    ap.add_argument('--fasta',      default='', help='FASTA file of sequences')
    ap.add_argument('--out',        default='predictions.json')
    ap.add_argument('--threshold',  type=float, default=0.5)
    ap.add_argument('--dotbracket', action='store_true')
    ap.add_argument('--final_only', action='store_true',
                    help='Only output final structure, not full trajectory')
    args = ap.parse_args()

    cfg    = load_config(args.config, [])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = build_model(cfg)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    print(f"Model loaded (epoch {ckpt['epoch']})")

    # Collect sequences
    if args.seq:
        seqs = [('input', args.seq.upper().replace('T','U'))]
    elif args.fasta:
        seqs = load_fasta(args.fasta)
    else:
        ap.error("Provide --seq or --fasta")

    records = []
    for sid, seq in seqs:
        print(f"Predicting {sid} (len={len(seq)})...")
        traj = predict_sequence(model, seq, device, args.threshold)

        rec = {'id': sid, 'seq': seq, 'length': len(seq)}
        if args.final_only:
            rec['final_contacts'] = traj[-1].tolist()
            if args.dotbracket:
                rec['dot_bracket'] = cm_to_dotbracket(traj[-1])
        else:
            rec['trajectory'] = [cm.tolist() for cm in traj]
            if args.dotbracket:
                rec['final_dot_bracket'] = cm_to_dotbracket(traj[-1])
        records.append(rec)

    with open(args.out, 'w') as f:
        json.dump(records, f, indent=2)
    print(f"Saved {len(records)} predictions to {args.out}")


if __name__ == '__main__':
    main()
