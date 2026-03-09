#!/usr/bin/env python
"""
train.py  —  KinetiFold-mRNA  training entry point

Usage:
    python train.py --config configs/config.yaml
    python train.py --config configs/config.yaml --model.cell lstm  # override
    python train.py --config configs/config.yaml --ablation nornn
"""

import argparse, yaml, torch
from pathlib import Path
from src.model.kinetifoldrna import KinetiFoldmRNA, KinetiFoldNoRNN, KinetiFoldNoTraj
from src.training.trainer import Trainer


def load_config(path: str, overrides: list) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Apply dot-notation overrides  (e.g. --model.cell lstm)
    for ov in overrides:
        key, val = ov.split('=', 1)
        keys = key.split('.')
        d = cfg
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        # Auto-cast
        try:    val = int(val)
        except ValueError:
            try:    val = float(val)
            except ValueError:
                if val.lower() in ('true','false'):
                    val = val.lower() == 'true'
        d[keys[-1]] = val
    return cfg


def build_model(cfg: dict, ablation: str = '') -> KinetiFoldmRNA:
    mc = cfg['model']
    kwargs = dict(
        node_in_dim     = mc['node_in_dim'],
        edge_dim        = mc['edge_dim'],
        gnn_hidden      = mc['gnn_hidden'],
        gnn_layers      = mc['gnn_layers'],
        rnn_hidden      = mc['rnn_hidden'],
        dropout         = mc['dropout'],
        cell            = mc['cell'],
        use_shape_input = mc['use_shape_input'],
    )
    if ablation == 'nornn':
        print("Ablation: KinetiFoldNoRNN")
        return KinetiFoldNoRNN(**kwargs)
    elif ablation == 'notraj':
        print("Ablation: KinetiFoldNoTraj")
        return KinetiFoldNoTraj(**kwargs)
    return KinetiFoldmRNA(**kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config',    default='configs/config.yaml')
    ap.add_argument('--ablation',  default='', choices=['','nornn','notraj'])
    ap.add_argument('--resume',    default='', help='path to checkpoint to resume from')
    ap.add_argument('overrides',   nargs='*', help='key=value config overrides')
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    tc  = cfg['training']
    dc  = cfg['data']
    hc  = cfg['hardware']

    device = hc.get('device', 'cuda') if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    model = build_model(cfg, args.ablation)
    print(f"Model parameters: {model.count_parameters():,}")

    trainer = Trainer(
        model        = model,
        train_dir    = dc['train_dir'],
        val_dir      = dc['val_dir'],
        ckpt_dir     = hc.get('ckpt_dir', 'checkpoints'),
        batch_size   = tc['batch_size'],
        num_workers  = tc['num_workers'],
        lr           = tc['lr'],
        weight_decay = tc['weight_decay'],
        max_epochs   = tc['max_epochs'],
        patience     = tc['patience'],
        device       = device,
        seed         = tc['seed'],
    )

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        trainer.opt.load_state_dict(ckpt['opt'])
        print(f"Resumed from {args.resume} (epoch {ckpt['epoch']})")

    trainer.fit()


if __name__ == '__main__':
    main()
