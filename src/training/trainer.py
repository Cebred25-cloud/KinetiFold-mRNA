"""
trainer.py  —  KinetiFold-mRNA
Three-phase curriculum training loop exactly matching Table 4 of the proposal.

Phase 1  (epochs  1-30,  50-100 nt):  GNN + StructureHead only; GRU frozen
Phase 2  (epochs 31-60, 100-250 nt):  Full model; λ2=0 (no SHAPE loss)
Phase 3  (epochs 61-100,250-500 nt):  Full model; λ2=0.5 (SHAPE enabled)

Optimiser : AdamW, lr=1e-4, cosine annealing with warm restarts (T_0=10)
Early stopping: patience 10 on validation F1 (final structure)
"""

import os, time, json, math
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from pathlib import Path
from typing import Optional
from tqdm import tqdm

from ..model.kinetifoldrna import KinetiFoldmRNA
from ..data.dataset import KinfoldTrajectoryDataset
from .losses import KinetiFoldLoss
from ..evaluation.metrics import compute_f1


# ── Curriculum phases ─────────────────────────────────────────────────────────

PHASES = [
    {'name': 'Phase1', 'epochs': (1,  30),  'len': (50,  100), 'lambda2': 0.0, 'freeze_rnn': True},
    {'name': 'Phase2', 'epochs': (31, 60),  'len': (100, 250), 'lambda2': 0.0, 'freeze_rnn': False},
    {'name': 'Phase3', 'epochs': (61, 100), 'len': (250, 500), 'lambda2': 0.5, 'freeze_rnn': False},
]

def get_phase(epoch: int) -> dict:
    for p in PHASES:
        if p['epochs'][0] <= epoch <= p['epochs'][1]:
            return p
    return PHASES[-1]


# ── Trainer ───────────────────────────────────────────────────────────────────

class Trainer:

    def __init__(self, model: KinetiFoldmRNA, train_dir: str, val_dir: str,
                 ckpt_dir: str = 'checkpoints',
                 batch_size: int = 32, num_workers: int = 4,
                 lr: float = 1e-4, weight_decay: float = 1e-4,
                 max_epochs: int = 100, patience: int = 10,
                 device: str = 'cuda', seed: int = 42):
        torch.manual_seed(seed)
        self.model      = model.to(device)
        self.device     = device
        self.train_dir  = train_dir
        self.val_dir    = val_dir
        self.ckpt_dir   = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.max_epochs = max_epochs
        self.patience   = patience
        self.batch_size = batch_size
        self.num_workers= num_workers

        self.opt = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = CosineAnnealingWarmRestarts(self.opt, T_0=10, T_mult=1)
        self.criterion = KinetiFoldLoss(lambda1=1.0, lambda2=0.0)

        self.best_f1   = 0.0
        self.no_improve= 0
        self.history   = []

    # ── freeze / unfreeze RNN ────────────────────────────────────────────────

    def _set_rnn_frozen(self, frozen: bool):
        for p in self.model.rnn.parameters():
            p.requires_grad = not frozen

    # ── single sequence step ─────────────────────────────────────────────────

    def _forward_sample(self, sample: dict):
        """Run model on one trajectory sample, return loss dict."""
        seq  = sample['seq']
        cms  = sample['contacts']          # list of np arrays
        N    = len(seq)

        # Build shape supervision list (None where unavailable)
        shape_gt = []
        for t in range(1, N+1):
            if t in sample.get('shape', {}) and t-1 < len(cms):
                prev = sample['shape'].get(t-1, np.zeros(t-1, dtype=np.float32))
                curr = sample['shape'][t]
                delta = curr - prev[:len(curr)] if len(prev) >= len(curr) else curr
                shape_gt.append(torch.tensor(delta, device=self.device))
            else:
                shape_gt.append(None)

        out = self.model(seq, cms)

        C_tensors = [torch.tensor(c, dtype=torch.float, device=self.device)
                     for c in cms]

        return self.criterion(out['P'], C_tensors, out['delta'], shape_gt)

    # ── training epoch ───────────────────────────────────────────────────────

    def train_epoch(self, loader, epoch: int) -> dict:
        self.model.train()
        phase = get_phase(epoch)
        self.criterion.lambda2 = phase['lambda2']
        self._set_rnn_frozen(phase['freeze_rnn'])

        totals = {'loss': 0.0, 'struct_loss': 0.0, 'traj_loss': 0.0}
        n = 0

        for batch in tqdm(loader, desc=f'Epoch {epoch} train', leave=False):
            if not batch: continue
            self.opt.zero_grad()

            batch_loss = torch.tensor(0.0, device=self.device)
            for sample in batch:
                losses = self._forward_sample(sample)
                batch_loss = batch_loss + losses['loss']
                for k in totals:
                    totals[k] += losses[k].item()
                n += 1

            (batch_loss / len(batch)).backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()

        self.scheduler.step(epoch)
        return {k: v / max(n, 1) for k, v in totals.items()}

    # ── validation epoch ──────────────────────────────────────────────────────

    @torch.no_grad()
    def val_epoch(self, loader) -> dict:
        self.model.eval()
        all_f1 = []

        for batch in tqdm(loader, desc='Val', leave=False):
            if not batch: continue
            for sample in batch:
                seq = sample['seq']
                cms = sample['contacts']
                out = self.model(seq, cms)
                # Evaluate on final step only
                P_final = out['P'][-1].cpu().numpy()
                C_final = cms[-1]
                f1 = compute_f1(P_final > 0.5, C_final)
                all_f1.append(f1)

        return {'val_f1': float(np.mean(all_f1)) if all_f1 else 0.0}

    # ── full training loop ────────────────────────────────────────────────────

    def fit(self):
        current_phase = None

        for epoch in range(1, self.max_epochs + 1):
            phase = get_phase(epoch)

            # Rebuild dataloaders when phase changes (different length filter)
            if phase['name'] != current_phase:
                lo, hi = phase['len']
                print(f"\n=== {phase['name']}: epochs {phase['epochs']}, "
                      f"seqs {lo}-{hi}nt, λ2={phase['lambda2']}, "
                      f"freeze_rnn={phase['freeze_rnn']} ===")
                train_ds = KinfoldTrajectoryDataset(self.train_dir, lo, hi)
                val_ds   = KinfoldTrajectoryDataset(self.val_dir,   lo, hi)
                train_loader = train_ds.get_loader(self.batch_size, True,  self.num_workers)
                val_loader   = val_ds.get_loader(  self.batch_size, False, self.num_workers)
                current_phase = phase['name']

            t0 = time.time()
            train_stats = self.train_epoch(train_loader, epoch)
            val_stats   = self.val_epoch(val_loader)
            elapsed     = time.time() - t0

            row = {**train_stats, **val_stats, 'epoch': epoch,
                   'lr': self.opt.param_groups[0]['lr'], 'time': elapsed}
            self.history.append(row)

            print(f"Epoch {epoch:3d} | "
                  f"loss={row['loss']:.4f}  struct={row['struct_loss']:.4f}  "
                  f"traj={row['traj_loss']:.4f} | "
                  f"val_f1={row['val_f1']:.4f} | "
                  f"lr={row['lr']:.2e} | {elapsed:.1f}s")

            # Checkpoint
            if row['val_f1'] > self.best_f1:
                self.best_f1  = row['val_f1']
                self.no_improve = 0
                self._save('best.pt', epoch, row)
                print(f"  ✓ New best val_f1={self.best_f1:.4f}")
            else:
                self.no_improve += 1
                if self.no_improve >= self.patience:
                    print(f"Early stopping (no improvement for {self.patience} epochs)")
                    break

            self._save('last.pt', epoch, row)

        self._dump_history()
        print(f"\nTraining complete. Best val_f1={self.best_f1:.4f}")

    def _save(self, name: str, epoch: int, stats: dict):
        torch.save({'epoch': epoch, 'model': self.model.state_dict(),
                    'opt': self.opt.state_dict(), 'stats': stats},
                   self.ckpt_dir / name)

    def _dump_history(self):
        with open(self.ckpt_dir / 'history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
