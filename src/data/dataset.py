"""
dataset.py  —  KinetiFold-mRNA
Dataset classes for all three data tiers described in the proposal.

JSON trajectory format (one file per sequence):
{
    "id":   "RNAcentral:URS000012345",
    "seq":  "AUGCAUGC...",
    "trajectory": [
        {"t": 1,   "contacts": [[0,...]]},
        ...
        {"t": N,   "contacts": [[0,...]]}
    ],
    "shape_steps": [                            // optional
        {"t": 50,  "reactivity": [0.1, ...]},
        {"t": 100, "reactivity": [0.3, ...]}
    ]
}

bpRNA format (tab-separated):
    seq_id  sequence  dot_bracket
"""

import os, json, gzip, random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_json(path: str) -> dict:
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt') as f:
        return json.load(f)


def dotbracket_to_cm(db: str) -> np.ndarray:
    N  = len(db)
    cm = np.zeros((N, N), dtype=np.int8)
    st = []
    for i, c in enumerate(db):
        if   c == '(': st.append(i)
        elif c == ')' and st:
            j = st.pop()
            cm[j,i] = cm[i,j] = 1
    return cm


# ── Kinfold Trajectory Dataset ────────────────────────────────────────────────

class KinfoldTrajectoryDataset(Dataset):
    """
    Primary training dataset: Kinfold co-transcriptional folding trajectories.

    Args:
        data_dir   : directory of *.json or *.json.gz files
        min_len    : minimum sequence length (default 50)
        max_len    : maximum sequence length (default 500)
        stride     : only keep every `stride`-th elongation step (memory reduction)
        phase      : '1' (50-100nt), '2' (100-250nt), '3' (250-500nt), 'all'
    """

    def __init__(self, data_dir: str,
                 min_len: int = 50, max_len: int = 500,
                 stride: int = 1, phase: str = 'all'):
        self.min_len = min_len
        self.max_len = max_len
        self.stride  = stride

        if phase == '1': self.min_len, self.max_len = 50,  100
        elif phase == '2': self.min_len, self.max_len = 100, 250
        elif phase == '3': self.min_len, self.max_len = 250, 500

        self.files = sorted(
            str(p) for p in Path(data_dir).glob('**/*.json*')
        )
        if not self.files:
            raise FileNotFoundError(f"No JSON trajectories found in {data_dir}")

    def __len__(self): return len(self.files)

    def _load(self, path: str) -> Optional[Dict]:
        try:
            d = _load_json(path)
            N = len(d['seq'])
            if not (self.min_len <= N <= self.max_len):
                return None
            # Convert contacts lists → numpy arrays
            traj = d['trajectory']
            if self.stride > 1:
                traj = traj[::self.stride] + [traj[-1]]   # always keep final step
            cms = [np.array(step['contacts'], dtype=np.int8) for step in traj]
            # Build per-step SHAPE dict if present
            shape_dict = {}
            for s in d.get('shape_steps', []):
                shape_dict[s['t']] = np.array(s['reactivity'], dtype=np.float32)
            return {'id': d['id'], 'seq': d['seq'].upper().replace('T','U'),
                    'contacts': cms, 'shape': shape_dict}
        except Exception:
            return None

    def __getitem__(self, idx): return self._load(self.files[idx])

    @staticmethod
    def collate(batch):
        return [b for b in batch if b is not None]

    def get_loader(self, batch_size=32, shuffle=True, num_workers=4):
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, collate_fn=self.collate,
                          pin_memory=True)


# ── bpRNA / PDB evaluation dataset ───────────────────────────────────────────

class RNAStructureDataset(Dataset):
    """
    Standard (sequence, contact_matrix) pairs for final-structure evaluation.
    Supports bpRNA-1m TSV format and JSON directory.
    """

    def __init__(self, path: str, fmt: str = 'bprna',
                 min_len: int = 10, max_len: int = 500):
        self.samples = []
        if fmt == 'bprna':
            self._from_bprna(path, min_len, max_len)
        elif fmt == 'json':
            self._from_json_dir(path, min_len, max_len)
        else:
            raise ValueError(fmt)

    def _from_bprna(self, path, lo, hi):
        with open(path) as f:
            for line in f:
                if not line.strip() or line.startswith('#'): continue
                parts = line.strip().split('\t')
                if len(parts) < 3: continue
                sid, seq, db = parts[0], parts[1], parts[2]
                seq = seq.upper().replace('T','U')
                if lo <= len(seq) <= hi:
                    self.samples.append({'id': sid, 'seq': seq,
                                         'contacts': dotbracket_to_cm(db)})

    def _from_json_dir(self, path, lo, hi):
        for p in Path(path).glob('**/*.json*'):
            try:
                d = _load_json(str(p))
                seq = d['seq'].upper().replace('T','U')
                if lo <= len(seq) <= hi:
                    cm = dotbracket_to_cm(d['db']) if 'db' in d \
                         else np.array(d['contacts'], dtype=np.int8)
                    self.samples.append({'id': d.get('id',''), 'seq': seq, 'contacts': cm})
            except Exception:
                continue

    def __len__(self):  return len(self.samples)
    def __getitem__(self, i): return self.samples[i]


# ── Synthetic trajectory generator (unit-testing without Kinfold) ─────────────

def synthetic_trajectory(seq: str, seed: int = 0) -> List[np.ndarray]:
    """
    Quick greedy co-transcriptional folding heuristic.
    NOT biophysically accurate — for smoke-testing pipelines only.
    Returns list of N binary contact matrices, one per elongation step.
    """
    rng = np.random.default_rng(seed)
    seq = seq.upper().replace('T','U')
    N   = len(seq)
    WC  = {('A','U'),('U','A'),('G','C'),('C','G'),('G','U'),('U','G')}
    cms = []
    pairs: set = set()

    for t in range(1, N+1):
        # Occasionally nucleate a new pair within the current window
        if t >= 4 and rng.random() < 0.15:
            for _ in range(10):
                i = rng.integers(0, t-3)
                j = rng.integers(i+3, t)
                if (seq[i], seq[j]) in WC:
                    # Check no existing partner
                    occupied = {x for p in pairs for x in p}
                    if i not in occupied and j not in occupied:
                        pairs.add((i,j))
                        break
        cm = np.zeros((t,t), dtype=np.int8)
        for i,j in pairs:
            if j < t:
                cm[i,j] = cm[j,i] = 1
        cms.append(cm)
    return cms
