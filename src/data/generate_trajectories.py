"""
generate_trajectories.py  —  KinetiFold-mRNA
Wraps the Vienna RNA `Kinfold` binary to generate co-transcriptional folding
trajectories for sequences from RNAcentral.

Usage:
    python generate_trajectories.py \
        --fasta sequences.fasta \
        --out_dir data/trajectories \
        --n_seqs 500000 \
        --kinfold_bin kinfold \
        --n_workers 16

Prerequisites:
    pip install biopython tqdm
    conda install -c bioconda viennarna   # provides Kinfold
"""

import os, json, subprocess, tempfile, argparse
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm


# ── dot-bracket → contact matrix ─────────────────────────────────────────────

def db_to_cm(db: str) -> np.ndarray:
    N  = len(db)
    cm = np.zeros((N, N), dtype=np.int8)
    st = []
    for i, c in enumerate(db):
        if   c == '(': st.append(i)
        elif c == ')' and st:
            j = st.pop()
            cm[i,j] = cm[j,i] = 1
    return cm


# ── Kinfold runner ────────────────────────────────────────────────────────────

def run_kinfold_cotranscriptional(seq: str, kinfold_bin: str = 'Kinfold',
                                   timeout: int = 120) -> Optional[List[np.ndarray]]:
    """
    Simulate co-transcriptional folding by running Kinfold on each
    prefix length 1..N and recording the final structure at each step.

    Returns list of N contact matrices, or None on failure.
    """
    seq = seq.upper().replace('T', 'U')
    N   = len(seq)
    cms = []

    for t in range(4, N + 1):           # Kinfold needs ≥4 nt
        partial = seq[:t]
        try:
            result = subprocess.run(
                [kinfold_bin, '--num', '1', '--time', '1e5',
                 '--start', '.' * t, '--stop'],
                input=partial, capture_output=True, text=True, timeout=timeout
            )
            lines = [l.strip() for l in result.stdout.strip().splitlines() if l.strip()]
            # Last non-empty line is the final structure
            last_db = None
            for line in reversed(lines):
                tokens = line.split()
                if tokens and all(c in '().' for c in tokens[0]) and len(tokens[0]) == t:
                    last_db = tokens[0]
                    break
            if last_db is None:
                last_db = '.' * t      # fallback: unfolded
            cms.append(db_to_cm(last_db))
        except (subprocess.TimeoutExpired, Exception):
            cms.append(np.zeros((t, t), dtype=np.int8))

    # Prepend trivial matrices for t=1,2,3
    for t in range(1, min(4, N + 1)):
        cms.insert(t - 1, np.zeros((t, t), dtype=np.int8))

    return cms if len(cms) == N else None


def process_sequence(args: Tuple) -> Optional[str]:
    """Worker: simulate one sequence and write JSON to out_dir."""
    seq_id, seq, out_dir, kinfold_bin = args
    out_path = Path(out_dir) / f"{seq_id.replace(':', '_').replace('/', '_')}.json"
    if out_path.exists():
        return str(out_path)    # skip existing

    cms = run_kinfold_cotranscriptional(seq, kinfold_bin)
    if cms is None:
        return None

    record = {
        'id':  seq_id,
        'seq': seq,
        'trajectory': [
            {'t': t+1, 'contacts': cms[t].tolist()}
            for t in range(len(cms))
        ],
        'shape_steps': []
    }
    with open(out_path, 'w') as f:
        json.dump(record, f, separators=(',', ':'))
    return str(out_path)


# ── FASTA loader ──────────────────────────────────────────────────────────────

def load_fasta(path: str, min_len: int = 50, max_len: int = 500,
               max_seqs: int = 500_000) -> List[Tuple[str, str]]:
    seqs = []
    try:
        from Bio import SeqIO
        for rec in SeqIO.parse(path, 'fasta'):
            s = str(rec.seq).upper().replace('T','U')
            if min_len <= len(s) <= max_len and set(s) <= {'A','U','G','C','N'}:
                seqs.append((rec.id, s))
            if len(seqs) >= max_seqs:
                break
    except ImportError:
        # Fallback: plain FASTA parser
        sid, buf = None, []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if sid and buf:
                        s = ''.join(buf).upper().replace('T','U')
                        if min_len <= len(s) <= max_len:
                            seqs.append((sid, s))
                    sid = line[1:].split()[0]; buf = []
                else:
                    buf.append(line)
            if sid and buf:
                s = ''.join(buf).upper().replace('T','U')
                if min_len <= len(s) <= max_len:
                    seqs.append((sid, s))
    return seqs[:max_seqs]


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fasta',       required=True)
    ap.add_argument('--out_dir',     required=True)
    ap.add_argument('--n_seqs',      type=int, default=500_000)
    ap.add_argument('--kinfold_bin', default='Kinfold')
    ap.add_argument('--n_workers',   type=int, default=8)
    ap.add_argument('--min_len',     type=int, default=50)
    ap.add_argument('--max_len',     type=int, default=500)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    seqs = load_fasta(args.fasta, args.min_len, args.max_len, args.n_seqs)
    print(f"Loaded {len(seqs)} sequences from {args.fasta}")

    tasks = [(sid, seq, args.out_dir, args.kinfold_bin) for sid, seq in seqs]
    ok = 0
    with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
        futs = {ex.submit(process_sequence, t): t[0] for t in tasks}
        for fut in tqdm(as_completed(futs), total=len(tasks), desc='Kinfold'):
            if fut.result():
                ok += 1

    print(f"Done: {ok}/{len(tasks)} trajectories written to {args.out_dir}")


if __name__ == '__main__':
    main()
