# KinetiFold-mRNA

**Predicting Co-Transcriptional mRNA Folding Trajectories via Recurrent Graph Neural Networks**

Connor | Department of Computational Biology | Florida State University | Spring 2026

---

## Overview

KinetiFold-mRNA is a recurrent GNN that models RNA folding as a temporal sequence of evolving molecular graphs. At each elongation step t, a GNN encoder extracts structural features and a GRU propagates folding memory — enabling the model to predict kinetically committed structures that MFE-based methods cannot reach.

## Repository Structure

```
KinetiFold-mRNA/
├── src/
│   ├── model/
│   │   ├── graph.py            # Graph construction (G_t per elongation step)
│   │   ├── gnn_encoder.py      # 4-layer edge-conditioned MPNN
│   │   ├── recurrent.py        # GRU/LSTM state module + output heads
│   │   └── kinetifoldrna.py    # Top-level model + ablation variants
│   ├── data/
│   │   ├── dataset.py          # Dataset classes + synthetic trajectory generator
│   │   └── generate_trajectories.py  # Kinfold wrapper for data generation
│   ├── training/
│   │   ├── losses.py           # Combined BCE + MSE loss with curriculum weights
│   │   └── trainer.py          # 3-phase curriculum training loop
│   └── evaluation/
│       └── metrics.py          # F1, MCC, Traj RMSD, Kinetic Trap F1, SHAPE r
├── configs/
│   └── config.yaml             # All hyperparameters
├── train.py                    # Training entry point
├── evaluate.py                 # Evaluation entry point
├── predict.py                  # Inference on new sequences
├── KinetiFold_mRNA_Colab.ipynb # Google Colab notebook
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt

# Demo (synthetic data, no Kinfold required)
# → Open KinetiFold_mRNA_Colab.ipynb in Google Colab

# Predict structure for a sequence (after training)
python predict.py --seq GGGAAACCCUUUGGGAAACCC \
                  --checkpoint checkpoints/best.pt \
                  --dotbracket
```

## Full Training Pipeline

### 1. Generate training data
```bash
conda install -c bioconda viennarna    # installs Kinfold binary
python src/data/generate_trajectories.py \
    --fasta rnacentral_active.fasta.gz \
    --out_dir data/trajectories/train \
    --n_seqs 500000 \
    --n_workers 16
```

### 2. Train (3-phase curriculum)
```bash
python train.py --config configs/config.yaml
```

### 3. Evaluate
```bash
python evaluate.py \
    --checkpoint checkpoints/best.pt \
    --bprna data/bpRNA_1m/bpRNA_1m.tsv \
    --trap_dir data/kinetic_traps
```

## Architecture Summary

| Component | Design | Dim |
|-----------|--------|-----|
| Node features | 4-dim one-hot + 8-dim sinusoidal PE | 12 |
| Edge features | bond type + energy + WC/wobble flags | 8 |
| GNN encoder | 4-layer edge-conditioned MPNN | hidden=128 |
| Recurrent state | GRU cell | hidden=256 |
| Context vector | [z_t ‖ s_t] | 384 |
| Structure head | Pairwise MLP → (N,N) sigmoid | — |
| Trajectory head | Per-node MLP → (N,) SHAPE delta | — |

## Ablation Variants

- `--ablation nornn` — `KinetiFoldNoRNN`: GRU hidden state zeroed every step
- `--ablation notraj` — `KinetiFoldNoTraj`: λ₂=0 (no SHAPE auxiliary loss)

## Citation

```
@misc{kinetifoldrna2026,
  title={KinetiFold-mRNA: Predicting Co-Transcriptional mRNA Folding Trajectories
         via Recurrent Graph Neural Networks},
  author={Connor},
  institution={Florida State University},
  year={2026}
}
```
