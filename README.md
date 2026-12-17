# RankSplit

Code for the paper **RankSplit Distillation for Graph-to-MLP Transfer: Target,
Over-Target, and Below-Target Relations**.

## Overview

Logit-based graph knowledge distillation (GKD) trains a lightweight MLP student
from the output distribution of a pre-trained GNN teacher, enabling graph-free
inference. The standard KL objective, however, transfers the teacher's
probability on the target class, which is suppressed when the teacher errs,
and treats all non-target classes as a single block.

RankSplit reorganizes the soft-label objective around the rank of the target
class. Starting from an exact decomposition of the KL divergence, it aligns the
student's probability on the target class with the teacher's top-1 confidence
and partitions the non-target classes at the target class into separately
normalized Over-Target and Below-Target groups. The objective is not tied to a
particular divergence and can be plugged into existing logit-based GKD
pipelines without additional inference cost.

## Structure

```
.
├── RankSplit.py                 # RankSplit loss (Eq. (6) of the paper)
├── README.md
└── code/
    ├── RankSplit.py             # same loss, imported by the training code
    ├── train_teacher.py         # step 1: train the GNN teacher
    ├── train_student.py         # step 2: distill the MLP student
    ├── train_and_eval.py        # training / evaluation loops
    ├── models.py                # GNN and MLP models
    ├── dataloader.py            # data loading, splits, teacher outputs
    ├── data_preprocess.py       # CPF data preprocessing
    ├── utils.py                 # logging, seeding, config helpers
    ├── train.conf.yaml          # hyper-parameters
    ├── requirements.txt
    └── data/cora.npz
```

## Requirements

Python >= 3.8, PyTorch, DGL, numpy, scipy, scikit-learn, pandas, PyYAML, pytz,
ogb, category_encoders.

```bash
pip install -r code/requirements.txt
```

## Training workflow

Run from `code/`:

```bash
# 1) train the GNN teacher
python train_teacher.py

# 2) distill the MLP student with RankSplit
python train_student.py
```

The student runs one seed (seed 0) by default; `--num_exp 10` repeats seeds 0-9 and reports the
mean and standard deviation. `--device 0` runs the student on GPU (default is
CPU). Outputs are saved under `outputs/<dataset>/`.

## Configuration

Hyper-parameters are set in `code/train.conf.yaml`; the defaults are
`alpha=30`, `beta=20`, `kd_temperature=1.0`, `lamb=0` and
`distill_target=pseudo`. `--kd_loss kl` runs the plain KL (GLNN) baseline.
Other datasets can be placed in `code/data/` and configured in the same file.

## Loss

For a node with target class $c$, let $p^T$ and $p^S$ be the teacher's and the
student's probability vectors, and $\hat p^T=\max_k p_k^T$ the teacher's top-1
confidence. With $O=\{k\neq c: p_k^T\ge p_c^T\}$ (Over-Target) and
$B=\{k\neq c: p_k^T<p_c^T\}$ (Below-Target):

- $L_{\mathrm{tar}}$: binary KL between $[\hat p^T, 1-\hat p^T]$ and $[p_c^S, 1-p_c^S]$;
- $L_{\mathrm{over}}$: conditional KL between $p^T$ and $p^S$ on $O$;
- $L_{\mathrm{below}}$: conditional KL between $p^T$ and $p^S$ on $B$.

The objective is
$L=(1-\lambda)(100\,L_{\mathrm{tar}}+\alpha L_{\mathrm{over}}+\beta L_{\mathrm{below}})+\lambda L_{\mathrm{hard}}$.

## Plug-and-play usage

`RankSplit.py` at the repository root is self-contained (PyTorch only) and can
be imported directly by any logit-based GKD pipeline. Replace the existing
distillation term with `ranksplit_loss`; no change to the teacher, the student,
or the training pipeline is required, and there is no additional inference cost:

```python
import torch
from RankSplit import ranksplit_loss

kd_loss = ranksplit_loss(
    logits_student,   # (B, C) student logits
    logits_teacher,   # (B, C) teacher logits or log-probabilities
    target,           # (B,) target class indices
)

loss = (1 - lamb) * kd_loss + lamb * torch.nn.CrossEntropyLoss()(logits_student, target)
```

