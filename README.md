<p align="center">
  <h1 align="center">PolyBracket</h1>
  <p align="center">
    <strong>Separating Repeat-Unit Syntax from Constitutional Isomerism<br>in Polymer SMILES Representations</strong>
  </p>
  <p align="center">
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python 3.10+"></a>
    <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg" alt="PyTorch"></a>
    <a href="https://www.rdkit.org/"><img src="https://img.shields.io/badge/RDKit-2023.09.6-green.svg" alt="RDKit"></a>
  </p>
</p>

---

Official implementation of:

> **Separating repeat-unit syntax from constitutional isomerism in polymer SMILES representations**
> Ziqi Wang, Xuan Xue. *Chemical Communications* (2026).

## Overview

A polymer can be written many ways without changing its periodic connectivity: move the
repeat-unit brackets and the string differs while the chain stays the same. Rewire a bond and
the string can look almost identical while the molecule becomes a distinct constitutional isomer.
Polymer language models must satisfy both demands at once, and existing pretraining strategies
satisfy them only partially.

**PECP** (periodic-equivalence contrastive pretraining) supervises the two axes jointly. Every
rewrite is verified against the closed two-unit graph: a positive pair is accepted only when the
two repeat units joined head-to-tail are graph-identical, and a negative pair is a
composition-matched, non-isomorphic structure with the same molecular formula and atom count.
The result is an encoder that is invariant to bracket placement while remaining sensitive to
connectivity.

<p align="center">
  <img src="figures/figure1.png" width="85%" alt="Two rewrite axes and the controlled comparison">
  <br>
  <em>Figure 1. The two rewrite axes (a), the shared architecture and differing positives (b), and the fixed-encoder downstream gains (c).</em>
</p>

### Key results

| Quantity | ASC baseline | PECP | Change |
|:---|:---:|:---:|:---:|
| Bracket-shift triplet accuracy | 47.8% | **83.1%** | **+35.3 pp** |
| Recall@1 (99-decoy bank) | 22.6% | **63.8%** | **+41.2 pp** |
| Shift-induced prediction SD (7 tasks) | — | — | **−13.3%** |
| Isomer discrimination (vs MLM-only ≈14%) | — | **83.1%** | — |

PECP also matches MLM-only baselines on bracket-shift stability while lowering atom-order
prediction SD by 26.9–29.0%, so it is the only recipe that holds both rewrite axes while
separating constitutional isomers.

## Method

```
             polymer SMILES
                   │
        ┌──────────┴───────────┐
        │  closed two-unit     │   join two core copies, drop the * markers,
        │  graph identity      │   compare canonical graphs in RDKit
        └──────────┬───────────┘
                   │
     equivalent ◄──┴──► non-isomorphic
          │                    │
   bracket shifts        composition-matched
   atom-order perms.     constitutional isomers
   reversed strings      (same formula, ≤5 tokens,
          │               Morgan ≥ 0.60, non-isomorphic)
          └────────┬───────────┘
                   ▼
        contrastive objective (τ = 0.1)
        768 → 768 → 256 projection
                   ▼
        12-layer ChemBERTa encoder
```

Positives: graph-verified bracket shifts, atom-order randomisations and reversed descriptions.
Negatives: composition-matched isomers that share the molecular formula and atom count.
The ASC baseline keeps the same encoder, negatives, steps and seeds but draws positives from
randomised SMILES only.

## Installation

```bash
git clone git@github.com:Ziqi-AILab/PolyBracket.git
cd PolyBracket

conda env create -f environment.yml
conda activate polyfid
pip install -e .
```

External assets are **not** redistributed here. You need:

| Asset | Source |
|:---|:---|
| `DeepChem/ChemBERTa-100M-MLM` | Hugging Face model hub |
| PI1M polymer corpus | the PI1M release; standardised by `src/polyfid/data/public_standardization.py` |
| Property datasets | MoleculeNet / published task releases, endpoints in `configs/` |

## Quick start

```bash
# 1. build the relation triplets from a standardised corpus (CPU)
python scripts/build_relations.py --config configs/relations.yaml

# 2. continued pretraining for one arm (GPU)
python scripts/run_pretraining.py --config configs/arms.yaml --arm A_eqs

# 3. structural evaluation: triplet accuracy, Recall@1, margins
python scripts/evaluate_fidelity.py --config configs/fidelity.yaml

# 4. paired intervals and the paper tables
python scripts/run_statistics.py --config configs/tasks.yaml

# 5. manuscript figures
python scripts/plot_figure2.py && python scripts/plot_figure3.py
```

Full reproduction order, compute policy and the exact configurations used in the paper are in
[`README_REPRODUCE.md`](README_REPRODUCE.md).

## Project structure

```
PolyBracket/
├── configs/                  YAML configurations (arms, tasks, relations, paths)
├── scripts/                  entry points: data, pretraining, evaluation, statistics, figures
├── slurm/                    Slurm templates (GPU) and smoke tests
├── src/polyfid/
│   ├── chemistry/            closed two-unit graph identity, SMILES handling
│   ├── data/                 corpus standardisation, splits, parquet IO
│   ├── relations/            positive families, composition-matched negatives
│   ├── masking/              boundary-focused 65/25/10 allocation
│   ├── models/               encoder and projection heads
│   ├── training/             contrastive objectives, optimisation
│   ├── evaluation/           triplet accuracy, Recall@1, property views
│   ├── analysis/             paired hierarchical bootstrap, Holm correction
│   ├── baselines/            classical, Chemprop, GRIN, PerioGT, TransPolymer
│   └── workflows/            orchestration of the multi-stage pipeline
├── tests/                    unit tests
├── environment.yml
├── requirements.txt
└── pyproject.toml
```

## Citation

```bibtex
@article{wang2026pecp,
  title   = {Separating repeat-unit syntax from constitutional isomerism in polymer SMILES representations},
  author  = {Wang, Ziqi and Xue, Xuan},
  journal = {Chemical Communications},
  year    = {2026}
}
```

## License

Released under the MIT License; see [LICENSE](LICENSE). Upstream corpora, model weights and
external baselines keep their own licenses.

## Acknowledgements

Computing resources were provided by the Supercomputing Center at Xi'an Jiaotong-Liverpool
University. This work was supported by the funding acknowledged in the manuscript.
