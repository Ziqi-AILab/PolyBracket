# pecp — code release for reproduction

This package contains the code, configurations and Slurm templates behind the
manuscript *Separating repeat-unit syntax from constitutional isomerism in polymer
SMILES representations*. It contains **no datasets, no model
weights, no checkpoints, no logs and no credentials**.

## What is here

```
src/polyfid/          library: data preparation, pretraining, evaluation, statistics
scripts/              entry points (training, evaluation, statistics, figures)
configs/              YAML configurations, including pretraining arm definitions
slurm/templates/      Slurm job templates
slurm/smoke/          small smoke-test job templates
tests/                unit tests
environment.yml       conda environment
requirements.txt      pip requirements
pyproject.toml        package metadata
```

## Environment

```bash
conda env create -f environment.yml     # or: pip install -r requirements.txt
pip install -e .                        # installs src/polyfid
```

Python 3.11+, PyTorch with CUDA, RDKit, pandas, numpy, pyarrow (required for all
`.parquet` inputs), scikit-learn, xgboost, matplotlib.

## External assets you must obtain yourself

| Asset | Version used | Where it comes from |
|---|---|---|
| ChemBERTa-100M-MLM | `DeepChem/ChemBERTa-100M-MLM` | Hugging Face model hub |
| PI1M polymer corpus | as standardised in the paper | the PI1M release; standardisation is done by `src/polyfid/data/public_standardization.py` |
| Property datasets | MoleculeNet / published task releases | see `configs/data/*.yaml` for the exact endpoints |

Nothing in this repository downloads or redistributes the upstream corpora.

## Compute policy

- **GPU work** (continued pretraining, evaluation inference) runs through Slurm
  `sbatch`, using `slurm/templates/*.sbatch`.
- **CPU work** (preprocessing, statistics, tables, figures, LaTeX) runs locally.
  Do not submit CPU jobs to a GPU partition.

## Reproduction order

1. **Standardise the corpus** (CPU)
   `scripts/` → build the standardised PI1M table and the train/val/test split.
2. **Build the relation triplets** (CPU)
   graph-identity criterion → `data/relations/train`, then the fixed decoy bank
   for `data/relations/test`. The two positive-family subsets used by the
   ablation are produced by `scripts/build_relation_family_subsets.py`.
3. **Smoke test** (GPU, minutes)
   `slurm/smoke/` — verifies the pipeline end to end on a tiny slice. Run this
   before any full job.
4. **Formal pretraining** (GPU, hours)
   `scripts/run_pretraining.py --arm <A_eqs|A_gcl|A_cut|A_trav> --seed <n> ...`
   Arms are declared in `configs/pretraining/arms.yaml`. Checkpoints land in
   `checkpoints/pretraining/<arm>/seed-<n>/`.
5. **Structural evaluation** (GPU, minutes)
   `scripts/evaluate_fidelity.py --relations ... --decoy-bank ... --checkpoint ... --base-checkpoint ...`
6. **Property views and statistics** (CPU after step 5)
   property-view generation, same-record statistics, bootstrap intervals.
7. **Figures** (CPU)
   the three main figures are redrawn from archived CSVs by
   `scripts/plot_figure2.py` and `scripts/plot_figure3.py`; `scripts/data/`
   documents the exact source of each input table.

## Code ↔ figure map

| Manuscript item | Produced by |
|---|---|
| Fig. 2a–e | `plot_figure2.py` from `per_seed_metrics.csv`, `equivalence_summary_by_seed.csv`, `relation_control_comparisons.csv`, `recognition_by_bond.csv` |
| Fig. 3a–c | `plot_figure3.py` from `per_seed_head_task_metrics.csv`, `property_bridge_intervals.csv` |
| Fig. 1 | vector composition over RDKit-drawn structures (see the figure specification in the manuscript package) |
| Structural intervals (SI §4) | `analyze_structure.py`, `mechanism_control_statistics.py` |
| Same-record intervals (SI §5) | property-view statistics modules in `src/polyfid/evaluation/` |
| Property / probe intervals (SI §6) | `completed_experiments` modules, `formal_frozen_probes` |
| Chemical groupings (SI §9–§11) | `analyze_structure.py`, `analyze_egb.py`, `analyze_ip.py` |
| Canonicalised-input control (SI §13) | `scripts/build_canonical_relation_set.py` + `evaluate_fidelity.py` |

## Reproducing the figures without any model

The two result figures depend only on archived CSV tables. Create `scripts/data/`
and place the six tables there under the names listed in `scripts/data_README.txt`
(that file also gives the original location of each table), then

```bash
cd scripts
python plot_figure2.py
python plot_figure3.py      # prints: ok 8.83 -1.15
```

reproduces the published panels offline on a CPU in seconds. The printed pair
must equal the manuscript's aggregate +8.80% and −1.18%.

## What this release does not reproduce

- Row-level predictions and the training corpus (size and upstream licence).
- The bootstrap intervals, because those need the per-record response values
  rather than the summary tables.
- The Word/PDF rendering of the manuscript itself, which lives in the manuscript
  package, not here.
