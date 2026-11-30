# PECP post-pretraining execution matrix

The complete matrix is generated from `configs/paths.yaml`; the generator does
not submit jobs:

```bash
.conda/env/bin/python scripts/generate_postpretraining_matrix.py all
```

This produces the final-checkpoint evaluation, token-efficiency, adaptation,
and formal frozen-probe plans. Property-head development is added by the same
command once `configs/pretraining/selected_recipe.yaml` exists; it also has an
explicit standalone command below.

| Matrix | Exact size | Resource | Execution path |
|---|---:|---|---|
| Formal encoder/fidelity evaluation | 186 jobs | 1 A800 per job | `[GPU-A800 → sbatch]` |
| Targeted mechanism-control evaluation | 12 jobs | 1 A800 per job | `[GPU-A800 → sbatch]` |
| A0/B0 token-efficiency MLM | 60 jobs | 1 A800 per job | `[GPU-A800 → sbatch]` |
| LoRA and full adaptation | 2,940 jobs | 1 A800 per job | `[GPU-A800 → sbatch]` |
| Frozen probes | 55,335 local runs, each fitting head seeds 11/22/33 | local CPU | `[CPU → local, no sbatch]` |
| Property-head LR development | 4 embedding jobs + 600 local probe runs | 1 A800 / local CPU | `[Mixed → split local CPU and sbatch GPU stages]` |

The 31 evaluated representations are one fixed ChemBERTa reference (`C`,
recorded once with representation seed 0) and 30 independent continued-
pretraining checkpoints (six arms times five seeds). Trained representations
use the file checkpoint
`model_verse/paper_104/checkpoints/pretraining/<arm>/seed-<seed>/token-100.pt` and
always receive the shared ChemBERTa directory as `--base-checkpoint`.

## Formal A800 evaluation

`slurm/generated/postpretraining/evaluation/evaluation_manifest.tsv` contains
six jobs for each representation:

1. the common structure-only downstream embedding universe;
2. a separate PE-I structure+metadata embedding cache;
3. fixed-test relation retrieval and topology separation;
4. equivalent-view invariance and layer drift on the same fixed fidelity rows;
5. atom-group boundary MLM on those rows;
6. fixed-mask ZINC50k MLM retention.

The accompanying `evaluation_job_list.txt` is suitable for the project submitter
after the user chooses a QoS. No generated sbatch file contains a QoS setting.

## Targeted mechanism-control evaluation

`slurm/generated/postpretraining/mechanism_controls/` contains only the
evaluation matched to each three-seed control: boundary-local MLM for
matched-random and permuted-boundary masking, and fixed-test relation fidelity
for equivalence-only and topology-negative-only. This gives 12 one-A800 jobs
with a 15-minute wall-time request. Their outputs use the existing
`results/metrics/fidelity/boundary_mlm/` and `results/metrics/fidelity/relations/`
roots so the analysis loaders can find them. Relation controls remain separate
from the seven-arm Figure 4 panel.

Generate this matrix without submitting it using:

```bash
.conda/env/bin/python scripts/generate_postpretraining_matrix.py \
  mechanism-control-evaluation
```

## Matched-token efficiency

`slurm/generated/postpretraining/token_efficiency/` contains A0 and B0 at
1%, 5%, 10%, 25%, 50%, and 100% of the same non-padding-token schedule for all
five formal seeds. Fractions 1--50 read `token-001.pt` through `token-050.pt`;
100% reads the retained `token-100.pt` state. Every checkpoint is evaluated on
the fixed PI1M validation split using
the same seed-10407 uniform 15% whole-atom mask.

This 60-job matrix supplies the pretraining-token efficiency evidence for H1
and Figure 3. It is separate from the six final-checkpoint evaluation stages.

## Frozen probes run locally

The frozen-probe plan is written to
`runs/manifests/frozen_probes/frozen_probe_manifest.tsv`. It covers every
declared task, protocol, fold, learning-curve fraction and subsample. Fractions
below 100% use five fixed sampling repeats; 100% has one run because all five
would contain the identical training groups. Each manifest row fits all three
head seeds.

PE-I uses `official_group_disjoint` throughout. Its structure-only view is the
primary controlled comparison; structure+metadata is a separately labelled
secondary reference and is never pooled into the primary aggregate.

The shared head learning rate remains unresolved until development is complete.
After `configs/pretraining/selected_recipe.yaml` exists, generate the
development-only head matrix:

```bash
.conda/env/bin/python scripts/generate_postpretraining_matrix.py \
  property-head-development
```

This creates four A800 embedding jobs (A0 development seeds 13 and 37, each
with structure-only and PE-I metadata views) and 600 local CPU fits: 100
full-data task/protocol/fold/view units times two development seeds times the
three declared learning rates. It never uses a formal representation seed.
After the four caches and 600 local rows finish, select the common learning
rate from validation metrics only:

```bash
.conda/env/bin/python scripts/select_property_head_from_development.py \
  --manifest runs/manifests/property_head_development/property_head_development_manifest.tsv
```

The selector writes `configs/downstream/selected_property_head.yaml`. It gives
each task/protocol/input-view validation unit equal weight, then the formal
probe runner reads that selected recipe. Run one formal manifest row locally:

```bash
.conda/env/bin/python scripts/run_local_probe_manifest.py \
  --manifest runs/manifests/frozen_probes/frozen_probe_manifest.tsv \
  --row-index 0
```

Use `--all --start-index START --stop-index STOP` for a local shard. This runner
invokes `scripts/evaluate_downstream.py` with `--device cpu`; there is no
frozen-probe Slurm path.

The complete formal matrix is run locally with persistent workers so datasets,
split tables and embedding caches are reused instead of reopened for every row:

```bash
.conda/env/bin/python scripts/run_formal_frozen_probes.py \
  --workers 8 --threads-per-worker 4
```

All 55,335 rows still fit head seeds 11, 22 and 33 and write per-sample
predictions plus validation metrics. Probe states are retained only for the
3,007 full-data, non-retention rows consumed by the equivalent property-view
analysis; low-data and molecular-retention rows do not need reusable states.

## Supervised adaptation

`slurm/generated/postpretraining/adaptation/adaptation_manifest.tsv` expands the
declared matrix without adding tasks. The same rows are also separated into
`lora_manifest.tsv`/`lora_job_list.txt` and
`full_manifest.tsv`/`full_job_list.txt`:

- LoRA: six trained arms, five representation seeds, three adaptation seeds,
  EA/IP family-OOD (nine folds each), and Egc/Xc group-OOD (five folds each):
  2,520 jobs.
- Full fine-tuning: A0 and A_eqs, five representation seeds, three adaptation
  seeds, EA family-OOD (nine folds), and Egc group-OOD (five folds): 420 jobs.

These are independent one-A800 jobs. Their job list must be submitted in
bounded batches; generating the list is not authorization to submit it.

The formal retention policy is explicit in the manifest. All 2,520 LoRA jobs
retain their compact trainable state (about 1.98 MB per job in the A800 smoke,
or about 4.66 GiB for the full matrix). The 420 full-fine-tuning jobs complete
validation selection and held-out prediction in memory, then retain the
predictions, `RunRecord`, and a small JSON model description instead of a
91.7-million-parameter tensor copy. The full-adaptation smoke continues to
retain its trainable state for measured resource accounting.
