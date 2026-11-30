# PECP GPU jobs

This directory contains only GPU work. Data preparation, relation construction,
statistics, figures, and manuscript builds run locally on CPU and have no Slurm
templates.

## GPU smoke workflow

The scripts under `smoke/` exercise the real model and production
entrypoints. They are engineering checks only and their metrics must not enter
the paper tables or figures.

The five earlier smoke jobs completed successfully on 2026-08-24/25 (Slurm
jobs 122744--122748). The downstream adaptation and external-baseline paths
were subsequently exercised on the formal data and split inputs. A final
metadata-retention smoke completed on 2026-09-07 as jobs 132358, 132359,
132361, 132362, and 132363 for full adaptation, Chemprop, TransPolymer,
PerioGT, and GRIN, respectively.

| Smoke job | Resource | Execution path |
|---|---|---|
| A0 optimizer, checkpoint, and resume | 1 RTX 4090 | `[GPU-4090 → sbatch]` |
| A_eqs optimizer, relation head, checkpoint, and resume | 1 RTX 4090 | `[GPU-4090 → sbatch]` |
| One-batch embedding and fidelity forwards | 1 A800 | `[GPU-A800 → sbatch]` |
| One-epoch A_eqs LoRA adaptation on Egc fold 0 | 1 A800 | `[GPU-A800 → sbatch]` |
| One-epoch A_eqs full adaptation on Egc fold 0 | 1 A800 | `[GPU-A800 → sbatch]` |
| PerioGT checkpoint, DGL CUDA graph transfer, and one-epoch path | 1 A800 | `[GPU-A800 → sbatch]` |
| GRIN PyG CUDA optimization path | 1 A800 | `[GPU-A800 → sbatch]` |
| Chemprop same-split one-epoch path | 1 A800 | `[GPU-A800 → sbatch]` |
| TransPolymer same-split one-epoch path | 1 A800 | `[GPU-A800 → sbatch]` |

The 4090 scripts use the cluster's observed `gpu4090` partition and one GPU.
Each run keeps the formal maximum length of 256 and effective anchor batch of
256, stops after optimizer step 2, resumes from that checkpoint, and completes
step 3 under the same three-epoch schedule. Outputs are written under
`runs/smoke/4090` and the shared `checkpoints/dev` namespace.

The A800 script requires a completed checkpoint path:

```bash
export POLYFID_CHECKPOINT=/gpfs/work/che/ziqiwang21/model_verse/paper_104/checkpoints/dev/smoke/4090/SMOKE_RUN/last.pt
```

It uses the observed `gpua800` partition and calls the formal embedding and
fidelity entrypoints on the compact relation table. The 100 triplets fit in one
batch for each anchor, positive, and negative view. Outputs are written under
`runs/smoke/a800`.

No smoke script contains a QoS choice or submits another job. Before any smoke
submission, report both QoS queue counts and obtain the user's QoS choice, then
submit the two 4090 jobs. Submit the A800 smoke only after one 4090 checkpoint
has completed. The two graph-baseline A800 smokes do not depend on that
checkpoint, but they remain engineering checks and are submitted only after
the same QoS confirmation.

The two adaptation smokes use the real A_eqs seed-42 final checkpoint and the
complete Egc group-OOD fold 0 (2,028 train, 676 validation, and 676 test rows).
They retain the formal batch size 32, maximum length 256, learning rate 1e-4,
and adaptation seed 11, but stop after one complete epoch. Outputs are isolated
under `runs/smoke/a800/adaptation` and `checkpoints/dev/adaptation_smoke`; they
never occupy formal prediction or checkpoint paths. Their run records include
wall time, peak allocated CUDA memory, trainable parameter count, and saved
model-state size so the formal resource and retention policy can be fixed from
measured values.

The Chemprop and TransPolymer baseline smokes use the largest supported
TransPolymer endpoint (`Egc`), fold 0, seed 11, and the formal batch/input
settings for one epoch. Their paths include the Slurm job ID and remain under
the smoke/development namespaces, so reruns neither collide with each other
nor write into formal results. Submit their two-entry list only after the usual
queue report and QoS confirmation:

```bash
TARGET_QOS=16gpus bash scripts/launch_slurm_submitter.sh \
  slurm/smoke/baseline_external_smoke_job_list.txt
```

Chemprop records wall time, peak allocated GPU memory, and checkpoint bytes in
its smoke `run_record.json`. TransPolymer records the corresponding values in
`run/run.json`. These measurements determine formal wall-time and checkpoint
retention settings; they are not scientific results.

## Continued pretraining on RTX 4090

Development is a separate 30-job matrix:

```bash
.conda/env/bin/python scripts/generate_job_matrix.py development
```

It contains the two development seeds for A0 at all three warm-start learning
rates, B0 at all three scratch learning rates, and A_att at every warm-start
learning rate and declared boundary/interior ratio.

The generated development manifest contains 30 one-RTX-4090 jobs. The selected
submission QoS is `8gpus`; the cluster therefore runs at most eight of these
single-GPU jobs concurrently, while the active submitter keeps no more than 16
jobs in RUNNING plus PENDING state and rechecks that count before each
submission. The deferred relation review does not block this stage.

After all 30 development jobs finish, select the recipe locally from the final
validation MLM losses of seeds 13 and 37:

```bash
.conda/env/bin/python scripts/select_pretraining_recipe.py
```

This writes `configs/pretraining/selected_recipe.yaml`. The formal generator
always reads that file; it will not generate formal/control jobs before it
exists. The repaired relation tables, decoys, and typed sidecars are complete
and contain zero stereochemistry-only primary negatives, so the selected
recipe is the remaining prerequisite. Generate the two matrices separately
after that recipe exists:

```bash
.conda/env/bin/python scripts/generate_job_matrix.py formal

.conda/env/bin/python scripts/generate_job_matrix.py controls
```

These commands create 30 formal-core jobs and 12 control jobs. They never
submit jobs, and development/formal/control never share a job list. Every
continued-pretraining job requests one RTX 4090 and directly calls
`${PROJECT_DIR}/.conda/env/bin/python`.

QoS is deliberately selected only at submission time. Queue counts for both
QoS values must be reported and the choice confirmed before using the
project-local submitter. The submitter expands Slurm arrays when counting the
selected QoS, waits 300 seconds while its running-plus-pending count is 16,
pauses three seconds on both sides of each `sbatch`, and records the scheduler
response in its submission log.

For the already selected `8gpus` QoS, the development launcher command is:

```bash
TARGET_QOS=8gpus bash scripts/launch_slurm_submitter.sh \
  slurm/generated/development/development_job_list.txt
```

For a future launch, run it only after a fresh queue-count report. The current
development submitter is already active under `8gpus`. The launcher creates
one background submitter, a timestamped submission log, a nohup log, and a PID
file, then prints all paths. It also uses a persistent `accepted.tsv` beside
the job list. Restarting the launcher with the same list skips scripts already
accepted by Slurm. A failed training job can be placed alone in a new retry
list; its generated command resumes from that run's `last.pt` and exits without
training if `final_model` already exists.

## A800 evaluation templates

The static one-A800 templates map directly to implemented CLI commands:

- `templates/embedding_cache.sbatch`: representation extraction;
- `templates/fidelity_evaluate.sbatch`: fixed-decoy relation evaluation;
  `POLYFID_DECOY_BANK` points to the partition-level bank generated with the
  relation table, and optional `POLYFID_SUPPLEMENTAL_CONTROLS` adds
  endpoint-relocation and closure-rewiring controls;
- `templates/fidelity_invariance.sbatch`: randomized-SMILES, periodic-cut,
  atom-order, semantic-control, and layer-drift evaluation; it also writes the
  per-layer view caches used by property-view analysis;
- `templates/fidelity_boundary_mlm.sbatch`: atom-group MLM NLL and accuracy by
  attachment distance;
- `templates/fidelity_retention.sbatch`: fixed-mask ZINC50k molecular MLM
  retention;
- `templates/downstream_adaptation.sbatch`: one predeclared LoRA or full
  fine-tuning run;
- `templates/chemprop_baseline.sbatch`: same-split Chemprop 1.6.1 baseline;
- `templates/transpolymer_external_reference.sbatch`: one exact-split
  TransPolymer external-reference run.

Every template requests exactly one A800 from `gpua800`, invokes the project
environment directly, and leaves QoS unset until submission. These are static
entrypoints, not generated or submitted jobs.

Frozen-probe training starts only after the A800 embedding cache has been
written. It is a small head trained over fixed arrays, so `polyfid downstream
evaluate` defaults to CPU and runs locally; `--probe-state-dir` stores the three
reusable fitted head states. ECFP/RDKit Ridge and XGBoost, Tanimoto
nearest-neighbor, external-asset probing, statistics, and plotting are also
local CPU commands. These commands intentionally have no Slurm template.

The complete controlled-baseline matrix is generated by
`scripts/generate_controlled_baseline_matrix.py`. Its 16,065 classical fits are
written only as a local manifest and command list. The 5,355 Chemprop D-MPNN
fits receive separate one-A800 scripts under
`slurm/generated/controlled_baselines/chemprop`; the generator never submits
them and leaves QoS unset. Both matrices mirror all downstream folds, input
views, learning-curve fractions, and fixed group subsamples.

Applying a saved property head to already cached equivalent-view embeddings is
also a local CPU step. Run `polyfid fidelity property-views`; it writes legal
equivalent predictions at the view and record-family levels plus a family
summary, while semantic controls go to their own parquet file. It has no Slurm
template because it performs no encoder forward pass.

The full downstream matrix is described in
[`PROPERTY_VIEW_MATRIX.md`](PROPERTY_VIEW_MATRIX.md). Its generator creates 31
one-A800, partitioned view-cache jobs and 31 local representation batches. The
traversal generators are analyzed as one axis, periodic cuts are separate, and
only 100%-data fitted head states are reused.

## Full post-pretraining matrices

The deterministic formal evaluation, local frozen-probe, and supervised
adaptation matrices are generated with:

```bash
.conda/env/bin/python scripts/generate_postpretraining_matrix.py all
```

Exact counts, matched-token A0/B0 evaluation, development-only property-head
selection, output locations, PE-I view roles, and execution commands are
documented in [POSTPRETRAINING_MATRIX.md](POSTPRETRAINING_MATRIX.md). The
generator only writes manifests and scripts; it never calls `sbatch`.

## TransPolymer same-split external-reference matrix

The available TransPolymer tokenizer supports seven PECP endpoints: Egc,
Egb, Eea, Ei, Xc, EPS, and Nc. Their current split manifests each contain five
folds. Generate all task/fold/downstream-seed combinations with:

```bash
.conda/env/bin/python scripts/generate_external_baseline_matrix.py
```

The output directory is
`slurm/generated/external_reference/transpolymer/`. It contains 105 one-A800
scripts, `transpolymer_external_reference_manifest.tsv`, and
`transpolymer_external_reference_job_list.txt`. The ordering is task, fold,
then seed, with seeds 11, 22, and 33. Every job name and output path includes
all three identifiers. Runtime data stay under `runs`, final row-level
predictions stay under `results/predictions`, and learned weights go to the
Article A checkpoint root in `model_verse`.

The generator never submits jobs and none of its scripts sets QoS. Before using
the generated job list, inspect the current `8gpus` and `16gpus` queues, report
the intended concurrency and wall time, and obtain the user's QoS choice.

## PerioGT and GRIN same-split external-reference matrices

The compatible graph-model scope uses the same seven endpoints and five folds
as the TransPolymer matrix. Generate 7 local PerioGT preprocessing commands,
105 PerioGT training/evaluation jobs, and 105 GRIN jobs with:

```bash
.conda/env/bin/python scripts/generate_graph_external_baseline_matrix.py
```

The 210 training/evaluation scripts request one A800 and leave QoS unset.
PerioGT preprocessing runs locally on CPU and must finish before its training
jobs. The real checkpoint/source probes, dependency boundary, output records,
and completed CUDA smoke evidence are documented in
[`../paper/EXTERNAL_BASELINES.md`](../paper/EXTERNAL_BASELINES.md).

Run or inspect the seven PerioGT preparation rows locally with:

```bash
.conda/env/bin/python scripts/run_local_periogt_prepare_manifest.py --status
.conda/env/bin/python scripts/run_local_periogt_prepare_manifest.py --all
```

The local runner skips a task after its complete `run.json` is present, so the
same command can resume an interrupted preparation pass.

## Stable formal A800 batches

After regenerating the current formal matrices, create stable submission lists
without submitting them:

```bash
.conda/env/bin/python scripts/prepare_formal_a800_batches.py write
```

This separates adaptation by method and arm, Chemprop by endpoint, and each
external model into its own list under
`slurm/generated/formal_a800_batches/`. The project submitter keeps a persistent
accepted-job file beside each list. Inspect completed, accepted, and total rows
at any time with:

```bash
.conda/env/bin/python scripts/prepare_formal_a800_batches.py status
```

Submit one chosen batch only after the usual queue report and QoS confirmation.
For the currently selected `16gpus` QoS, the command shape is:

```bash
TARGET_QOS=16gpus bash scripts/launch_slurm_submitter.sh \
  slurm/generated/formal_a800_batches/ADAPTATION_OR_BASELINE/BATCH.txt
```

The formal scripts keep LoRA trainable states but use compact metadata for full
fine-tuning, Chemprop, TransPolymer, PerioGT, and GRIN after predictions are
written. This keeps the scientific outputs while avoiding thousands of copied
encoder checkpoints.

### Ordered remaining batches (2026-09-22)

The user authorized the remaining 6,195 jobs as one unattended sequence:
LoRA B_eqs (420), full A0 (210), full A_eqs (210), then all Chemprop
endpoints (5,355). The batch order is stored in
`generated/formal_a800_batches/remaining_sequence_20260922.txt`.

`scripts/submit_formal_batch_sequence.sh` runs in the foreground, calls the
existing QoS-limited submitter one batch at a time, and waits until that batch
leaves Slurm before starting the next. Each batch retains its own
`BATCH.txt.accepted.tsv`, so the existing status command and restart behavior
continue to work. Leaving the queue is not a scientific result check; failed
jobs remain visible in Slurm accounting and need a separate retry list.

The sequence uses one `nohup bash scripts/submit_formal_batch_sequence.sh ...`
process hosted by a user-level systemd service, as ordinary detached children
have previously been terminated by the session environment. The timestamped
`.command.txt`, `.systemd.pid`, `.log`, and `.nohup.log` in `logs/` record the
exact invocation, process, and progress. Do not start a second submitter for
any batch while this sequence is active.
