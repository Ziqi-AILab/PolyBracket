# Continued-pretraining submission status

## Current stage

The engineering chain, relation P0 inputs, and all 30 development runs are
complete: six A0, six B0, and 18 A_att configurations. Recovery jobs
124503--124514 all completed successfully.

The development-only selector fixed the formal recipe as:

```text
warm-start learning rate = 0.0001
scratch learning rate    = 0.0001
boundary fraction        = 0.65
interior fraction        = 0.25
remaining random fraction = 0.10
```

All 30 formal six-arm jobs completed under the user-selected `8gpus` QoS:
B0, A0, A_att, A_gcl, A_eqs, and B_eqs each have five completed seeds. Each
formal run retains the declared 1%, 5%, 10%, 25%, 50%, and 100% token
snapshots, plus `last.pt` and `final_model/`.

After explicit user confirmation, 66 redundant development/smoke intermediate
checkpoints were removed on 2026-08-29. This released 73,046,821,702 bytes
(68.03 GiB), reducing the PECP checkpoint tree from 294.94 GiB to 226.91
GiB. All 30 development `last.pt` files and final models remain. The formal
inventory was untouched: all 146 existing 1%, 5%, 10%, 25%, 50%, and 100%
token snapshots remain unchanged.

The 11 quota-interrupted formal runs were resubmitted to `8gpus` as jobs
125032--125042 on 2026-08-29, and all completed successfully. The retry list
used `--resume-existing`: eight runs resumed from readable checkpoints and
three early B_eqs runs restarted from the beginning.

After the formal matrix completed, a conservative development-checkpoint
cleanup removed smoke, integration-smoke, external-smoke, and unselected pilot
checkpoint directories. This reduced the PECP checkpoint tree from about
274G to about 236G while retaining all formal snapshots and the selected
development recipe checkpoints.

The 12 four-mechanism control jobs were submitted to the same `8gpus` QoS on
2026-08-29 as jobs 125082--125093 and all completed successfully.

The 200-row relation review is deferred and does not block training. The blank
sheet is retained for later use, with Chinese instructions in
`paper/MANUAL_RELATION_REVIEW_GUIDE_ZH.md`.

## Resources and execution path

| Stage | Jobs | Resource per job | QoS and concurrency | Execution path |
|---|---:|---|---|---|
| Development recipe selection | 30 complete | 1 × RTX 4090, 8 CPU, 64 GB, up to 3 days | `8gpus`; complete | `[GPU-4090 → sbatch]` |
| Select one recipe from completed development runs | Complete | Local CPU | No Slurm | `[CPU → local, no sbatch]` |
| Formal six-arm pretraining | 30 complete | 1 × RTX 4090, 8 CPU, 64 GB, up to 3 days | `8gpus`; complete | `[GPU-4090 → sbatch]` |
| Four mechanism controls | 12 complete | 1 × RTX 4090, 8 CPU, 64 GB, up to 3 days | `8gpus`; complete | `[GPU-4090 → sbatch]` |

The selected QoS is `8gpus`. Queue occupancy is dynamic and is therefore read
again immediately before submission rather than copied into this file.

The reusable launcher is:

```bash
TARGET_QOS=8gpus bash scripts/launch_slurm_submitter.sh \
  slurm/generated/formal/formal_job_list.txt
```

From an ordinary login shell, it writes the timestamped submit log, nohup log,
PID file, and persistent list of Slurm-accepted scripts under the project.
For reference, the completed development accepted-job record is
`slurm/generated/development/development_job_list.txt.accepted.tsv`. The final
14 jobs were accepted as IDs 124293--124306; their completed submission log is
`logs/submit_20260827_082731.remaining14.log`, with the submitter PID recorded in
`logs/submit_20260827_082731.remaining14.pid`. The submitter exited normally
after reaching 30/30 accepted scripts.

Twelve of those jobs were affected by a shared checkpoint-write/launch incident.
Resume removes metric rows newer than the restored optimizer step, so
interrupted progress is retrained without duplicating the trajectory.

The 12 affected configurations were resubmitted to the same `8gpus` QoS as IDs
124325--124336, but concurrent large checkpoint writes again failed. The
training entry now chooses the readable checkpoint with the greatest persisted
optimizer step rather than only looking for `last.pt`. Recoverable progress is
five runs at 50%, one at 10%, and one at 5%; five runs have no persisted state.
The recovery records are:

```text
slurm/generated/development/retry_20260827_failed12_job_list.txt
slurm/generated/development/retry_20260827_failed12_job_list.txt.accepted.tsv
logs/submit_20260827_101316.retry12.log
logs/submit_20260827_101316.retry12.nohup.log
logs/submit_20260827_101316.retry12.pid
```

Redundant development checkpoints were removed after an explicit 30-run
manifest audit. The cleanup deleted 136 files and released 140.076 GiB; the
development checkpoint directory fell from 194.104 GiB to 54.029 GiB. Complete
runs retain `last.pt` and `final_model/`; incomplete runs retain their highest
readable training state. Smoke directories and formal `checkpoints/pretraining`
were not touched. The exact deleted-file record is
`runs/development_checkpoint_cleanup_20260827.tsv`.

The recovered A_att development runs later regenerated intermediate token
checkpoints. A second user-confirmed cleanup removed 49 such token checkpoints
plus 17 obsolete integration/GPU smoke token or resume-source checkpoints. It
released another 68.03 GiB. This cleanup retained the latest training state and
final model for every development run and did not remove any formal snapshot.

The current checkpoint path first serializes each training state in node-local
temporary storage, then uses one checkpoint-root file lock to publish large
writes to GPFS sequentially. Token checkpoints, `last.pt`, and the final model
use the same lock. The final model is also assembled locally and only appears
as `final_model/` after its complete directory has been copied. The complete
test suite passes (166 tests).

The 12 remaining configurations were resubmitted after this repair as IDs
124503--124514 and all completed successfully. The submission records are:

```text
slurm/generated/development/retry_20260827_serial12_job_list.txt
slurm/generated/development/retry_20260827_serial12_job_list.txt.accepted.tsv
logs/submit_20260827_144126.serial12.log
logs/submit_20260827_144126.serial12.nohup.log
logs/submit_20260827_144126.serial12.pid
```

## Development matrix

The generated files are:

```text
slurm/generated/development/development_manifest.tsv
slurm/generated/development/development_job_list.txt
```

The 30 jobs consist of:

- 6 A0 jobs: three warm-start learning rates × seeds 13 and 37;
- 6 B0 jobs: three scratch learning rates × seeds 13 and 37;
- 18 A_att jobs: three warm-start learning rates × three boundary ratios ×
  seeds 13 and 37.

Every job keeps the formal PI1M split, three epochs, maximum length 256 and
effective anchor batch 256. Output directories are unique. A partially
completed run resumes from its highest-progress readable checkpoint; an already
completed run is not trained again.

## Selected recipe and generated formal matrices

The recipe was selected locally from the final validation MLM losses of only
development seeds 13 and 37:

```bash
.conda/env/bin/python scripts/select_pretraining_recipe.py
```

The resulting decision and its per-seed losses are recorded in
`configs/pretraining/selected_recipe.yaml`. Formal seeds were not used for
selection. The generated inputs are:

```text
slurm/generated/formal/formal_manifest.tsv
slurm/generated/formal/formal_job_list.txt
slurm/generated/controls/controls_manifest.tsv
slurm/generated/controls/controls_job_list.txt
```

Formal contains B0, A0, A_att, A_gcl, A_eqs, and B_eqs for seeds 42, 123,
777, 2025, and 2026. Controls contain matched-random masking,
permuted-boundary masking, equivalence-only, and topology-negative-only for
seeds 42, 123, and 777.

All 42 scripts pass shell validation, request one RTX 4090, use effective
anchor batch 256, and have unique output and checkpoint destinations. Relation
arms resolve the repaired 10,000-row training table at
`data/relations/train/pi1m_triplets.parquet`. The focused scientific and Slurm
tests pass (47 tests).

The original managed submitter stopped after the interactive tool session
ended. It accepted only the first four jobs. Submission resumed through a
persistent user service using the same accepted list, skipped those four
entries, and completed the 30-job list on 2026-08-28 at 19:23:

```text
Unit: pecp-formal-submit-20260828_150603.service
PID: 1340722
PID file: logs/submit_20260828_150603.systemd.pid
Unit file: logs/submit_20260828_150603.systemd.unit
Submit log: logs/submit_20260828_150603.systemd.log
Accepted jobs: slurm/generated/formal/formal_job_list.txt.accepted.tsv
```

It enforced the 16-job running-plus-pending limit for `8gpus`, waited 300
seconds whenever that limit was full, and never switched QoS. The transient
service exited successfully after recording `Submission list complete`.

The quota-retry submission records are:

```text
Retry list: slurm/generated/formal/retry_20260829_quota11_job_list.txt
Accepted jobs: slurm/generated/formal/retry_20260829_quota11_job_list.txt.accepted.tsv
Submit log: logs/submit_20260829_033520.quota11.systemd.log
PID file: logs/submit_20260829_033520.quota11.systemd.pid
Unit file: logs/submit_20260829_033520.quota11.systemd.unit
Slurm IDs: 125032--125042
```

The control submission records are:

```text
Control list: slurm/generated/controls/controls_job_list.txt
Accepted jobs: slurm/generated/controls/controls_job_list.txt.accepted.tsv
Submit log: logs/submit_20260829_142737.controls.systemd.log
PID file: logs/submit_20260829_142737.controls.systemd.pid
Unit file: logs/submit_20260829_142737.controls.systemd.unit
Slurm IDs: 125082--125093
```
