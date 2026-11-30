# Equivalent-view property prediction matrix

This experiment asks whether a fitted downstream head changes its prediction
when the same in-scope repeat unit is written differently. It reuses the
100%-label frozen heads; it does not fit a new head on augmented inputs.

The two reported axes are:

- `traversal`: randomized SMILES and explicit atom-order permutations pooled as
  two generators of the same traversal axis;
- `periodic_cut`: verified alternative repeat windows of the same two-cell
  periodic identity.

The valid reference prediction is included once when computing each
within-record standard deviation. H-capped and marker-substituted inputs remain
in the separate applicability-control analysis and never enter these standard
deviations.

The rebuilt default formal census reports no view-generation failures.

## Dependency order

1. Generate the full frozen-probe matrix and build the project evaluation
   inputs.
2. Build test-only equivalent views locally:

   ```bash
   .conda/env/bin/python scripts/build_property_view_inputs.py
   ```

3. Generate, but do not submit, the execution matrices:

   ```bash
   .conda/env/bin/python scripts/generate_property_view_matrix.py
   ```

4. After QoS confirmation, run the 31 one-A800 embedding jobs listed in
   `slurm/generated/property_views/embedding_job_list.txt`.
5. After the corresponding 100%-data probe states exist, run the 31 local CPU
   representation batches listed in
   `runs/manifests/property_views/property_view_local_command_list.txt`.

One A800 job loads a representation checkpoint once and writes separate caches
for each dataset/input-view partition. This avoids repeating the encoder pass
for every task, fold, or head seed. Local prediction then covers 97 declared
task/protocol/fold/input-view units per representation and the three head seeds.
At 100% labels there is one subsample only. The molecular retention tasks are
not polymer property-view endpoints, OpenPoly is excluded while its formal
retention setting is false, and `C` is one fixed reference rather than five
artificial repeats.

Each A800 cache run also writes one compact record under `runs/property_views/`
with its command, seed, paths, cache counts, elapsed time, and CUDA peak memory
when CUDA exposes it.

The output hierarchy under `results/predictions/property_views/` contains
per-view predictions, per-record axis standard deviations, and family summaries.
Representation-level combined summaries are written to
`results/statistics/property_views/`.

The local input build writes `task_scope_census.tsv` and
`task_failure_reasons.tsv` beside the view registry. These tables keep
randomized traversal, explicit atom-renumber, and periodic-cut coverage
separate for every declared task/protocol/fold/input-view unit.
