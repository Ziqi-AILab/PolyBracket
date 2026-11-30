#!/usr/bin/env bash
# Run the local property-view head evaluations after every formal cache is complete.

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 EMBEDDING_MANIFEST ACCEPTED_TSV LOCAL_COMMAND_LIST" >&2
  exit 2
fi

embedding_manifest="$1"
accepted_list="$2"
local_commands="$3"
project_dir="/gpfs/work/che/ziqiwang21/Chem/paper_104"
poll_seconds=60

cd "${project_dir}"
expected_jobs="$(( $(wc -l < "${embedding_manifest}") - 1 ))"

while true; do
  accepted_jobs=0
  [[ -f "${accepted_list}" ]] && accepted_jobs="$(wc -l < "${accepted_list}")"
  printf '%s formal_property_view_submitted=%s/%s\n' \
    "$(date '+%Y-%m-%dT%H:%M:%S%z')" "${accepted_jobs}" "${expected_jobs}"
  if (( accepted_jobs == expected_jobs )); then
    break
  fi
  sleep "${poll_seconds}"
done

mapfile -t job_ids < <(
  awk -F '\t' 'NF >= 2 {print $2}' "${accepted_list}" |
    grep -oE '[0-9]+'
)

while true; do
  completed=0
  for job_id in "${job_ids[@]}"; do
    state="$(
      sacct -X -j "${job_id}" -n -o State 2>/dev/null |
        awk 'NF {print $1; exit}' |
        cut -d+ -f1
    )"
    case "${state}" in
      COMPLETED)
        completed=$((completed + 1))
        ;;
      FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED)
        echo "Formal property-view cache job ${job_id} ended in ${state}." >&2
        exit 1
        ;;
    esac
  done
  printf '%s formal_property_view_complete=%s/%s\n' \
    "$(date '+%Y-%m-%dT%H:%M:%S%z')" "${completed}" "${expected_jobs}"
  if (( completed == expected_jobs )); then
    break
  fi
  sleep "${poll_seconds}"
done

"${project_dir}/.conda/env/bin/python" - "${embedding_manifest}" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

manifest = pd.read_csv(sys.argv[1], sep="\t")
for row in manifest.itertuples(index=False):
    record = json.loads(Path(row.run_record).read_text(encoding="utf-8"))
    if record.get("status") != "complete":
        raise SystemExit(f"incomplete property-view run record: {row.run_record}")
    if int(record.get("metrics", {}).get("encoded_views", -1)) != 117884:
        raise SystemExit(f"unexpected encoded-view count: {row.run_record}")
    registry = pd.read_csv(Path(row.output_directory) / "registry.tsv", sep="\t")
    if int(registry["views"].sum()) != 117884:
        raise SystemExit(f"unexpected cache registry count: {row.output_directory}")
print(f"formal property-view caches accepted: {len(manifest)} representations")
PY

command_count=0
while IFS= read -r command || [[ -n "${command}" ]]; do
  [[ -z "${command}" || "${command}" == \#* ]] && continue
  command_count=$((command_count + 1))
  printf '%s local_property_view_batch=%s/%s\n' \
    "$(date '+%Y-%m-%dT%H:%M:%S%z')" "${command_count}" "${expected_jobs}"
  bash -lc "${command}"
done < "${local_commands}"

printf '%s local_property_view_batches_complete=%s\n' \
  "$(date '+%Y-%m-%dT%H:%M:%S%z')" "${command_count}"
