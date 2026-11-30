#!/usr/bin/env bash
# Validate the property-view smoke, run its local head reuse step, then submit formal caches.

set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 SMOKE_ACCEPTED_TSV SMOKE_RUN_RECORD SMOKE_PREDICTION_MANIFEST FORMAL_JOB_LIST" >&2
  exit 2
fi

smoke_accepted="$1"
smoke_run_record="$2"
smoke_prediction_manifest="$3"
formal_job_list="$4"
project_dir="/gpfs/work/che/ziqiwang21/Chem/paper_104"
poll_seconds=60

: "${TARGET_QOS:?Set TARGET_QOS to the user-selected 8gpus or 16gpus QoS.}"
if [[ "${TARGET_QOS}" != "8gpus" && "${TARGET_QOS}" != "16gpus" ]]; then
  echo "TARGET_QOS must be 8gpus or 16gpus; received ${TARGET_QOS}" >&2
  exit 2
fi

cd "${project_dir}"

while [[ ! -s "${smoke_accepted}" ]]; do
  printf '%s waiting_for_smoke_submission\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')"
  sleep "${poll_seconds}"
done

smoke_response="$(awk -F '\t' 'NF >= 2 {value=$2} END {print value}' "${smoke_accepted}")"
smoke_job_id="$(grep -oE '[0-9]+' <<<"${smoke_response}" | tail -n 1)"
if [[ -z "${smoke_job_id}" ]]; then
  echo "Could not read the smoke job ID from ${smoke_accepted}" >&2
  exit 1
fi

while true; do
  smoke_state="$(
    sacct -X -j "${smoke_job_id}" -n -o State 2>/dev/null |
      awk 'NF {print $1; exit}' |
      cut -d+ -f1
  )"
  printf '%s smoke_job=%s state=%s\n' \
    "$(date '+%Y-%m-%dT%H:%M:%S%z')" "${smoke_job_id}" "${smoke_state:-UNKNOWN}"
  case "${smoke_state}" in
    COMPLETED)
      break
      ;;
    FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED)
      echo "Property-view smoke did not complete; formal caches will not be submitted." >&2
      exit 1
      ;;
  esac
  sleep "${poll_seconds}"
done

"${project_dir}/.conda/env/bin/python" - "${smoke_run_record}" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

record_path = Path(sys.argv[1])
record = json.loads(record_path.read_text(encoding="utf-8"))
if record.get("status") != "complete" or record.get("method") != "A_eqs":
    raise SystemExit("property-view smoke run record is incomplete")
if int(record.get("seed", -1)) != 42:
    raise SystemExit("property-view smoke used the wrong representation seed")
output = Path(record["output_path"])
expected = (
    "transpolymer_pe_i_official__structure_only.npz",
    "transpolymer_pe_i_official__structure_plus_metadata.npz",
)
for name in expected:
    path = output / name
    with np.load(path, allow_pickle=False) as values:
        if len(values["sample_ids"]) != 103 or values["embeddings"].shape[0] != 103:
            raise SystemExit(f"unexpected smoke cache rows: {path}")
print("property-view A800 smoke cache accepted: 2 partitions, 206 views")
PY

local_log="${project_dir}/logs/property_view_smoke_local_${smoke_job_id}.log"
"${project_dir}/.conda/env/bin/python" \
  "${project_dir}/scripts/run_local_property_view_manifest.py" \
  --manifest "${smoke_prediction_manifest}" \
  --representation-label A_eqs_seed-42 >"${local_log}" 2>&1

"${project_dir}/.conda/env/bin/python" - "${smoke_run_record}" <<'PY'
import json
import sys
from pathlib import Path

output = Path(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["output_path"])
destinations = [
    output / "predictions" / input_view / f"head-seed-{head_seed}"
    for input_view in ("structure_only", "structure_plus_metadata")
    for head_seed in (11, 22, 33)
]
for destination in destinations:
    report = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    if int(report["equivalent_view_predictions"]) != 103:
        raise SystemExit(f"unexpected local smoke prediction rows: {destination}")
    for name in (
        "equivalent_view_predictions.parquet",
        "equivalent_view_within_record.parquet",
        "equivalent_view_family_summary.csv",
    ):
        if not (destination / name).is_file():
            raise SystemExit(f"missing local smoke output: {destination / name}")
print("property-view local smoke accepted: 2 input views x 3 frozen heads")
PY

formal_submit_log="${project_dir}/logs/property_view_formal_submit_after_smoke_${smoke_job_id}.log"
formal_accepted_list="${formal_job_list}.accepted.tsv"
TARGET_QOS="${TARGET_QOS}" \
SUBMIT_LOG="${formal_submit_log}" \
ACCEPTED_LIST="${formal_accepted_list}" \
bash "${project_dir}/scripts/submit_slurms_limited.sh" "${formal_job_list}"
