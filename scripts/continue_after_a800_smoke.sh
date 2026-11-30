#!/usr/bin/env bash
# Continue from an accepted A800 smoke to the formal evaluation submitter.

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 SMOKE_JOB_ID SMOKE_REPORT FORMAL_JOB_LIST" >&2
  exit 2
fi

smoke_job_id="$1"
smoke_report="$2"
formal_job_list="$3"
project_dir="/gpfs/work/che/ziqiwang21/Chem/paper_104"
poll_seconds=60

cd "${project_dir}"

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
      echo "A800 smoke did not complete; formal evaluation will not be submitted." >&2
      exit 1
      ;;
  esac
  sleep "${poll_seconds}"
done

"${project_dir}/.conda/env/bin/python" - "${smoke_report}" <<'PY'
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
report = json.loads(report_path.read_text(encoding="utf-8"))
if report.get("engineering_smoke_only") is not True:
    raise SystemExit("smoke report is not marked as engineering-only")
if int(report.get("relation_rows", 0)) != 100:
    raise SystemExit("smoke report does not contain the expected 100 relation rows")
shape = list(report.get("embedding_shape", ()))
if len(shape) != 2 or shape[0] != 100 or shape[1] <= 0:
    raise SystemExit(f"unexpected smoke embedding shape: {shape}")
for key in ("embedding_output", "fidelity_output"):
    if not Path(report[key]).exists():
        raise SystemExit(f"missing smoke output: {report[key]}")
print(f"smoke accepted: rows=100 embedding_shape={shape}")
PY

formal_submit_log="${project_dir}/logs/formal_evaluation_submit_after_smoke_${smoke_job_id}.log"
formal_accepted_list="${formal_job_list}.accepted.tsv"

TARGET_QOS=8gpus \
SUBMIT_LOG="${formal_submit_log}" \
ACCEPTED_LIST="${formal_accepted_list}" \
bash "${project_dir}/scripts/submit_slurms_limited.sh" "${formal_job_list}"
