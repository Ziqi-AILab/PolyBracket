#!/usr/bin/env bash
# Submit an ordered sequence of existing batches with one foreground process.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: TARGET_QOS={8gpus|16gpus} $0 BATCH_SEQUENCE" >&2
  exit 2
fi
: "${TARGET_QOS:?Set the user-selected QoS.}"

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sequence="$(realpath "$1")"
cd "${project_dir}"
mkdir -p logs
submit_log="${SUBMIT_LOG:-${project_dir}/logs/submit_sequence_$(date +%Y%m%d_%H%M%S).log}"

record() {
  printf '%s %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$*" | tee -a "${submit_log}"
}

record "SEQUENCE_START qos=${TARGET_QOS} sequence=${sequence}"
while IFS= read -r batch || [[ -n "${batch}" ]]; do
  [[ -z "${batch}" || "${batch}" == \#* ]] && continue
  batch="$(realpath "${batch}")"
  accepted="${batch}.accepted.tsv"
  record "BATCH_START batch=${batch}"
  SUBMIT_LOG="${submit_log}" ACCEPTED_LIST="${accepted}" \
    bash scripts/submit_slurms_limited.sh "${batch}"

  # Wait for this batch only; other projects need not finish before proceeding.
  job_ids="$(awk -F '\t' '{split($2, response, " "); print response[4]}' "${accepted}" | paste -sd, -)"
  while [[ -n "${job_ids}" ]]; do
    active="$(squeue -r -u "${USER}" -h -o '%A' | \
      awk -v ids="${job_ids}" 'BEGIN {n=split(ids,a,","); for(i=1;i<=n;i++) wanted[a[i]]=1} $1 in wanted {active++} END {print active+0}')"
    (( active == 0 )) && break
    record "BATCH_WAIT batch=${batch} active=${active}; waiting 300 seconds"
    sleep 300
  done
  record "BATCH_LEFT_QUEUE batch=${batch}; scientific results are checked separately"
done < "${sequence}"
record "SEQUENCE_FINISHED: all listed batches submitted and no longer in the queue"
