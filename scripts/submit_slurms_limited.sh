#!/usr/bin/env bash
# Submit an explicit list of GPU Slurm jobs with the selected queue class.
# This script never selects a queue class itself.

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: TARGET_QOS={8gpus|16gpus} $0 JOB_LIST" >&2
  exit 2
fi

: "${TARGET_QOS:?Set TARGET_QOS to 8gpus or 16gpus before submitting.}"
if [[ "${TARGET_QOS}" != "8gpus" && "${TARGET_QOS}" != "16gpus" ]]; then
  echo "TARGET_QOS must be 8gpus or 16gpus; received ${TARGET_QOS}" >&2
  exit 2
fi

job_list="$(realpath -m "$1")"
if [[ ! -f "${job_list}" ]]; then
  echo "Job list does not exist: ${job_list}" >&2
  exit 2
fi

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
log_dir="${project_dir}/logs"
mkdir -p "${log_dir}"
submit_log="${SUBMIT_LOG:-${log_dir}/slurm_submit_$(date +%Y%m%d_%H%M%S).log}"
accepted_list="${ACCEPTED_LIST:-${job_list}.accepted.tsv}"
accepted_list="$(realpath -m "${accepted_list}")"
mkdir -p "$(dirname "${accepted_list}")"
touch "${accepted_list}"
cd "${project_dir}"

queue_count() {
  # Expand job arrays: the default compact display can represent several
  # pending array elements on one line, while every element occupies a
  # submitted-job slot in the selected QoS.
  squeue -r -u "${USER}" -h -t R,PD -o "%q" | \
    awk -v q="${TARGET_QOS}" '$1 == q {n++} END {print n+0}'
}

record() {
  printf '%s %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$*" | tee -a "${submit_log}"
}

was_accepted() {
  local candidate="$1"
  awk -F '\t' -v candidate="${candidate}" '$1 == candidate {found=1} END {exit !found}' \
    "${accepted_list}"
}

record "TARGET_QOS=${TARGET_QOS}; job_list=${job_list}; accepted_list=${accepted_list}"
while IFS= read -r job_path || [[ -n "${job_path}" ]]; do
  [[ -z "${job_path}" || "${job_path}" == \#* ]] && continue
  job_path="$(realpath -m "${job_path}")"
  if [[ ! -f "${job_path}" ]]; then
    record "Skipping missing job script: ${job_path}"
    continue
  fi
  if was_accepted "${job_path}"; then
    record "Already accepted; skipping script=${job_path}"
    continue
  fi

  while true; do
    current_rp="$(queue_count)"
    if (( current_rp < 16 )); then
      :
    else
      record "TARGET_QOS=${TARGET_QOS} has ${current_rp} RUNNING+PENDING jobs; waiting 300 seconds"
      sleep 300
      continue
    fi

  sleep 3
    set +e
    response="$(sbatch --qos="${TARGET_QOS}" "${job_path}" 2>&1)"
    submit_status=$?
    set -e
  sleep 3
    if (( submit_status == 0 )); then
      break
    fi
    if [[ "${response}" == *"QOSMaxSubmitJobPerUserLimit"* ]]; then
      record "sbatch raced with another submitter for TARGET_QOS=${TARGET_QOS}; waiting 300 seconds and retrying script=${job_path} response=${response}"
      sleep 300
      continue
    fi
    record "sbatch status=${submit_status} script=${job_path} response=${response}"
    exit "${submit_status}"
  done

  printf '%s\t%s\t%s\t%s\n' \
    "${job_path}" "${response}" "${TARGET_QOS}" "$(date '+%Y-%m-%dT%H:%M:%S%z')" \
    >> "${accepted_list}"
  record "sbatch status=${submit_status} script=${job_path} response=${response}"
done < "${job_list}"

record "Submission list complete"
