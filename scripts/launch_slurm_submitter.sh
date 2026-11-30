#!/usr/bin/env bash
# Launch the project submitter once and let nohup keep that single process alive.

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: TARGET_QOS={8gpus|16gpus} $0 JOB_LIST" >&2
  exit 2
fi

: "${TARGET_QOS:?Set TARGET_QOS to the user-confirmed 8gpus or 16gpus QoS.}"
if [[ "${TARGET_QOS}" != "8gpus" && "${TARGET_QOS}" != "16gpus" ]]; then
  echo "TARGET_QOS must be 8gpus or 16gpus; received ${TARGET_QOS}" >&2
  exit 2
fi

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
submitter="${project_dir}/scripts/submit_slurms_limited.sh"
job_list="$(realpath -m "$1")"
if [[ ! -f "${job_list}" ]]; then
  echo "Job list does not exist: ${job_list}" >&2
  exit 2
fi

cd "${project_dir}"
mkdir -p logs
submit_stamp="$(date +%Y%m%d_%H%M%S)"
submit_log="${project_dir}/logs/submit_${submit_stamp}.log"
nohup_log="${project_dir}/logs/submit_${submit_stamp}.nohup.log"
pid_file="${project_dir}/logs/submit_${submit_stamp}.pid"
accepted_list="${ACCEPTED_LIST:-${job_list}.accepted.tsv}"

TARGET_QOS="${TARGET_QOS}" \
SUBMIT_LOG="${submit_log}" \
ACCEPTED_LIST="${accepted_list}" \
nohup bash "${submitter}" "${job_list}" \
  >"${nohup_log}" 2>&1 < /dev/null &

submit_pid=$!
printf '%s\n' "${submit_pid}" > "${pid_file}"

printf 'TARGET_QOS=%s\n' "${TARGET_QOS}"
printf 'PID=%s\n' "${submit_pid}"
printf 'PID_FILE=%s\n' "${pid_file}"
printf 'SUBMIT_LOG=%s\n' "${submit_log}"
printf 'NOHUP_LOG=%s\n' "${nohup_log}"
printf 'ACCEPTED_LIST=%s\n' "${accepted_list}"
printf 'JOB_LIST=%s\n' "${job_list}"

