#!/usr/bin/env bash
# One user service owns the continuation; do not wrap this launcher again.
set -euo pipefail
: "${TARGET_QOS:?Use the approved TARGET_QOS=16gpus}"
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cost_stamp="$(date +%Y%m%d_%H%M%S)"
cost_unit="pecp-cost-extension-${cost_stamp}"
cost_log="${project_dir}/logs/cost_extension_${cost_stamp}.log"
cost_pid_file="${project_dir}/logs/cost_extension_${cost_stamp}.pid"
cost_command_file="${project_dir}/logs/cost_extension_${cost_stamp}.command.txt"
command=("${project_dir}/.conda/env/bin/python" -u "${project_dir}/scripts/run_cost_extension_sequence.py" "$@")
printf '%q ' "${command[@]}" > "${cost_command_file}"
printf '\n' >> "${cost_command_file}"
systemd-run --user --unit="${cost_unit}" --property="WorkingDirectory=${project_dir}" \
  --setenv="TARGET_QOS=${TARGET_QOS}" --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  /bin/bash "${project_dir}/scripts/run_completed_analysis_local.sh" "${cost_log}" "${command[@]}"
systemctl --user show "${cost_unit}" --property=MainPID --value > "${cost_pid_file}"
printf 'SERVICE=%s.service\nLOG=%s\nPID_FILE=%s\nCOMMAND_FILE=%s\n' "${cost_unit}" "${cost_log}" "${cost_pid_file}" "${cost_command_file}"
systemctl --user show "${cost_unit}" --property=ActiveState --property=MainPID
