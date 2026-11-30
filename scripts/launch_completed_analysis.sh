#!/usr/bin/env bash
# A user-level local service keeps CPU analysis alive across terminal disconnects.
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
analysis_stamp="$(date +%Y%m%d_%H%M%S)"
analysis_unit="pecp-cpu-analysis-${analysis_stamp}"
analysis_log="${project_dir}/logs/analysis_${analysis_stamp}.log"
analysis_pid_file="${project_dir}/logs/analysis_${analysis_stamp}.pid"
analysis_record="${project_dir}/logs/analysis_${analysis_stamp}.command.txt"
mkdir -p "${project_dir}/logs"

command=("${project_dir}/.conda/env/bin/python" -u
  "${project_dir}/scripts/analyze_completed_experiments.py"
  --project-root "${project_dir}" --workers 2 --bootstrap-resamples 10000 "$@")
printf '%q ' "${command[@]}" > "${analysis_record}"
printf '\n' >> "${analysis_record}"
systemd-run --user --unit="${analysis_unit}" \
  --property="WorkingDirectory=${project_dir}" \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 \
  /bin/bash "${project_dir}/scripts/run_completed_analysis_local.sh" \
  "${analysis_log}" "${command[@]}"
systemctl --user show "${analysis_unit}" --property=MainPID --value > "${analysis_pid_file}"
printf 'SERVICE=%s.service\nLOG=%s\nPID_FILE=%s\nCOMMAND_FILE=%s\n' \
  "${analysis_unit}" "${analysis_log}" "${analysis_pid_file}" "${analysis_record}"
systemctl --user show "${analysis_unit}" --property=ActiveState --property=MainPID
