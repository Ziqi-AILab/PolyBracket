#!/usr/bin/env bash
# Foreground worker owned by the local user service, not another supervisor.
set -euo pipefail
analysis_log="$1"
shift
exec /usr/bin/nice -n 10 "$@" >>"${analysis_log}" 2>&1 </dev/null
