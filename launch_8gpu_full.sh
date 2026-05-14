#!/usr/bin/env bash
set -euo pipefail

# Launch full decoded-mp4 preprocessing with 8 GPUs.
# Runs until dataset exhaustion (no max sample cap).
#
# Usage:
#   bash launch_8gpu_full.sh
#   PROCS_PER_GPU=4 WAN_MOVE_SIZE=480*832 bash launch_8gpu_full.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_LAUNCH_SCRIPT="${SCRIPT_DIR}/launch_8gpu_2proc.sh"

if [[ ! -f "${BASE_LAUNCH_SCRIPT}" ]]; then
  echo "[error] base launch script not found: ${BASE_LAUNCH_SCRIPT}"
  exit 1
fi

# Full-run defaults (explicit to avoid accidental caps).
export MAX_SAMPLES="-1"
export MAX_SAMPLES_TOTAL="-1"

echo "[full-run] forcing MAX_SAMPLES=${MAX_SAMPLES} MAX_SAMPLES_TOTAL=${MAX_SAMPLES_TOTAL}"

bash "${BASE_LAUNCH_SCRIPT}"
