#!/usr/bin/env bash
set -euo pipefail

# Launch decoded-mp4 preprocessing with 8 GPUs and 2 workers per GPU.
# Total shards/workers = 16.
#
# Usage:
#   bash launch_8gpu_2proc.sh
#   SOURCE_OUTPUT_ROOT=/path/to/outputs WAN_MOVE_SIZE=480*832 bash launch_8gpu_2proc.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_SCRIPT="${PIPELINE_SCRIPT:-${SCRIPT_DIR}/run_decoded_mp4_pipeline.py}"

SOURCE_OUTPUT_ROOT="${SOURCE_OUTPUT_ROOT:-/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/outputs}"
RUN_TAG="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/outputs_wan21_16fps_reruntrack_8gpu2p_${RUN_TAG}}"
WANMOVE_CKPT_DIR="${WANMOVE_CKPT_DIR:-/data/shared-vilab/pretrained_models/Wan-Move-14B-480P}"
ENCODE_DTYPE="${ENCODE_DTYPE:-bfloat16}"
TARGET_FPS="${TARGET_FPS:-16}"
TARGET_NUM_FRAMES="${TARGET_NUM_FRAMES:--1}"
WAN_MOVE_SIZE="${WAN_MOVE_SIZE:-480*832}"
TRACK_MODE="${TRACK_MODE:-offline}"
GRID_SIZE="${GRID_SIZE:-32}"
FLUSH_EVERY="${FLUSH_EVERY:-32}"
MAX_SAMPLES="${MAX_SAMPLES:--1}"
MAX_SAMPLES_TOTAL="${MAX_SAMPLES_TOTAL:--1}"
RETRY_FAILED="${RETRY_FAILED:-0}"
FORCE="${FORCE:-0}"
NO_RESUME="${NO_RESUME:-0}"

GPU_IDS_CSV="${GPU_IDS_CSV:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a GPU_IDS <<< "${GPU_IDS_CSV}"
NUM_GPUS="${#GPU_IDS[@]}"
if [[ "${NUM_GPUS}" -ne 8 ]]; then
  echo "[error] GPU_IDS_CSV must contain exactly 8 IDs. got: ${GPU_IDS_CSV}"
  exit 1
fi

PROCS_PER_GPU="${PROCS_PER_GPU:-2}"
if [[ "${PROCS_PER_GPU}" -lt 1 ]]; then
  echo "[error] PROCS_PER_GPU must be >= 1"
  exit 1
fi
NUM_SHARDS=$((NUM_GPUS * PROCS_PER_GPU))

LOG_DIR="${OUTPUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "[launch] pipeline_script=${PIPELINE_SCRIPT}"
echo "[launch] source_output_root=${SOURCE_OUTPUT_ROOT}"
echo "[launch] output_root=${OUTPUT_ROOT}"
echo "[launch] wanmove_ckpt_dir=${WANMOVE_CKPT_DIR}"
echo "[launch] gpu_ids=${GPU_IDS_CSV}"
echo "[launch] procs_per_gpu=${PROCS_PER_GPU}"
echo "[launch] num_shards=${NUM_SHARDS}"
echo "[launch] target_fps=${TARGET_FPS} target_num_frames=${TARGET_NUM_FRAMES}"
echo "[launch] wan_move_size=${WAN_MOVE_SIZE}"
echo "[launch] max_samples=${MAX_SAMPLES} max_samples_total=${MAX_SAMPLES_TOTAL}"

pids=()

cleanup() {
  echo "[signal] terminating all shard workers..."
  for pid in "${pids[@]:-}"; do
    kill "${pid}" >/dev/null 2>&1 || true
  done
}
trap cleanup INT TERM

for shard_id in $(seq 0 $((NUM_SHARDS - 1))); do
  gpu_slot=$((shard_id % NUM_GPUS))
  gpu_id="${GPU_IDS[${gpu_slot}]}"
  log_file="${LOG_DIR}/pipeline_8gpu2p_shard_${shard_id}.log"
  echo "[launch] shard ${shard_id} on gpu ${gpu_id} -> ${log_file}"

  extra_args=()
  if [[ "${shard_id}" -eq 0 ]]; then
    extra_args+=(--visualize_first)
  fi
  if [[ "${RETRY_FAILED}" == "1" ]]; then
    extra_args+=(--retry_failed)
  fi
  if [[ "${FORCE}" == "1" ]]; then
    extra_args+=(--force)
  fi
  if [[ "${NO_RESUME}" == "1" ]]; then
    extra_args+=(--no_resume)
  fi
  if [[ "${MAX_SAMPLES}" != "-1" ]]; then
    extra_args+=(--max_samples "${MAX_SAMPLES}")
  fi
  if [[ "${MAX_SAMPLES_TOTAL}" != "-1" ]]; then
    extra_args+=(--max_samples_total "${MAX_SAMPLES_TOTAL}")
  fi

  CUDA_VISIBLE_DEVICES="${gpu_id}" PYTHONUNBUFFERED=1 \
    python -u "${PIPELINE_SCRIPT}" \
      --source_output_root "${SOURCE_OUTPUT_ROOT}" \
      --output_root "${OUTPUT_ROOT}" \
      --wanmove_ckpt_dir "${WANMOVE_CKPT_DIR}" \
      --encode_dtype "${ENCODE_DTYPE}" \
      --target_fps "${TARGET_FPS}" \
      --target_num_frames "${TARGET_NUM_FRAMES}" \
      --wan_move_size "${WAN_MOVE_SIZE}" \
      --track_mode "${TRACK_MODE}" \
      --grid_size "${GRID_SIZE}" \
      --flush_every "${FLUSH_EVERY}" \
      --num_shards "${NUM_SHARDS}" \
      --shard_id "${shard_id}" \
      "${extra_args[@]}" \
      > "${log_file}" 2>&1 &

  pids+=("$!")
done

exit_code=0
for i in "${!pids[@]}"; do
  pid="${pids[$i]}"
  if wait "${pid}"; then
    echo "[done] shard ${i} finished (pid=${pid})"
  else
    echo "[fail] shard ${i} failed (pid=${pid})"
    exit_code=1
  fi
done

if [[ "${exit_code}" -eq 0 ]]; then
  echo "[success] all shards completed."
else
  echo "[error] one or more shards failed. check logs in ${LOG_DIR}"
fi
exit "${exit_code}"
