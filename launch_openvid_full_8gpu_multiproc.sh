#!/usr/bin/env bash
set -euo pipefail

# OpenVid-1M full preprocess launcher:
# - Stage1 canonical + CoTracker
# - Stage2 16fps/81f + VAE encode/decode + transformed tracks
# - 8 GPUs with multiple processes per GPU
#
# Example:
#   bash launch_openvid_full_8gpu_multiproc.sh
#   PROCS_PER_GPU=4 bash launch_openvid_full_8gpu_multiproc.sh
#   GPU_IDS_CSV=0,1,2,3,4,5,6,7 PROCS_PER_GPU=3 bash launch_openvid_full_8gpu_multiproc.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_SCRIPT="${PIPELINE_SCRIPT:-${SCRIPT_DIR}/run_openvid_subset_stage1_stage2_debug.py}"

OPENVID_CSV="${OPENVID_CSV:-/data/shared-vilab/datasets/OpenVid-1M/data/train/OpenVid-1M.csv}"
OPENVID_VIDEO_DIR="${OPENVID_VIDEO_DIR:-/data/shared-vilab/datasets/OpenVid-1M/video}"
VIDEOX_FUN_ROOT="${VIDEOX_FUN_ROOT:-/data/project-vilab/jaeseok/VideoX-Fun}"
VAE_PTH="${VAE_PTH:-/data/project-vilab/jaeseok/VideoX-Fun/models/Diffusion_Transformer/Wan2.1-Fun-V1.1-1.3B-InP/Wan2.1_VAE.pth}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${OUT_ROOT:-/data/shared-vilab/datasets/OpenVid-1M/out_preprocess_openvid_cotracker_full_${RUN_TAG}}"

GPU_IDS_CSV="${GPU_IDS_CSV:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a GPU_IDS <<< "${GPU_IDS_CSV}"
NUM_GPUS="${#GPU_IDS[@]}"
if [[ "${NUM_GPUS}" -lt 1 ]]; then
  echo "[error] GPU_IDS_CSV must contain at least 1 ID. got: ${GPU_IDS_CSV}"
  exit 1
fi

PROCS_PER_GPU="${PROCS_PER_GPU:-2}"
if [[ "${PROCS_PER_GPU}" -lt 1 ]]; then
  echo "[error] PROCS_PER_GPU must be >= 1"
  exit 1
fi

NUM_SHARDS=$((NUM_GPUS * PROCS_PER_GPU))
VAE_DTYPE="${VAE_DTYPE:-bfloat16}"
GRID_SIZE="${GRID_SIZE:-50}"
CANONICAL_NUM_FRAMES="${CANONICAL_NUM_FRAMES:-121}"
NUM_SAMPLES="${NUM_SAMPLES:--1}"
FORCE="${FORCE:-0}"
COTRACKER_VIS="${COTRACKER_VIS:-0}"
SAVE_MP4_ARTIFACTS="${SAVE_MP4_ARTIFACTS:-0}"
SAVE_OVERLAY_VIS="${SAVE_OVERLAY_VIS:-0}"
KEEP_CANONICAL_VIDEO="${KEEP_CANONICAL_VIDEO:-0}"
SAVE_TEXT_FEATURES="${SAVE_TEXT_FEATURES:-1}"
WAN_CONFIG_PATH="${WAN_CONFIG_PATH:-/data/project-vilab/jaeseok/VideoX-Fun/config/wan2.1/wan_civitai.yaml}"
MIN_DURATION_SEC="${MIN_DURATION_SEC:-3.5}"
SHARD_RANGE="${SHARD_RANGE:-}"
PRE_SHARDED_DIR="${PRE_SHARDED_DIR:-}"
GLOBAL_NUM_SHARDS="${GLOBAL_NUM_SHARDS:-64}"

LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "[launch] pipeline_script=${PIPELINE_SCRIPT}"
echo "[launch] out_root=${OUT_ROOT}"
echo "[launch] openvid_csv=${OPENVID_CSV}"
echo "[launch] openvid_video_dir=${OPENVID_VIDEO_DIR}"
echo "[launch] videox_fun_root=${VIDEOX_FUN_ROOT}"
echo "[launch] vae_pth=${VAE_PTH}"
echo "[launch] gpu_ids=${GPU_IDS_CSV}"
echo "[launch] procs_per_gpu=${PROCS_PER_GPU} num_shards=${NUM_SHARDS}"
echo "[launch] min_duration_sec=${MIN_DURATION_SEC}"
if [[ -n "${PRE_SHARDED_DIR}" ]]; then
  echo "[launch] pre_sharded_dir=${PRE_SHARDED_DIR} global_num_shards=${GLOBAL_NUM_SHARDS}"
fi
if [[ -n "${SHARD_RANGE}" ]]; then
  echo "[launch] shard_range=${SHARD_RANGE}"
fi

pids=()

cleanup() {
  echo "[signal] terminating all shard workers..."
  for pid in "${pids[@]:-}"; do
    kill "${pid}" >/dev/null 2>&1 || true
  done
}
trap cleanup INT TERM

if [[ -n "${SHARD_RANGE}" ]]; then
  if [[ ! "${SHARD_RANGE}" =~ ^[0-9]+-[0-9]+$ ]]; then
    echo "[error] SHARD_RANGE must be in START-END format. got: ${SHARD_RANGE}"
    exit 1
  fi
  SHARD_START="${SHARD_RANGE%-*}"
  SHARD_END="${SHARD_RANGE#*-}"
  if [[ "${SHARD_START}" -lt 0 || "${SHARD_END}" -lt "${SHARD_START}" ]]; then
    echo "[error] invalid SHARD_RANGE=${SHARD_RANGE}"
    exit 1
  fi
else
  SHARD_START=0
fi

if [[ -n "${PRE_SHARDED_DIR}" ]]; then
  if [[ "${GLOBAL_NUM_SHARDS}" -lt 1 ]]; then
    echo "[error] GLOBAL_NUM_SHARDS must be >= 1. got: ${GLOBAL_NUM_SHARDS}"
    exit 1
  fi
  if [[ -z "${SHARD_RANGE}" ]]; then
    SHARD_END=$((GLOBAL_NUM_SHARDS - 1))
  fi
  if [[ "${SHARD_END}" -ge "${GLOBAL_NUM_SHARDS}" ]]; then
    echo "[error] SHARD_RANGE end (${SHARD_END}) must be < GLOBAL_NUM_SHARDS (${GLOBAL_NUM_SHARDS})"
    exit 1
  fi
else
  if [[ -z "${SHARD_RANGE}" ]]; then
    SHARD_END=$((NUM_SHARDS - 1))
  fi
  if [[ "${SHARD_END}" -ge "${NUM_SHARDS}" ]]; then
    echo "[error] SHARD_RANGE end (${SHARD_END}) must be < num_shards (${NUM_SHARDS})"
    exit 1
  fi
fi

for shard_id in $(seq "${SHARD_START}" "${SHARD_END}"); do
  gpu_slot=$((shard_id % NUM_GPUS))
  gpu_id="${GPU_IDS[${gpu_slot}]}"
  log_file="${LOG_DIR}/openvid_full_shard_${shard_id}.log"
  err_log="${LOG_DIR}/errors_shard_$(printf '%04d' "${shard_id}").jsonl"
  worker_openvid_csv="${OPENVID_CSV}"
  worker_num_shards="${NUM_SHARDS}"
  worker_shard_id="${shard_id}"

  if [[ -n "${PRE_SHARDED_DIR}" ]]; then
    worker_openvid_csv="${PRE_SHARDED_DIR}/openvid_shard_$(printf '%04d' "${shard_id}")_of_$(printf '%04d' "${GLOBAL_NUM_SHARDS}").csv"
    if [[ ! -f "${worker_openvid_csv}" ]]; then
      echo "[error] pre-sharded csv not found: ${worker_openvid_csv}"
      exit 1
    fi
    # CSV already sharded; disable runtime hash sharding inside the pipeline.
    worker_num_shards=1
    worker_shard_id=0
  fi

  extra_args=()
  if [[ "${FORCE}" == "1" ]]; then
    extra_args+=(--force)
  fi
  if [[ "${COTRACKER_VIS}" == "1" && "${shard_id}" -eq 0 ]]; then
    extra_args+=(--cotracker_vis)
  fi
  if [[ "${SAVE_MP4_ARTIFACTS}" == "1" ]]; then
    extra_args+=(--save_mp4_artifacts)
  fi
  if [[ "${SAVE_OVERLAY_VIS}" == "1" ]]; then
    extra_args+=(--save_overlay_vis)
  fi
  if [[ "${KEEP_CANONICAL_VIDEO}" == "1" ]]; then
    extra_args+=(--keep_canonical_video)
  fi
  if [[ "${NUM_SAMPLES}" != "-1" ]]; then
    extra_args+=(--num_samples "${NUM_SAMPLES}")
  fi
  if [[ "${SAVE_TEXT_FEATURES}" == "1" ]]; then
    extra_args+=(--save_text_features)
  fi

  echo "[launch] shard=${shard_id} gpu=${gpu_id} csv=${worker_openvid_csv} log=${log_file}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" PYTHONUNBUFFERED=1 \
    python -u "${PIPELINE_SCRIPT}" \
      --openvid_csv "${worker_openvid_csv}" \
      --openvid_video_dir "${OPENVID_VIDEO_DIR}" \
      --out_root "${OUT_ROOT}" \
      --videox_fun_root "${VIDEOX_FUN_ROOT}" \
      --vae_pth "${VAE_PTH}" \
      --wan_config_path "${WAN_CONFIG_PATH}" \
      --vae_dtype "${VAE_DTYPE}" \
      --grid_size "${GRID_SIZE}" \
      --canonical_num_frames "${CANONICAL_NUM_FRAMES}" \
      --min_duration_sec "${MIN_DURATION_SEC}" \
      --num_shards "${worker_num_shards}" \
      --shard_id "${worker_shard_id}" \
      --error_log_path "${err_log}" \
      "${extra_args[@]}" \
      > "${log_file}" 2>&1 &

  pids+=("$!")
done

exit_code=0
for i in "${!pids[@]}"; do
  pid="${pids[$i]}"
  if wait "${pid}"; then
    echo "[done] shard index ${i} finished (pid=${pid})"
  else
    echo "[fail] shard index ${i} failed (pid=${pid})"
    exit_code=1
  fi
done

if [[ "${exit_code}" -eq 0 ]]; then
  echo "[success] all shards completed."
else
  echo "[error] one or more shards failed. check ${LOG_DIR}"
fi
exit "${exit_code}"

