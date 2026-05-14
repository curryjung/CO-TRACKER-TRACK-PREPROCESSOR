#!/usr/bin/env bash
set -euo pipefail

# WISA-80K full preprocess launcher:
# - Builds an OpenVid-compatible CSV from WISA JSON metadata.
# - Reuses run_openvid_subset_stage1_stage2_debug.py:
#   Stage1 canonical + CoTracker
#   Stage2 16fps/81f + VAE encode/decode + transformed tracks
# - 8 GPUs with multiple processes per GPU.
#
# Examples:
#   bash launch_wisa_full_8gpu_multiproc.sh
#   PROCS_PER_GPU=4 bash launch_wisa_full_8gpu_multiproc.sh
#   GPU_IDS_CSV=0,1,2,3,4,5,6,7 MIN_DURATION_SEC=4 bash launch_wisa_full_8gpu_multiproc.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_SCRIPT="${PIPELINE_SCRIPT:-${SCRIPT_DIR}/run_openvid_subset_stage1_stage2_debug.py}"
CSV_BUILDER_SCRIPT="${CSV_BUILDER_SCRIPT:-${SCRIPT_DIR}/build_wisa_openvid_csv.py}"

WISA_JSON="${WISA_JSON:-/data/project-vilab/jaeseok/WISA/wisa-80k.json}"
WISA_VIDEO_DIR="${WISA_VIDEO_DIR:-/data/shared-vilab/qihoo360/WISA-80K/data/videos}"
MIN_DURATION_SEC="${MIN_DURATION_SEC:-4.0}"
WISA_CSV="${WISA_CSV:-${SCRIPT_DIR}/wisa-80k_openvid_${MIN_DURATION_SEC}s.csv}"
REBUILD_WISA_CSV="${REBUILD_WISA_CSV:-0}"
WISA_MISSING_POLICY="${WISA_MISSING_POLICY:-skip}"

VIDEOX_FUN_ROOT="${VIDEOX_FUN_ROOT:-/data/project-vilab/jaeseok/VideoX-Fun}"
VAE_PTH="${VAE_PTH:-/data/project-vilab/jaeseok/VideoX-Fun/models/Diffusion_Transformer/Wan2.1-Fun-V1.1-1.3B-InP/Wan2.1_VAE.pth}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${OUT_ROOT:-/data/shared-vilab/qihoo360/WISA-80K/out_preprocess_wisa_cotracker_full_${RUN_TAG}}"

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
SHARD_RANGE="${SHARD_RANGE:-}"

if [[ ! -f "${PIPELINE_SCRIPT}" ]]; then
  echo "[error] pipeline script not found: ${PIPELINE_SCRIPT}"
  exit 1
fi
if [[ ! -f "${CSV_BUILDER_SCRIPT}" ]]; then
  echo "[error] CSV builder script not found: ${CSV_BUILDER_SCRIPT}"
  exit 1
fi
if [[ ! -f "${WISA_JSON}" ]]; then
  echo "[error] WISA_JSON not found: ${WISA_JSON}"
  exit 1
fi
if [[ ! -d "${WISA_VIDEO_DIR}" ]]; then
  echo "[error] WISA_VIDEO_DIR not found: ${WISA_VIDEO_DIR}"
  exit 1
fi

if [[ "${REBUILD_WISA_CSV}" == "1" || ! -f "${WISA_CSV}" ]]; then
  echo "[launch] building WISA CSV: ${WISA_CSV}"
  python "${CSV_BUILDER_SCRIPT}" \
    --wisa_json "${WISA_JSON}" \
    --video_dir "${WISA_VIDEO_DIR}" \
    --out_csv "${WISA_CSV}" \
    --missing_policy "${WISA_MISSING_POLICY}"
else
  echo "[launch] using existing WISA CSV: ${WISA_CSV}"
fi

LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "[launch] pipeline_script=${PIPELINE_SCRIPT}"
echo "[launch] out_root=${OUT_ROOT}"
echo "[launch] wisa_json=${WISA_JSON}"
echo "[launch] wisa_video_dir=${WISA_VIDEO_DIR}"
echo "[launch] wisa_csv=${WISA_CSV}"
echo "[launch] videox_fun_root=${VIDEOX_FUN_ROOT}"
echo "[launch] vae_pth=${VAE_PTH}"
echo "[launch] gpu_ids=${GPU_IDS_CSV}"
echo "[launch] procs_per_gpu=${PROCS_PER_GPU} num_shards=${NUM_SHARDS}"
echo "[launch] min_duration_sec=${MIN_DURATION_SEC}"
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
  SHARD_END=$((NUM_SHARDS - 1))
fi

if [[ "${SHARD_END}" -ge "${NUM_SHARDS}" ]]; then
  echo "[error] SHARD_RANGE end (${SHARD_END}) must be < num_shards (${NUM_SHARDS})"
  exit 1
fi

for shard_id in $(seq "${SHARD_START}" "${SHARD_END}"); do
  gpu_slot=$((shard_id % NUM_GPUS))
  gpu_id="${GPU_IDS[${gpu_slot}]}"
  log_file="${LOG_DIR}/wisa_full_shard_${shard_id}.log"
  err_log="${LOG_DIR}/errors_shard_$(printf '%04d' "${shard_id}").jsonl"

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

  echo "[launch] shard=${shard_id} gpu=${gpu_id} csv=${WISA_CSV} log=${log_file}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" PYTHONUNBUFFERED=1 \
    python -u "${PIPELINE_SCRIPT}" \
      --openvid_csv "${WISA_CSV}" \
      --openvid_video_dir "${WISA_VIDEO_DIR}" \
      --out_root "${OUT_ROOT}" \
      --videox_fun_root "${VIDEOX_FUN_ROOT}" \
      --vae_pth "${VAE_PTH}" \
      --wan_config_path "${WAN_CONFIG_PATH}" \
      --vae_dtype "${VAE_DTYPE}" \
      --grid_size "${GRID_SIZE}" \
      --canonical_num_frames "${CANONICAL_NUM_FRAMES}" \
      --min_duration_sec "${MIN_DURATION_SEC}" \
      --num_shards "${NUM_SHARDS}" \
      --shard_id "${shard_id}" \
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
