#!/usr/bin/env bash
set -euo pipefail

# Launch 8 shard workers (1 shard per GPU) for Wan parquet pipeline.
# Usage:
#   bash launch_8gpu.sh
#   INPUT_ROOT=/path/to/train OUTPUT_ROOT=/path/to/outputs bash launch_8gpu.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_SCRIPT="${SCRIPT_DIR}/run_wan_parquet_pipeline.py"

INPUT_ROOT="${INPUT_ROOT:-/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/train}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/outputs}"
VAE_MODEL_PATH="${VAE_MODEL_PATH:-Wan-AI/Wan2.2-TI2V-5B-Diffusers}"
DECODE_DTYPE="${DECODE_DTYPE:-bfloat16}"
LATENT_TRANSFORM="${LATENT_TRANSFORM:-auto}"
TRACK_MODE="${TRACK_MODE:-offline}"
GRID_SIZE="${GRID_SIZE:-10}"
FLUSH_EVERY="${FLUSH_EVERY:-32}"
QUALITY_PROFILE="${QUALITY_PROFILE:-default}"
VIDEO_CODEC="${VIDEO_CODEC:-}"
VIDEO_CRF="${VIDEO_CRF:-}"
VIDEO_PIX_FMT="${VIDEO_PIX_FMT:-}"
VIDEO_PRESET="${VIDEO_PRESET:-}"
NUM_SHARDS=8
RETRY_FAILED="${RETRY_FAILED:-0}"
FORCE="${FORCE:-0}"
NO_RESUME="${NO_RESUME:-0}"

LOG_DIR="${OUTPUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "[launch] input_root=${INPUT_ROOT}"
echo "[launch] output_root=${OUTPUT_ROOT}"
echo "[launch] log_dir=${LOG_DIR}"
echo "[launch] quality_profile=${QUALITY_PROFILE} latent_transform=${LATENT_TRANSFORM}"

pids=()
monitor_pid=""
printed_first_decode_path=0
printed_first_track_path=0
printed_first_vis_path=0

cleanup() {
  echo "[signal] terminating all shard workers..."
  for pid in "${pids[@]:-}"; do
    kill "${pid}" >/dev/null 2>&1 || true
  done
}

trap cleanup INT TERM

TOTAL_ROWS="$(INPUT_ROOT="${INPUT_ROOT}" python - <<'PY'
from pathlib import Path
import pyarrow.parquet as pq
import os

root = Path(os.environ["INPUT_ROOT"])
total = 0
for p in root.rglob("latents_chunk_*.parquet"):
    try:
        total += pq.ParquetFile(p).metadata.num_rows
    except Exception:
        pass
print(total)
PY
)"

if [[ "${FORCE}" == "1" && "${NO_RESUME}" == "1" ]]; then
  echo "[launch] FORCE=1 and NO_RESUME=1 -> cleaning previous logs/manifests"
  rm -f "${LOG_DIR}"/pipeline_shard_*.log || true
  rm -f "${OUTPUT_ROOT}/manifests/decode_manifest_parts/"*.parquet || true
  rm -f "${OUTPUT_ROOT}/manifests/tracks_manifest_parts/"*.parquet || true
fi

get_progress_counts() {
  OUTPUT_ROOT="${OUTPUT_ROOT}" python - <<'PY'
from pathlib import Path
import os
import pyarrow.parquet as pq

output_root = Path(os.environ["OUTPUT_ROOT"])

def count_status(parts_dir: Path):
    status_by_sample = {}
    if not parts_dir.exists():
        return 0, 0
    for f in parts_dir.glob("*.parquet"):
        try:
            t = pq.read_table(f, columns=["sample_id", "status"])
        except Exception:
            continue
        sample_ids = t.column("sample_id").to_pylist()
        statuses = t.column("status").to_pylist()
        for sample_id, status in zip(sample_ids, statuses, strict=True):
            key = str(sample_id)
            prev = status_by_sample.get(key)
            # done has higher priority than failed
            if prev == "done":
                continue
            if status == "done":
                status_by_sample[key] = "done"
            elif prev is None:
                status_by_sample[key] = str(status)
    done = sum(1 for s in status_by_sample.values() if s == "done")
    failed = sum(1 for s in status_by_sample.values() if s == "failed")
    return done, failed

decode_done, decode_failed = count_status(output_root / "manifests" / "decode_manifest_parts")
track_done, track_failed = count_status(output_root / "manifests" / "tracks_manifest_parts")
print(f"{decode_done} {decode_failed} {track_done} {track_failed}")
PY
}

format_duration() {
  local sec="$1"
  if [[ "${sec}" -lt 0 ]]; then
    echo "unknown"
    return
  fi
  local h=$((sec / 3600))
  local m=$(((sec % 3600) / 60))
  local s=$((sec % 60))
  printf "%02d:%02d:%02d" "${h}" "${m}" "${s}"
}

print_progress() {
  local now_ts elapsed eta_sec decode_pct track_pct
  local counts decode_done decode_failed track_done track_failed
  counts="$(get_progress_counts)"
  read -r decode_done decode_failed track_done track_failed <<< "${counts}"

  if [[ "${decode_done}" -gt "${TOTAL_ROWS}" ]]; then
    decode_done="${TOTAL_ROWS}"
  fi
  if [[ "${track_done}" -gt "${TOTAL_ROWS}" ]]; then
    track_done="${TOTAL_ROWS}"
  fi

  decode_pct="$(python - <<PY
total=${TOTAL_ROWS}
done=${decode_done}
print(f"{(100.0*done/total):.2f}" if total > 0 else "0.00")
PY
)"
  track_pct="$(python - <<PY
total=${TOTAL_ROWS}
done=${track_done}
print(f"{(100.0*done/total):.2f}" if total > 0 else "0.00")
PY
)"

  now_ts="$(date +%s)"
  elapsed=$((now_ts - START_TS))
  eta_sec=-1
  if [[ "${track_done}" -gt 0 && "${track_done}" -lt "${TOTAL_ROWS}" && "${elapsed}" -gt 0 ]]; then
    eta_sec=$(( (TOTAL_ROWS - track_done) * elapsed / track_done ))
  elif [[ "${track_done}" -ge "${TOTAL_ROWS}" ]]; then
    eta_sec=0
  fi

  echo "[progress] decode=${decode_done}/${TOTAL_ROWS} (${decode_pct}%) failed=${decode_failed} | track=${track_done}/${TOTAL_ROWS} (${track_pct}%) failed=${track_failed} | elapsed=$(format_duration "${elapsed}") eta=$(format_duration "${eta_sec}")"
}

print_first_outputs_once() {
  if [[ "${printed_first_decode_path}" -eq 0 ]]; then
    decode_path="$(OUTPUT_ROOT="${OUTPUT_ROOT}" python - <<'PY'
from pathlib import Path
import pyarrow.parquet as pq
import os

parts = sorted((Path(os.environ["OUTPUT_ROOT"]) / "manifests" / "decode_manifest_parts").glob("*.parquet"))
for part in parts:
    try:
        t = pq.read_table(part, columns=["status", "video_path"])
    except Exception:
        continue
    statuses = t.column("status").to_pylist()
    paths = t.column("video_path").to_pylist()
    for st, p in zip(statuses, paths, strict=True):
        if st == "done" and p:
            print(p)
            raise SystemExit(0)
print("")
PY
)"
    if [[ -n "${decode_path}" ]]; then
      echo "[first-output] decoded video: ${decode_path}"
      printed_first_decode_path=1
    fi
  fi

  if [[ "${printed_first_track_path}" -eq 0 ]]; then
    track_path="$(OUTPUT_ROOT="${OUTPUT_ROOT}" python - <<'PY'
from pathlib import Path
import pyarrow.parquet as pq
import os

parts = sorted((Path(os.environ["OUTPUT_ROOT"]) / "manifests" / "tracks_manifest_parts").glob("*.parquet"))
for part in parts:
    try:
        t = pq.read_table(part, columns=["status", "track_path"])
    except Exception:
        continue
    statuses = t.column("status").to_pylist()
    paths = t.column("track_path").to_pylist()
    for st, p in zip(statuses, paths, strict=True):
        if st == "done" and p:
            print(p)
            raise SystemExit(0)
print("")
PY
)"
    if [[ -n "${track_path}" ]]; then
      echo "[first-output] track npz: ${track_path}"
      printed_first_track_path=1
    fi
  fi

  if [[ "${printed_first_vis_path}" -eq 0 ]]; then
    vis_path="$(OUTPUT_ROOT="${OUTPUT_ROOT}" python - <<'PY'
from pathlib import Path
import os
vis_files = sorted((Path(os.environ["OUTPUT_ROOT"]) / "vis").glob("*.mp4"))
print(str(vis_files[0]) if vis_files else "")
PY
)"
    if [[ -n "${vis_path}" ]]; then
      echo "[first-output] visualization mp4: ${vis_path}"
      printed_first_vis_path=1
    fi
  fi
}

for shard_id in $(seq 0 $((NUM_SHARDS - 1))); do
  log_file="${LOG_DIR}/pipeline_shard_${shard_id}.log"
  echo "[launch] shard ${shard_id} -> ${log_file}"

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
  if [[ -n "${VIDEO_CODEC}" ]]; then
    extra_args+=(--video_codec "${VIDEO_CODEC}")
  fi
  if [[ -n "${VIDEO_CRF}" ]]; then
    extra_args+=(--video_crf "${VIDEO_CRF}")
  fi
  if [[ -n "${VIDEO_PIX_FMT}" ]]; then
    extra_args+=(--video_pix_fmt "${VIDEO_PIX_FMT}")
  fi
  if [[ -n "${VIDEO_PRESET}" ]]; then
    extra_args+=(--video_preset "${VIDEO_PRESET}")
  fi

  CUDA_VISIBLE_DEVICES="${shard_id}" PYTHONUNBUFFERED=1 \
    python -u "${PIPELINE_SCRIPT}" \
      --input_root "${INPUT_ROOT}" \
      --output_root "${OUTPUT_ROOT}" \
      --vae_model_path "${VAE_MODEL_PATH}" \
      --decode_dtype "${DECODE_DTYPE}" \
      --latent_transform "${LATENT_TRANSFORM}" \
      --quality_profile "${QUALITY_PROFILE}" \
      --track_mode "${TRACK_MODE}" \
      --grid_size "${GRID_SIZE}" \
      --flush_every "${FLUSH_EVERY}" \
      --num_shards "${NUM_SHARDS}" \
      --shard_id "${shard_id}" \
      "${extra_args[@]}" \
      >"${log_file}" 2>&1 &

  pids+=("$!")
done

monitor_loop() {
  while true; do
    alive=0
    for pid in "${pids[@]}"; do
      if kill -0 "${pid}" >/dev/null 2>&1; then
        alive=1
        break
      fi
    done
    if [[ "${alive}" -eq 0 ]]; then
      break
    fi
    print_progress
    print_first_outputs_once
    sleep 30
  done
}

echo "[launch] total input rows=${TOTAL_ROWS}"
START_TS="$(date +%s)"
monitor_loop &
monitor_pid=$!

exit_code=0
for i in "${!pids[@]}"; do
  pid="${pids[$i]}"
  shard_id="${i}"
  if wait "${pid}"; then
    echo "[done] shard ${shard_id} finished (pid=${pid})"
  else
    echo "[fail] shard ${shard_id} failed (pid=${pid})"
    exit_code=1
  fi
done

if [[ -n "${monitor_pid}" ]]; then
  wait "${monitor_pid}" || true
fi

print_progress
print_first_outputs_once

if [[ "${exit_code}" -eq 0 ]]; then
  echo "[success] all shards completed."
else
  echo "[error] one or more shards failed. check logs in ${LOG_DIR}"
fi

exit "${exit_code}"
