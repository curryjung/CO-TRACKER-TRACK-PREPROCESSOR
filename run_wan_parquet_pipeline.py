import argparse
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

import imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from default_inference import run_tracking


DEFAULT_INPUT_ROOT = "/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/train"
DEFAULT_OUTPUT_ROOT = "/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/outputs"
DEFAULT_VAE_MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode Wan parquet latents to videos, track with CoTracker, and save manifests."
    )
    parser.add_argument("--input_root", type=str, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--vae_model_path", type=str, default=DEFAULT_VAE_MODEL)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--decode_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument(
        "--latent_transform",
        type=str,
        default="auto",
        choices=["auto", "none", "mean_std", "scaling_shift"],
        help="Transform applied to stored latents before VAE decode.",
    )
    parser.add_argument("--decode_only", action="store_true")
    parser.add_argument("--track_only", action="store_true")
    parser.add_argument("--max_decode_samples", type=int, default=-1)
    parser.add_argument("--max_track_samples", type=int, default=-1)
    parser.add_argument("--track_mode", type=str, default="offline", choices=["offline", "online"])
    parser.add_argument("--grid_size", type=int, default=10)
    parser.add_argument("--grid_query_frame", type=int, default=0)
    parser.add_argument("--backward_tracking", action="store_true")
    parser.add_argument("--visualize_first", action="store_true")
    parser.add_argument("--vis_fps", type=int, default=24)
    parser.add_argument("--fps_fallback", type=float, default=24.0)
    parser.add_argument("--quality_profile", type=str, default="default", choices=["default", "high", "visually_lossless"])
    parser.add_argument("--video_codec", type=str, default=None)
    parser.add_argument("--video_crf", type=int, default=None)
    parser.add_argument("--video_pix_fmt", type=str, default=None)
    parser.add_argument("--video_preset", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--retry_failed", action="store_true")
    parser.add_argument("--flush_every", type=int, default=32)
    parser.add_argument("--num_shards", type=int, default=1, help="Total parallel shards.")
    parser.add_argument("--shard_id", type=int, default=0, help="Current shard index [0, num_shards).")
    return parser.parse_args()


def dtype_from_str(dtype_str: str) -> np.dtype:
    s = dtype_str.lower()
    if "float32" in s:
        return np.float32
    if "float16" in s:
        return np.float16
    if "uint8" in s:
        return np.uint8
    if "int64" in s:
        return np.int64
    raise ValueError(f"Unsupported dtype string in parquet row: {dtype_str}")


def torch_dtype_from_name(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def stable_sample_id(source_rel: str, row_idx: int, row_id: str) -> str:
    src = f"{source_rel}|{row_idx}|{row_id}"
    return hashlib.sha1(src.encode("utf-8")).hexdigest()[:16]


def in_my_shard(sample_id: str, num_shards: int, shard_id: int) -> bool:
    if num_shards <= 1:
        return True
    bucket = int(hashlib.sha1(sample_id.encode("utf-8")).hexdigest(), 16) % num_shards
    return bucket == shard_id


def ensure_dirs(output_root: Path) -> dict[str, Path]:
    paths = {
        "videos": output_root / "videos",
        "tracks": output_root / "tracks",
        "vis": output_root / "vis",
        "decode_manifest_parts": output_root / "manifests" / "decode_manifest_parts",
        "tracks_manifest_parts": output_root / "manifests" / "tracks_manifest_parts",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


class ManifestBuffer:
    def __init__(self, parts_dir: Path, prefix: str, flush_every: int) -> None:
        self.parts_dir = parts_dir
        self.prefix = prefix
        self.flush_every = max(1, flush_every)
        self.buffer: list[dict[str, Any]] = []

    def add(self, record: dict[str, Any]) -> None:
        self.buffer.append(record)
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        table = pa.Table.from_pylist(self.buffer)
        file_name = f"{self.prefix}-{uuid.uuid4().hex}.parquet"
        tmp = self.parts_dir / f"{file_name}.tmp"
        out = self.parts_dir / file_name
        pq.write_table(table, tmp)
        os.replace(tmp, out)
        self.buffer.clear()


def load_manifest_status(parts_dir: Path, retry_failed: bool) -> set[str]:
    if not parts_dir.exists():
        return set()
    done_ids: set[str] = set()
    for part in sorted(parts_dir.glob("*.parquet")):
        try:
            table = pq.read_table(part, columns=["sample_id", "status"])
        except Exception:
            continue
        sample_ids = table.column("sample_id").to_pylist()
        statuses = table.column("status").to_pylist()
        for sample_id, status in zip(sample_ids, statuses, strict=True):
            if status == "done":
                done_ids.add(sample_id)
            elif (status == "failed") and (not retry_failed):
                done_ids.add(sample_id)
    return done_ids


def iter_parquet_rows(input_root: Path):
    parquet_files = sorted(input_root.rglob("latents_chunk_*.parquet"))
    for parquet_path in parquet_files:
        rel_path = parquet_path.relative_to(input_root)
        pf = pq.ParquetFile(parquet_path)
        row_idx_global = 0
        for batch in pf.iter_batches(batch_size=32):
            rows = batch.to_pylist()
            for row in rows:
                yield parquet_path, rel_path, row_idx_global, row
                row_idx_global += 1


def resolve_vae_pretrained(model_path: str):
    from diffusers import AutoencoderKLWan

    # Try common layouts: HF repo root with /vae, then direct VAE path.
    try:
        vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae")
    except Exception:
        vae = AutoencoderKLWan.from_pretrained(model_path)
    return vae


def _as_torch_factor(value: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=np.float32)
        return torch.from_numpy(arr).to(device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    return torch.tensor(float(value), device=device, dtype=dtype)


def _resolve_scaling_shift(cfg: Any) -> tuple[Any, Any]:
    scaling_factor = getattr(cfg, "scaling_factor", None)
    shift_factor = getattr(cfg, "shift_factor", None)
    arch_cfg = getattr(cfg, "arch_config", None)
    if arch_cfg is not None:
        scaling_factor = getattr(arch_cfg, "scaling_factor", scaling_factor)
        shift_factor = getattr(arch_cfg, "shift_factor", shift_factor)
    return scaling_factor, shift_factor


def apply_latent_transform(latents: torch.Tensor, vae: torch.nn.Module, transform_mode: str) -> torch.Tensor:
    cfg = getattr(vae, "config", None)
    if (cfg is None) or (transform_mode == "none"):
        return latents

    if transform_mode == "scaling_shift":
        scaling_factor, shift_factor = _resolve_scaling_shift(cfg)
        if (scaling_factor is None) and (shift_factor is None):
            raise ValueError("scaling_shift requested but VAE config has no scaling/shift factors.")
        if scaling_factor is not None:
            latents = latents / _as_torch_factor(scaling_factor, latents.device, latents.dtype)
        if shift_factor is not None:
            latents = latents + _as_torch_factor(shift_factor, latents.device, latents.dtype)
        return latents

    if transform_mode == "mean_std":
        latents_mean = getattr(cfg, "latents_mean", None)
        latents_std = getattr(cfg, "latents_std", None)
        if (latents_mean is None) or (latents_std is None):
            raise ValueError("mean_std requested but VAE config has no latents_mean/latents_std.")
        mean = _as_torch_factor(latents_mean, latents.device, latents.dtype)
        std = _as_torch_factor(latents_std, latents.device, latents.dtype)
        return latents * std + mean

    raise ValueError(f"Unsupported latent transform mode: {transform_mode}")


def _decode_latents_to_frames(latents: torch.Tensor, vae: torch.nn.Module) -> np.ndarray:
    with torch.inference_mode():
        decoded = vae.decode(latents)
    decoded_video = decoded.sample if hasattr(decoded, "sample") else decoded
    decoded_video = (decoded_video / 2 + 0.5).clamp(0, 1)
    frames = (decoded_video[0].permute(1, 2, 3, 0).detach().float().cpu().numpy() * 255.0).astype(np.uint8)
    return frames


def resolve_video_encode_config(args: argparse.Namespace) -> dict[str, Any]:
    profile_defaults = {
        "default": {"codec": "libx264", "crf": 17, "pix_fmt": "yuv420p", "preset": "medium"},
        "high": {"codec": "libx264", "crf": 14, "pix_fmt": "yuv444p", "preset": "slow"},
        "visually_lossless": {"codec": "libx264", "crf": 0, "pix_fmt": "yuv444p", "preset": "veryslow"},
    }
    cfg = profile_defaults[args.quality_profile].copy()
    if args.video_codec is not None:
        cfg["codec"] = args.video_codec
    if args.video_crf is not None:
        cfg["crf"] = int(args.video_crf)
    if args.video_pix_fmt is not None:
        cfg["pix_fmt"] = args.video_pix_fmt
    if args.video_preset is not None:
        cfg["preset"] = args.video_preset
    return cfg


def save_video_atomic(frames_uint8: np.ndarray, output_path: Path, fps: float, encode_cfg: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep .mp4 extension for ffmpeg compatibility.
    tmp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    ffmpeg_params = [
        "-crf",
        str(encode_cfg["crf"]),
        "-preset",
        str(encode_cfg["preset"]),
        "-pix_fmt",
        str(encode_cfg["pix_fmt"]),
    ]
    writer = imageio.get_writer(
        tmp_path,
        fps=float(fps),
        codec=str(encode_cfg["codec"]),
        format="FFMPEG",
        ffmpeg_params=ffmpeg_params,
    )
    try:
        for frame in frames_uint8:
            writer.append_data(frame)
    finally:
        writer.close()
    os.replace(tmp_path, output_path)


def decode_row_to_video(
    row: dict[str, Any],
    vae: torch.nn.Module,
    device: torch.device,
    decode_dtype: torch.dtype,
    fps_fallback: float,
    output_video_path: Path,
    latent_transform: str,
    encode_cfg: dict[str, Any],
) -> dict[str, Any]:
    latent_shape = row["vae_latent_shape"]
    latent_dtype = row["vae_latent_dtype"]
    np_dtype = dtype_from_str(latent_dtype)
    latent = np.frombuffer(row["vae_latent_bytes"], dtype=np_dtype).reshape(latent_shape).copy()

    latents = torch.from_numpy(latent).to(device=device, dtype=decode_dtype).unsqueeze(0)  # B C T H W
    latents = apply_latent_transform(latents, vae, transform_mode=latent_transform)
    frames = _decode_latents_to_frames(latents, vae)

    fps = float(row.get("fps") or fps_fallback)
    save_video_atomic(frames, output_video_path, fps=fps, encode_cfg=encode_cfg)

    return {
        "decoded_frames": int(frames.shape[0]),
        "decoded_h": int(frames.shape[1]),
        "decoded_w": int(frames.shape[2]),
        "fps": fps,
        "latent_transform": latent_transform,
        "video_codec": str(encode_cfg["codec"]),
        "video_crf": int(encode_cfg["crf"]),
        "video_pix_fmt": str(encode_cfg["pix_fmt"]),
        "video_preset": str(encode_cfg["preset"]),
    }


def _first_frame_mae(decoded_first_frame: np.ndarray, row: dict[str, Any]) -> float | None:
    img_bytes = row.get("pil_image_bytes")
    img_dtype = row.get("pil_image_dtype")
    img_shape = row.get("pil_image_shape")
    if (img_bytes is None) or (img_dtype is None) or (img_shape is None):
        return None
    ref = np.frombuffer(img_bytes, dtype=np.dtype(str(img_dtype))).reshape(img_shape)
    ref = ref.astype(np.float32, copy=False)
    pred = decoded_first_frame.astype(np.float32, copy=False)
    if pred.shape != ref.shape:
        return None
    return float(np.mean(np.abs(pred - ref)))


def auto_select_latent_transform(
    args: argparse.Namespace,
    input_root: Path,
    vae: torch.nn.Module,
    device: torch.device,
    decode_dtype: torch.dtype,
) -> str:
    if args.latent_transform != "auto":
        return args.latent_transform

    candidates = ["none"]
    cfg = getattr(vae, "config", None)
    scaling_factor, shift_factor = _resolve_scaling_shift(cfg) if cfg is not None else (None, None)
    if (scaling_factor is not None) or (shift_factor is not None):
        candidates.append("scaling_shift")
    if (cfg is not None) and (getattr(cfg, "latents_mean", None) is not None) and (getattr(cfg, "latents_std", None) is not None):
        candidates.append("mean_std")

    for parquet_path, rel_path, row_idx, row in iter_parquet_rows(input_root):
        row_id = str(row.get("id", ""))
        sample_id = stable_sample_id(str(rel_path), row_idx, row_id)
        if not in_my_shard(sample_id=sample_id, num_shards=args.num_shards, shard_id=args.shard_id):
            continue
        if row.get("pil_image_bytes") is None:
            continue
        latent = np.frombuffer(row["vae_latent_bytes"], dtype=dtype_from_str(str(row["vae_latent_dtype"])))
        latent = latent.reshape(row["vae_latent_shape"]).copy()
        latents = torch.from_numpy(latent).to(device=device, dtype=decode_dtype).unsqueeze(0)
        scores: dict[str, float] = {}
        for mode in candidates:
            try:
                transformed = apply_latent_transform(latents, vae, mode)
                first_frame = _decode_latents_to_frames(transformed, vae)[0]
                mae = _first_frame_mae(first_frame, row)
                if mae is not None:
                    scores[mode] = mae
            except Exception:
                continue
        if scores:
            best = min(scores, key=scores.get)
            ordered = ", ".join(f"{k}={v:.4f}" for k, v in sorted(scores.items(), key=lambda x: x[1]))
            print(f"[decode] auto latent_transform picked '{best}' from sample_id={sample_id} ({ordered})")
            return best

    fallback = "mean_std" if "mean_std" in candidates else "none"
    print(f"[decode] auto latent_transform fallback -> '{fallback}' (no probe sample with reference frame)")
    return fallback


def stage_decode(
    args: argparse.Namespace,
    input_root: Path,
    output_root: Path,
    paths: dict[str, Path],
) -> None:
    if args.track_only:
        return

    device = torch.device(
        args.device if args.device != "cuda" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    decode_dtype = torch_dtype_from_name(args.decode_dtype)
    done_ids = set()
    if not args.no_resume and not args.force:
        done_ids = load_manifest_status(paths["decode_manifest_parts"], retry_failed=args.retry_failed)

    vae = resolve_vae_pretrained(args.vae_model_path).to(device=device, dtype=decode_dtype)
    vae.eval()
    latent_transform = auto_select_latent_transform(
        args=args,
        input_root=input_root,
        vae=vae,
        device=device,
        decode_dtype=decode_dtype,
    )
    encode_cfg = resolve_video_encode_config(args)
    print(
        "[decode-config] "
        f"vae_model={args.vae_model_path} "
        f"latent_transform={latent_transform} "
        f"codec={encode_cfg['codec']} crf={encode_cfg['crf']} "
        f"pix_fmt={encode_cfg['pix_fmt']} preset={encode_cfg['preset']}"
    )
    decode_manifest = ManifestBuffer(paths["decode_manifest_parts"], prefix="decode", flush_every=args.flush_every)

    processed = 0
    for parquet_path, rel_path, row_idx, row in iter_parquet_rows(input_root):
        row_id = str(row.get("id", ""))
        sample_id = stable_sample_id(str(rel_path), row_idx, row_id)
        if not in_my_shard(sample_id=sample_id, num_shards=args.num_shards, shard_id=args.shard_id):
            continue
        if sample_id in done_ids:
            continue
        if (args.max_decode_samples >= 0) and (processed >= args.max_decode_samples):
            break

        rel_parent = rel_path.parent
        stem = parquet_path.stem
        video_name = f"{sample_id}.mp4"
        output_video_path = paths["videos"] / rel_parent / stem / video_name
        record_base = {
            "sample_id": sample_id,
            "source_parquet": str(rel_path),
            "source_row_idx": int(row_idx),
            "id": row_id,
            "file_name": str(row.get("file_name", "")),
            "caption": str(row.get("caption", "")),
            "media_type": str(row.get("media_type", "")),
            "width": int(row.get("width", 0) or 0),
            "height": int(row.get("height", 0) or 0),
            "num_frames": int(row.get("num_frames", 0) or 0),
            "duration_sec": float(row.get("duration_sec", 0.0) or 0.0),
            "video_path": str(output_video_path),
            "vae_latent_shape_json": json.dumps(row.get("vae_latent_shape", [])),
            "vae_latent_dtype": str(row.get("vae_latent_dtype", "")),
            "status": "failed",
            "error_message": "",
        }

        try:
            if output_video_path.exists() and (not args.force):
                record_base["status"] = "done"
            else:
                decode_info = decode_row_to_video(
                    row=row,
                    vae=vae,
                    device=device,
                    decode_dtype=decode_dtype,
                    fps_fallback=args.fps_fallback,
                    output_video_path=output_video_path,
                        latent_transform=latent_transform,
                        encode_cfg=encode_cfg,
                )
                record_base.update(decode_info)
                record_base["status"] = "done"
            processed += 1
            print(f"[decode] done sample_id={sample_id} -> {output_video_path}")
        except Exception as exc:
            record_base["error_message"] = str(exc)
            print(f"[decode] failed sample_id={sample_id}: {exc}")
        decode_manifest.add(record_base)

    decode_manifest.flush()


def iter_done_decode_records(decode_parts_dir: Path):
    for part in sorted(decode_parts_dir.glob("*.parquet")):
        table = pq.read_table(part)
        for row in table.to_pylist():
            if row.get("status") == "done":
                yield row


def stage_track(args: argparse.Namespace, paths: dict[str, Path]) -> None:
    if args.decode_only:
        return

    done_ids = set()
    if not args.no_resume and not args.force:
        done_ids = load_manifest_status(paths["tracks_manifest_parts"], retry_failed=args.retry_failed)

    track_manifest = ManifestBuffer(paths["tracks_manifest_parts"], prefix="track", flush_every=args.flush_every)
    processed = 0
    visualized_once = False

    for row in iter_done_decode_records(paths["decode_manifest_parts"]):
        sample_id = str(row["sample_id"])
        if not in_my_shard(sample_id=sample_id, num_shards=args.num_shards, shard_id=args.shard_id):
            continue
        if sample_id in done_ids:
            continue
        if (args.max_track_samples >= 0) and (processed >= args.max_track_samples):
            break

        video_path = Path(str(row["video_path"]))
        if not video_path.exists():
            continue
        track_path = paths["tracks"] / f"{sample_id}.npz"
        record = {
            "sample_id": sample_id,
            "video_path": str(video_path),
            "track_path": str(track_path),
            "mode": args.track_mode,
            "grid_size": int(args.grid_size),
            "grid_query_frame": int(args.grid_query_frame),
            "status": "failed",
            "error_message": "",
        }
        try:
            save_vis = args.visualize_first and (not visualized_once)
            tracks_shape, _ = run_tracking(
                video_path=video_path,
                output_npz=track_path,
                mode=args.track_mode,
                grid_size=args.grid_size,
                grid_query_frame=args.grid_query_frame,
                backward_tracking=args.backward_tracking,
                save_vis=save_vis,
                vis_dir=paths["vis"],
                vis_fps=args.vis_fps,
            )
            record["status"] = "done"
            record["num_frames"] = int(tracks_shape[1]) if len(tracks_shape) > 1 else -1
            record["num_points"] = int(tracks_shape[2]) if len(tracks_shape) > 2 else -1
            if save_vis:
                visualized_once = True
            processed += 1
            print(f"[track] done sample_id={sample_id} -> {track_path}")
        except Exception as exc:
            record["error_message"] = str(exc)
            print(f"[track] failed sample_id={sample_id}: {exc}")
        track_manifest.add(record)

    track_manifest.flush()


def main() -> None:
    args = parse_args()
    if args.decode_only and args.track_only:
        raise ValueError("Cannot use --decode_only and --track_only at the same time.")
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if (args.shard_id < 0) or (args.shard_id >= args.num_shards):
        raise ValueError("--shard_id must satisfy 0 <= shard_id < num_shards")

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    if not input_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")

    paths = ensure_dirs(output_root)
    print(f"[config] input_root={input_root}")
    print(f"[config] output_root={output_root}")
    print(f"[config] shard={args.shard_id}/{args.num_shards}")

    stage_decode(args=args, input_root=input_root, output_root=output_root, paths=paths)
    stage_track(args=args, paths=paths)
    print("[done] pipeline finished.")


if __name__ == "__main__":
    main()
