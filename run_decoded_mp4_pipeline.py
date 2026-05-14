import argparse
import fcntl
import hashlib
import json
import os
import importlib.util
import importlib
import sys
import uuid
from pathlib import Path
from typing import Any

import imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from default_inference import load_model
from cotracker.utils.visualizer import Visualizer, read_video_from_path


DEFAULT_SOURCE_OUTPUT_ROOT = "/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/outputs"
DEFAULT_OUTPUT_ROOT = "/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/outputs_wan21_16fps_reruntrack"
DEFAULT_WANMOVE_CKPT_DIR = "/data/shared-vilab/pretrained_models/Wan-Move-14B-480P"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read decoded mp4s, resample fps, encode with Wan2.1 VAE, rerun CoTracker."
    )
    parser.add_argument("--source_output_root", type=str, default=DEFAULT_SOURCE_OUTPUT_ROOT)
    parser.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--wanmove_ckpt_dir", type=str, default=DEFAULT_WANMOVE_CKPT_DIR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--encode_dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument("--target_fps", type=float, default=16.0)
    parser.add_argument(
        "--wan_move_size",
        type=str,
        default="480*832",
        choices=["480*832", "832*480"],
        help="Output frame size as H*W to match Wan-Move supported resolutions.",
    )
    parser.add_argument(
        "--resize_mode",
        type=str,
        default="center_crop",
        choices=["center_crop", "stretch"],
        help="Resize strategy before VAE encoding. center_crop preserves aspect ratio.",
    )
    parser.add_argument(
        "--target_num_frames",
        type=int,
        default=-1,
        help="If >0, uniformly sample exactly this many frames.",
    )
    parser.add_argument("--fps_fallback", type=float, default=24.0)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument(
        "--max_samples_total",
        type=int,
        default=-1,
        help="Global sample cap shared across all shards/processes for this output_root.",
    )
    parser.add_argument("--track_mode", type=str, default="offline", choices=["offline", "online"])
    parser.add_argument("--grid_size", type=int, default=32)
    parser.add_argument("--grid_query_frame", type=int, default=0)
    parser.add_argument("--backward_tracking", action="store_true")
    parser.add_argument("--visualize_first", action="store_true")
    parser.add_argument("--vis_fps", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--retry_failed", action="store_true")
    parser.add_argument("--flush_every", type=int, default=32)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    return parser.parse_args()


def torch_dtype_from_name(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def in_my_shard(sample_id: str, num_shards: int, shard_id: int) -> bool:
    if num_shards <= 1:
        return True
    bucket = int(hashlib.sha1(sample_id.encode("utf-8")).hexdigest(), 16) % num_shards
    return bucket == shard_id


def ensure_dirs(output_root: Path) -> dict[str, Path]:
    paths = {
        "videos": output_root / "videos_16fps",
        "latents": output_root / "latents_wan21",
        "clip_fea": output_root / "clip_fea",
        "tracks": output_root / "tracks",
        "vis": output_root / "vis",
        "manifests_root": output_root / "manifests",
        "reencode_manifest_parts": output_root / "manifests" / "reencode_manifest_parts",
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


class GlobalSampleLimiter:
    def __init__(self, counter_path: Path, max_samples_total: int, initial_count: int = 0) -> None:
        self.counter_path = counter_path
        self.max_samples_total = int(max_samples_total)
        self.counter_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.counter_path.exists():
            self.counter_path.write_text(json.dumps({"count": int(max(0, initial_count))}), encoding="utf-8")

    def reserve_one(self) -> bool:
        if self.max_samples_total < 0:
            return True
        with self.counter_path.open("r+", encoding="utf-8") as fp:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
            raw = fp.read().strip()
            state = json.loads(raw) if raw else {"count": 0}
            count = int(state.get("count", 0))
            if count >= self.max_samples_total:
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
                return False
            state["count"] = count + 1
            fp.seek(0)
            fp.truncate(0)
            fp.write(json.dumps(state))
            fp.flush()
            os.fsync(fp.fileno())
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        return True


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


def load_manifest_terminal_count(parts_dir: Path, retry_failed: bool) -> int:
    return len(load_manifest_status(parts_dir=parts_dir, retry_failed=retry_failed))


def load_wanmove_vae(ckpt_dir: Path, device: torch.device, encode_dtype: torch.dtype):
    vae_path = ckpt_dir / "Wan2.1_VAE.pth"
    if not vae_path.exists():
        raise FileNotFoundError(f"Wan-Move VAE checkpoint not found: {vae_path}")

    repo_root = Path(__file__).resolve().parents[1] / "Wan-Move"
    module_path = repo_root / "wan" / "modules" / "vae.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Wan-Move VAE module not found: {module_path}")

    spec = importlib.util.spec_from_file_location("wanmove_vae_module", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    WanVAE = getattr(module, "WanVAE")
    return WanVAE(vae_pth=str(vae_path), dtype=encode_dtype, device=device.type)


def load_wanmove_clip(ckpt_dir: Path, device: torch.device, encode_dtype: torch.dtype):
    clip_ckpt = ckpt_dir / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
    tokenizer_path = ckpt_dir / "xlm-roberta-large"
    if not clip_ckpt.exists():
        raise FileNotFoundError(f"Wan-Move CLIP checkpoint not found: {clip_ckpt}")
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Wan-Move CLIP tokenizer path not found: {tokenizer_path}")

    repo_root = Path(__file__).resolve().parents[1] / "Wan-Move"
    if not (repo_root / "wan" / "modules" / "clip.py").exists():
        raise FileNotFoundError(f"Wan-Move CLIP module not found under: {repo_root}")
    sys.path.insert(0, str(repo_root))
    try:
        module = importlib.import_module("wan.modules.clip")
        CLIPModel = getattr(module, "CLIPModel")
    finally:
        if sys.path and sys.path[0] == str(repo_root):
            sys.path.pop(0)
    return CLIPModel(
        dtype=encode_dtype,
        device=device.type,
        checkpoint_path=str(clip_ckpt),
        tokenizer_path=str(tokenizer_path),
    )


def iter_done_decode_records(source_output_root: Path):
    parts_dir = source_output_root / "manifests" / "decode_manifest_parts"
    for part in sorted(parts_dir.glob("*.parquet")):
        table = pq.read_table(part)
        for row in table.to_pylist():
            if row.get("status") == "done":
                yield row


def read_video_with_fps(video_path: Path, fps_fallback: float) -> tuple[np.ndarray, float]:
    reader = imageio.get_reader(video_path, format="FFMPEG")
    fps = float(reader.get_meta_data().get("fps", fps_fallback))
    frames = []
    for frame in reader:
        frames.append(frame)
    reader.close()
    if not frames:
        raise RuntimeError(f"No frames read from video: {video_path}")
    return np.stack(frames, axis=0), fps


def resample_frames(
    frames: np.ndarray,
    source_fps: float,
    target_fps: float,
    target_num_frames: int,
) -> np.ndarray:
    src_t = frames.shape[0]
    if target_num_frames > 0:
        out_t = target_num_frames
    else:
        out_t = max(1, int(round(src_t * target_fps / source_fps)))
    if out_t == src_t:
        return frames
    idx = np.linspace(0, src_t - 1, out_t).round().astype(np.int64)
    idx = np.clip(idx, 0, src_t - 1)
    return frames[idx]


def resize_frames_to_hw(frames: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if frames.shape[1] == target_h and frames.shape[2] == target_w:
        return frames
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
    x = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    return x.cpu().numpy()


def resize_frames_to_hw_center_crop(frames: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    src_h = int(frames.shape[1])
    src_w = int(frames.shape[2])
    if src_h == target_h and src_w == target_w:
        return frames
    target_ar = target_w / target_h
    src_ar = src_w / src_h

    # 1) Center-crop to target aspect ratio first (no distortion).
    if src_ar > target_ar:
        crop_h = src_h
        crop_w = max(1, int(round(crop_h * target_ar)))
    else:
        crop_w = src_w
        crop_h = max(1, int(round(crop_w / target_ar)))

    top = max(0, (src_h - crop_h) // 2)
    left = max(0, (src_w - crop_w) // 2)
    cropped = frames[:, top : top + crop_h, left : left + crop_w, :]

    # 2) Resize cropped frames to exact target resolution.
    x = torch.from_numpy(cropped).permute(0, 3, 1, 2).float()
    if crop_h != target_h or crop_w != target_w:
        x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
    x = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    return x.cpu().numpy()


def save_video_atomic(frames_uint8: np.ndarray, output_path: Path, fps: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    writer = imageio.get_writer(
        tmp_path,
        fps=float(fps),
        codec="libx264",
        format="FFMPEG",
        ffmpeg_params=["-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p"],
    )
    try:
        for frame in frames_uint8:
            writer.append_data(frame)
    finally:
        writer.close()
    os.replace(tmp_path, output_path)


def encode_frames_to_latents(
    frames_uint8: np.ndarray,
    wanmove_vae,
    device: torch.device,
) -> np.ndarray:
    pixel = torch.from_numpy(frames_uint8).permute(3, 0, 1, 2).unsqueeze(0).contiguous().float()
    pixel = (pixel / 127.5) - 1.0
    pixel = pixel.to(device=device)
    with torch.inference_mode():
        latents = wanmove_vae.encode([pixel[0]])[0]
    latents = latents.detach().to(dtype=torch.float16).cpu().numpy()  # [C, T, H, W]
    return latents


def extract_clip_feature_from_first_frame(
    frames_uint8: np.ndarray,
    wanmove_clip,
    device: torch.device,
) -> np.ndarray:
    # CLIPModel.visual expects a list of [C, T, H, W] tensors in [-1, 1].
    first = torch.from_numpy(frames_uint8[0]).permute(2, 0, 1).unsqueeze(1).contiguous().float()
    first = (first / 127.5) - 1.0  # [3, 1, H, W]
    first = first.to(device=device)
    with torch.inference_mode():
        clip_fea = wanmove_clip.visual([first])[0]  # [257, 1280]
    return clip_fea.detach().to(dtype=torch.float16).cpu().numpy()


def stage_samplewise_pipeline(
    args: argparse.Namespace, source_output_root: Path, paths: dict[str, Path]
) -> None:
    done_track_ids = set()
    if not args.no_resume and not args.force:
        done_track_ids = load_manifest_status(paths["tracks_manifest_parts"], retry_failed=args.retry_failed)

    target_h, target_w = map(int, args.wan_move_size.split("*"))
    device = torch.device(
        args.device if args.device != "cuda" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    encode_dtype = torch_dtype_from_name(args.encode_dtype)
    wanmove_vae = load_wanmove_vae(
        ckpt_dir=Path(args.wanmove_ckpt_dir),
        device=device,
        encode_dtype=encode_dtype,
    )
    wanmove_clip = load_wanmove_clip(
        ckpt_dir=Path(args.wanmove_ckpt_dir),
        device=device,
        encode_dtype=encode_dtype,
    )
    track_model = load_model(mode=args.track_mode, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    reencode_manifest = ManifestBuffer(
        paths["reencode_manifest_parts"], prefix="reencode", flush_every=args.flush_every
    )
    track_manifest = ManifestBuffer(
        paths["tracks_manifest_parts"], prefix="track", flush_every=args.flush_every
    )
    processed = 0
    visualized_once = False
    limiter = None
    if args.max_samples_total >= 0:
        initial_count = 0
        if not args.no_resume and not args.force:
            initial_count = load_manifest_terminal_count(
                paths["tracks_manifest_parts"], retry_failed=args.retry_failed
            )
        limiter = GlobalSampleLimiter(
            counter_path=paths["manifests_root"] / "max_samples_total_counter.json",
            max_samples_total=args.max_samples_total,
            initial_count=initial_count,
        )

    for row in iter_done_decode_records(source_output_root):
        sample_id = str(row["sample_id"])
        if not in_my_shard(sample_id=sample_id, num_shards=args.num_shards, shard_id=args.shard_id):
            continue
        if sample_id in done_track_ids:
            continue
        if (args.max_samples >= 0) and (processed >= args.max_samples):
            break
        if (limiter is not None) and (not limiter.reserve_one()):
            print("[limit] reached max_samples_total; stopping this shard.")
            break

        src_video_path = Path(str(row["video_path"]))
        out_video_path = paths["videos"] / f"{sample_id}.mp4"
        out_latent_path = paths["latents"] / f"{sample_id}.npz"
        out_clip_path = paths["clip_fea"] / f"{sample_id}.npz"
        track_path = paths["tracks"] / f"{sample_id}.npz"

        reencode_record = {
            "sample_id": sample_id,
            "source_video_path": str(src_video_path),
            "video_path": str(out_video_path),
            "latent_path": str(out_latent_path),
            "clip_fea_path": str(out_clip_path),
            "caption": str(row.get("caption", "")),
            "target_fps": float(args.target_fps),
            "wan_move_size": args.wan_move_size,
            "resize_mode": args.resize_mode,
            "target_num_frames": int(args.target_num_frames),
            "wanmove_ckpt_dir": args.wanmove_ckpt_dir,
            "status": "failed",
            "error_message": "",
        }
        track_record = {
            "sample_id": sample_id,
            "video_path": str(out_video_path),
            "track_path": str(track_path),
            "mode": args.track_mode,
            "grid_size": int(args.grid_size),
            "grid_query_frame": int(args.grid_query_frame),
            "target_fps": float(args.target_fps),
            "status": "failed",
            "error_message": "",
        }

        try:
            if (out_video_path.exists() and out_latent_path.exists() and out_clip_path.exists()) and (not args.force):
                reencode_record["status"] = "done"
            else:
                frames, source_fps = read_video_with_fps(src_video_path, fps_fallback=args.fps_fallback)
                frames = resample_frames(
                    frames=frames,
                    source_fps=source_fps,
                    target_fps=args.target_fps,
                    target_num_frames=args.target_num_frames,
                )
                if args.resize_mode == "center_crop":
                    frames = resize_frames_to_hw_center_crop(frames, target_h=target_h, target_w=target_w)
                else:
                    frames = resize_frames_to_hw(frames, target_h=target_h, target_w=target_w)
                save_video_atomic(frames, out_video_path, fps=args.target_fps)
                latents = encode_frames_to_latents(
                    frames_uint8=frames,
                    wanmove_vae=wanmove_vae,
                    device=device,
                )
                out_latent_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out_latent_path, latents=latents)
                clip_fea = extract_clip_feature_from_first_frame(
                    frames_uint8=frames,
                    wanmove_clip=wanmove_clip,
                    device=device,
                )
                out_clip_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out_clip_path, clip_fea=clip_fea)
                reencode_record["source_fps"] = float(source_fps)
                reencode_record["num_frames"] = int(frames.shape[0])
                reencode_record["resized_h"] = int(frames.shape[1])
                reencode_record["resized_w"] = int(frames.shape[2])
                reencode_record["latent_shape_json"] = json.dumps(list(latents.shape))
                reencode_record["latent_dtype"] = "float16"
                reencode_record["clip_fea_shape_json"] = json.dumps(list(clip_fea.shape))
                reencode_record["clip_fea_dtype"] = "float16"
                reencode_record["status"] = "done"

            print(f"[reencode] done sample_id={sample_id} -> {out_latent_path}")
            reencode_manifest.add(reencode_record)
        except Exception as exc:
            reencode_record["error_message"] = str(exc)
            print(f"[reencode] failed sample_id={sample_id}: {exc}")
            reencode_manifest.add(reencode_record)
            track_record["error_message"] = f"reencode_failed: {exc}"
            track_manifest.add(track_record)
            continue

        try:
            save_vis = args.visualize_first and (not visualized_once)
            tracks_shape, _ = run_tracking_with_loaded_model(
                model=track_model,
                video_path=out_video_path,
                output_npz=track_path,
                mode=args.track_mode,
                grid_size=args.grid_size,
                grid_query_frame=args.grid_query_frame,
                backward_tracking=args.backward_tracking,
                save_vis=save_vis,
                vis_dir=paths["vis"],
                vis_fps=args.vis_fps,
            )
            track_record["status"] = "done"
            track_record["num_frames"] = int(tracks_shape[1]) if len(tracks_shape) > 1 else -1
            track_record["num_points"] = int(tracks_shape[2]) if len(tracks_shape) > 2 else -1
            if save_vis:
                visualized_once = True
            print(f"[track] done sample_id={sample_id} -> {track_path}")
        except Exception as exc:
            track_record["error_message"] = str(exc)
            print(f"[track] failed sample_id={sample_id}: {exc}")
        track_manifest.add(track_record)
        processed += 1

    reencode_manifest.flush()
    track_manifest.flush()
    del wanmove_vae
    del wanmove_clip
    del track_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def iter_done_reencode_records(reencode_parts_dir: Path):
    for part in sorted(reencode_parts_dir.glob("*.parquet")):
        table = pq.read_table(part)
        for row in table.to_pylist():
            if row.get("status") == "done":
                yield row


def run_tracking_with_loaded_model(
    model: torch.nn.Module,
    video_path: Path,
    output_npz: Path,
    mode: str,
    grid_size: int,
    grid_query_frame: int,
    backward_tracking: bool,
    save_vis: bool,
    vis_dir: Path,
    vis_fps: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = read_video_from_path(str(video_path))
    if frames is None:
        raise RuntimeError(f"Failed to read video: {video_path}")

    video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().to(device)  # B T C H W
    with torch.inference_mode():
        pred_tracks, pred_visibility = model(
            video,
            grid_size=grid_size,
            grid_query_frame=grid_query_frame,
            backward_tracking=backward_tracking,
        )

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        tracks=pred_tracks.detach().cpu().numpy(),
        visibility=pred_visibility.detach().cpu().numpy(),
        video_path=str(video_path),
        mode=mode,
        grid_size=grid_size,
        grid_query_frame=grid_query_frame,
        backward_tracking=backward_tracking,
    )

    if save_vis:
        vis = Visualizer(save_dir=str(vis_dir), pad_value=120, linewidth=3, fps=vis_fps)
        vis_filename = output_npz.stem + "_vis"
        vis.visualize(
            video.detach().cpu(),
            pred_tracks.detach().cpu(),
            pred_visibility.detach().cpu(),
            filename=vis_filename,
            query_frame=0 if backward_tracking else grid_query_frame,
            save_video=True,
        )

    return tuple(pred_tracks.shape), tuple(pred_visibility.shape)


def stage_track(args: argparse.Namespace, paths: dict[str, Path]) -> None:
    done_ids = set()
    if not args.no_resume and not args.force:
        done_ids = load_manifest_status(paths["tracks_manifest_parts"], retry_failed=args.retry_failed)
    manifest = ManifestBuffer(paths["tracks_manifest_parts"], prefix="track", flush_every=args.flush_every)
    processed = 0
    visualized_once = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(mode=args.track_mode, device=device)

    for row in iter_done_reencode_records(paths["reencode_manifest_parts"]):
        sample_id = str(row["sample_id"])
        if not in_my_shard(sample_id=sample_id, num_shards=args.num_shards, shard_id=args.shard_id):
            continue
        if sample_id in done_ids:
            continue
        if (args.max_samples >= 0) and (processed >= args.max_samples):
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
            "target_fps": float(args.target_fps),
            "status": "failed",
            "error_message": "",
        }
        try:
            save_vis = args.visualize_first and (not visualized_once)
            tracks_shape, _ = run_tracking_with_loaded_model(
                model=model,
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
        manifest.add(record)
    manifest.flush()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if (args.shard_id < 0) or (args.shard_id >= args.num_shards):
        raise ValueError("--shard_id must satisfy 0 <= shard_id < num_shards")

    source_output_root = Path(args.source_output_root)
    output_root = Path(args.output_root)
    if not source_output_root.exists():
        raise FileNotFoundError(f"Source output root does not exist: {source_output_root}")

    paths = ensure_dirs(output_root)
    print(f"[config] source_output_root={source_output_root}")
    print(f"[config] output_root={output_root}")
    print(f"[config] shard={args.shard_id}/{args.num_shards}")
    print(f"[config] target_fps={args.target_fps} target_num_frames={args.target_num_frames}")
    print(f"[config] wan_move_size={args.wan_move_size}")
    print(f"[config] resize_mode={args.resize_mode}")
    print(f"[config] max_samples={args.max_samples} max_samples_total={args.max_samples_total}")
    print(f"[config] wanmove_ckpt_dir={args.wanmove_ckpt_dir}")

    stage_samplewise_pipeline(args=args, source_output_root=source_output_root, paths=paths)
    print("[done] pipeline finished.")


if __name__ == "__main__":
    main()
