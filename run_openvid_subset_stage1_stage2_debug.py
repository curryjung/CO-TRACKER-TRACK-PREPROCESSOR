import argparse
import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from cotracker.utils.visualizer import Visualizer


@dataclass(frozen=True)
class StageCfg:
    canonical_fps: float = 24.0
    canonical_hw: Tuple[int, int] = (720, 1280)  # H, W
    canonical_num_frames: int = 121

    grid_size: int = 50
    grid_query_frame: int = 0

    stage2_fps: float = 16.0
    stage2_num_frames: int = 81
    stage2_crop_w: int = 1248
    stage2_crop_h: int = 720
    stage2_out_w: int = 832
    stage2_out_h: int = 480
    canonical_crop_x0: int = 16  # 1280 -> 1248 center crop offset in x


def read_frames_mp4(video_path: Path, max_frames: int) -> Tuple[np.ndarray, float]:
    reader = imageio.get_reader(str(video_path), format="FFMPEG")
    meta = reader.get_meta_data()
    source_fps = float(meta.get("fps", 24.0))
    frames = []
    for i, frame in enumerate(reader):
        frames.append(frame)
        if max_frames > 0 and (i + 1) >= max_frames:
            break
    reader.close()
    if not frames:
        raise RuntimeError(f"No frames read: {video_path}")
    frames_np = np.stack(frames, axis=0)
    if frames_np.ndim != 4 or frames_np.shape[-1] != 3:
        raise RuntimeError(f"Unexpected frames shape {frames_np.shape} for {video_path}")
    return frames_np.astype(np.uint8), source_fps


def get_fps_mp4(video_path: Path, fps_fallback: float = 24.0) -> float:
    reader = imageio.get_reader(str(video_path), format="FFMPEG")
    meta = reader.get_meta_data()
    reader.close()
    return float(meta.get("fps", fps_fallback))


def resample_frames_nearest(
    frames: np.ndarray,
    source_fps: float,
    target_fps: float,
    target_num_frames: int,
) -> np.ndarray:
    # Nearest resampling by index mapping; deterministic and stable.
    src_t = int(frames.shape[0])
    if target_num_frames <= 0:
        raise ValueError("target_num_frames must be > 0")
    idx = np.linspace(0, src_t - 1, target_num_frames)
    idx = np.round(idx).astype(np.int64)
    idx = np.clip(idx, 0, src_t - 1)
    return frames[idx]


def resize_frames(frames: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    # frames: [T, H, W, 3] uint8
    resized = []
    for t in range(frames.shape[0]):
        frame = frames[t]
        out = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        resized.append(out)
    return np.stack(resized, axis=0)


def center_crop_to_aspect(frames: np.ndarray, target_ar: float) -> np.ndarray:
    # target_ar = W/H
    _, h, w, _ = frames.shape
    src_ar = w / h
    if abs(src_ar - target_ar) < 1e-6:
        return frames
    if src_ar > target_ar:
        crop_w = int(round(h * target_ar))
        crop_h = h
    else:
        crop_w = w
        crop_h = int(round(w / target_ar))

    crop_w = max(1, min(w, crop_w))
    crop_h = max(1, min(h, crop_h))
    top = max(0, (h - crop_h) // 2)
    left = max(0, (w - crop_w) // 2)
    return frames[:, top : top + crop_h, left : left + crop_w, :]


def save_video_mp4(frames_uint8: np.ndarray, out_path: Path, fps: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep `.mp4` extension for FFmpeg container/codec inference.
    # Example: canonical.mp4 -> canonical.tmp.mp4 (still ends with .mp4)
    tmp_path = out_path.with_suffix(f".tmp{out_path.suffix}")
    writer = imageio.get_writer(
        str(tmp_path),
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
    os.replace(tmp_path, out_path)


def load_cotracker_offline_model(device: torch.device):
    # Loads cotracker3 offline hub model once.
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
    model = model.to(device)
    model.eval()
    return model


def extract_tracks_and_visibility(npz_path: Path):
    data = np.load(str(npz_path))
    if "tracks" not in data or "visibility" not in data:
        raise KeyError(f"Missing keys in {npz_path}. Keys: {list(data.keys())}")
    tracks = data["tracks"]
    visibility = data["visibility"]
    return tracks, visibility


def visibility0_to_1d(visibility: np.ndarray, t0: int = 0) -> np.ndarray:
    # Supports shapes:
    # - [B, T, N]
    # - [B, T, N, 1]
    # - [T, N]
    v = visibility
    if v.ndim == 4:
        # [B,T,N,1]
        v0 = v[0, t0, :, 0]
    elif v.ndim == 3:
        # [B,T,N]
        v0 = v[0, t0, :]
    elif v.ndim == 2:
        # [T,N]
        v0 = v[t0, :]
    else:
        raise ValueError(f"Unsupported visibility shape: {v.shape}")
    return v0


def transform_tracks_canon_to_stage2(
    tracks_canon: np.ndarray,
    visibility: np.ndarray,
    stage2_num_frames: int,
    canon_fps: float,
    stage2_fps: float,
    cfg: StageCfg,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    tracks_canon: [T_canon, N, 2] (x,y) in canonical 1280x720 coords
    visibility: same batchless as tracks_canon OR original with batch
    returns:
      tracks_stage2: [81, M, 2] float32
      visibility_stage2: [81, M] float32
      survived_idx: [M] int64 indices into N
    """
    t_canon, n, d = tracks_canon.shape
    if d != 2:
        raise ValueError(f"tracks last dim must be 2, got {d}")

    v0 = visibility0_to_1d(visibility, t0=0)
    x0 = tracks_canon[0, :, 0]
    y0 = tracks_canon[0, :, 1]

    # survival at j=0 only (as requested)
    x_min, x_max = cfg.canonical_crop_x0, cfg.canonical_crop_x0 + cfg.stage2_crop_w
    y_min, y_max = 0, cfg.canonical_hw[0]
    # visibility validity threshold; cotracker returns probability-ish scores.
    valid = (v0 > 0.5) & (x0 > 0) & (y0 > 0)
    valid &= (x0 >= x_min) & (x0 < x_max) & (y0 >= y_min) & (y0 < y_max)
    survived_idx = np.where(valid)[0].astype(np.int64)

    if survived_idx.size == 0:
        # keep empty arrays but let pipeline proceed for debugging.
        return (
            np.zeros((stage2_num_frames, 0, 2), dtype=np.float32),
            np.zeros((stage2_num_frames, 0), dtype=np.float32),
            survived_idx,
        )

    tracks_stage2 = np.zeros((stage2_num_frames, survived_idx.size, 2), dtype=np.float32)
    visibility_stage2 = np.zeros((stage2_num_frames, survived_idx.size), dtype=np.float32)

    x_scale = cfg.stage2_out_w / cfg.stage2_crop_w  # 832/1248 = 2/3
    y_scale = cfg.stage2_out_h / cfg.stage2_crop_h  # 480/720 = 2/3
    for j in range(stage2_num_frames):
        i = int(round((j * canon_fps) / stage2_fps))  # i(j) = round(1.5*j)
        i = max(0, min(i, t_canon - 1))
        xy = tracks_canon[i, survived_idx, :]  # [M,2]

        # crop/resize transform:
        # stage2 crop is x in [16, 16+1248), y in [0,720)
        x_final = (xy[:, 0] - cfg.canonical_crop_x0) * x_scale
        y_final = xy[:, 1] * y_scale
        tracks_stage2[j, :, 0] = x_final
        tracks_stage2[j, :, 1] = y_final

        # visibility resample from canonical i
        if visibility.ndim == 4:
            visibility_ij = visibility[0, i, survived_idx, 0]
        elif visibility.ndim == 3:
            visibility_ij = visibility[0, i, survived_idx]
        elif visibility.ndim == 2:
            visibility_ij = visibility[i, survived_idx]
        else:
            raise ValueError(f"Unsupported visibility shape: {visibility.shape}")
        visibility_stage2[j, :] = visibility_ij.astype(np.float32)

    return tracks_stage2, visibility_stage2, survived_idx


def load_wan2_1_vae(vae_pth: Path, device: torch.device, dtype: torch.dtype):
    from videox_fun.models import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(str(vae_pth))
    vae = vae.to(device=device, dtype=dtype)
    vae.eval()
    return vae


def encode_decode_with_vae(
    frames_uint8: np.ndarray,
    vae,
    device: torch.device,
    dtype: torch.dtype,
):
    """
    frames_uint8: [T, H, W, 3], uint8
    returns:
      latents_cpu (torch.Tensor)
      decoded_frames_uint8: [T,H,W,3]
    """
    # normalize to [-1,1]
    video = torch.from_numpy(frames_uint8).to(dtype=torch.float32)  # [T,H,W,3]
    video = (video / 127.5) - 1.0
    video = video.permute(0, 3, 1, 2).contiguous()  # [T,3,H,W]
    video = video.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()  # [B,3,T,H,W]
    video = video.to(device=device, dtype=dtype)

    with torch.inference_mode():
        posterior = vae.encode(video)[0]
        latents = posterior.mode()
        decoded = vae.decode(latents).sample

    decoded_video = decoded[0].permute(1, 2, 3, 0)  # [T,H,W,3] in [-1,1]
    decoded_video = (decoded_video / 2 + 0.5).clamp(0, 1)
    decoded_uint8 = (decoded_video * 255.0).round().to(torch.uint8).cpu().numpy()
    return latents.detach().cpu(), decoded_uint8


def load_wan_clip_model(clip_pth: Path, device: torch.device, dtype: torch.dtype):
    from videox_fun.models import CLIPModel

    clip_model = CLIPModel.from_pretrained(str(clip_pth))
    clip_model = clip_model.to(device=device, dtype=dtype)
    clip_model.eval()
    return clip_model


def extract_clip_feature_from_first_frame(
    frames_uint8: np.ndarray,
    clip_model,
    device: torch.device,
) -> np.ndarray:
    # CLIPModel.forward expects list of [C, T, H, W] tensors in [-1, 1].
    first = torch.from_numpy(frames_uint8[0]).permute(2, 0, 1).unsqueeze(1).contiguous().float()
    first = (first / 127.5) - 1.0
    first = first.to(device=device)
    with torch.inference_mode():
        feat = clip_model([first])[0]
    return feat.detach().to(dtype=torch.float16).cpu().numpy()


def load_wan_text_modules(
    text_encoder_ckpt: Path,
    tokenizer_name_or_path: str,
    text_encoder_kwargs: dict,
    device: torch.device,
    dtype: torch.dtype,
):
    from videox_fun.models import WanT5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
    text_encoder = WanT5EncoderModel.from_pretrained(
        str(text_encoder_ckpt),
        additional_kwargs=text_encoder_kwargs,
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    )
    text_encoder = text_encoder.to(device=device, dtype=dtype)
    text_encoder.eval()
    return tokenizer, text_encoder


def extract_wan_text_feature(
    caption: str,
    tokenizer,
    text_encoder,
    text_length: int,
    device: torch.device,
    dtype: torch.dtype,
):
    text_inputs = tokenizer(
        [caption],
        padding="max_length",
        max_length=int(text_length),
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    attn_mask = text_inputs.attention_mask.to(device)
    with torch.inference_mode():
        hidden = text_encoder(input_ids, attention_mask=attn_mask)[0][0]  # [S, D]
    seq_len = int(attn_mask[0].sum().item())
    trimmed = hidden[:seq_len].to(dtype=torch.float16).cpu().numpy()
    return {
        "prompt_embeds": trimmed,  # [L, D], L=seq_len
        "input_ids": text_inputs.input_ids[0].cpu().numpy().astype(np.int32),
        "attention_mask": text_inputs.attention_mask[0].cpu().numpy().astype(np.uint8),
        "seq_len": np.array(seq_len, dtype=np.int32),
    }


def in_my_shard(video_name: str, num_shards: int, shard_id: int) -> bool:
    if num_shards <= 1:
        return True
    bucket = int(hashlib.sha1(video_name.encode("utf-8")).hexdigest(), 16) % num_shards
    return bucket == shard_id


def iter_csv_videos(csv_path: Path):
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            video_name = row.get("video", "").strip()
            if not video_name.endswith(".mp4"):
                continue
            caption = str(row.get("caption", ""))
            seconds_raw = row.get("seconds", "")
            try:
                seconds = float(seconds_raw) if seconds_raw not in (None, "") else None
            except Exception:
                seconds = None
            yield row_idx, video_name, caption, seconds


def estimate_eta(elapsed_sec: float, done_count: int, total_count: int) -> str:
    if done_count <= 0 or total_count <= 0:
        return "unknown"
    rate = done_count / max(elapsed_sec, 1e-6)
    if rate <= 0:
        return "unknown"
    remaining = max(total_count - done_count, 0)
    eta_sec = remaining / rate
    if eta_sec < 60:
        return f"{eta_sec:.1f}s"
    if eta_sec < 3600:
        return f"{eta_sec/60:.1f}m"
    return f"{eta_sec/3600:.2f}h"


def main():
    parser = argparse.ArgumentParser(description="OpenVid preprocess Stage1+Stage2 (shardable, resumable)")
    parser.add_argument("--openvid_csv", type=str, required=True)
    parser.add_argument("--openvid_video_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=-1, help="If >0, process first N samples in this shard.")
    parser.add_argument("--out_root", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--grid_size", type=int, default=50)
    parser.add_argument("--canonical_num_frames", type=int, default=121)
    parser.add_argument("--cotracker_vis", action="store_true")
    parser.add_argument("--encode_decode", action="store_true", default=True)
    parser.add_argument("--vae_pth", type=str, required=True)
    parser.add_argument("--clip_pth", type=str, default=None, help="Path to Wan CLIP image encoder checkpoint.")
    parser.add_argument(
        "--wan_config_path",
        type=str,
        default="/data/project-vilab/jaeseok/VideoX-Fun/config/wan2.1/wan_civitai.yaml",
        help="Wan config path used to resolve text encoder/tokenizer settings.",
    )
    parser.add_argument("--vae_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])
    parser.add_argument("--save_text_features", action="store_true", help="Save Wan text-encoder output feature per sample.")
    parser.add_argument("--save_mp4_artifacts", action="store_true", help="Save stage2 final/decoded mp4 files.")
    parser.add_argument("--save_overlay_vis", action="store_true", help="Save tracks overlay mp4 on decoded video.")
    parser.add_argument("--keep_canonical_video", action="store_true", help="Keep stage1 canonical mp4 instead of deleting it.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--videox_fun_root",
        type=str,
        default="/data/project-vilab/jaeseok/VideoX-Fun",
        help="Path to VideoX-Fun repo root that contains `videox_fun` package.",
    )
    parser.add_argument("--num_shards", type=int, default=1, help="Total shard workers.")
    parser.add_argument("--shard_id", type=int, default=0, help="Current shard index [0, num_shards).")
    parser.add_argument(
        "--min_duration_sec",
        type=float,
        default=0.0,
        help="Skip samples with CSV `seconds` shorter than this threshold.",
    )
    parser.add_argument("--force", action="store_true", help="Recompute even if outputs already exist.")
    parser.add_argument(
        "--error_log_path",
        type=str,
        default=None,
        help="Optional JSONL path for per-sample failures (default: out_root/logs/errors_shard_XXXX.jsonl).",
    )
    args = parser.parse_args()

    cfg = StageCfg()
    cfg = StageCfg(
        canonical_fps=cfg.canonical_fps,
        canonical_hw=cfg.canonical_hw,
        canonical_num_frames=args.canonical_num_frames,
        grid_size=args.grid_size,
        grid_query_frame=cfg.grid_query_frame,
        stage2_fps=cfg.stage2_fps,
        stage2_num_frames=cfg.stage2_num_frames,
        stage2_crop_w=cfg.stage2_crop_w,
        stage2_crop_h=cfg.stage2_crop_h,
        stage2_out_w=cfg.stage2_out_w,
        stage2_out_h=cfg.stage2_out_h,
        canonical_crop_x0=cfg.canonical_crop_x0,
    )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    vae_dtype = torch.bfloat16 if args.vae_dtype == "bfloat16" else torch.float16

    openvid_csv = Path(args.openvid_csv)
    openvid_video_dir = Path(args.openvid_video_dir)
    videox_fun_root = Path(args.videox_fun_root).resolve()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    if args.error_log_path is None:
        error_log_path = logs_dir / f"errors_shard_{args.shard_id:04d}.jsonl"
    else:
        error_log_path = Path(args.error_log_path)
        error_log_path.parent.mkdir(parents=True, exist_ok=True)

    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("--shard_id must be in [0, num_shards)")
    if args.save_overlay_vis and (not args.save_mp4_artifacts):
        raise ValueError("--save_overlay_vis requires --save_mp4_artifacts")

    if not videox_fun_root.exists():
        raise FileNotFoundError(f"VideoX-Fun root does not exist: {videox_fun_root}")
    if not (videox_fun_root / "videox_fun").exists():
        raise FileNotFoundError(
            f"`videox_fun` package directory not found under: {videox_fun_root}"
        )
    # Ensure cross-repo import works when script is executed from co-tracker.
    videox_fun_root_str = str(videox_fun_root)
    if videox_fun_root_str not in sys.path:
        sys.path.insert(0, videox_fun_root_str)

    # 1) count shard-assigned samples once for ETA.
    total_assigned = 0
    for _, video_name, _, seconds in iter_csv_videos(openvid_csv):
        if in_my_shard(video_name, args.num_shards, args.shard_id):
            if (seconds is not None) and (seconds < args.min_duration_sec):
                continue
            total_assigned += 1
    if args.num_samples > 0:
        total_assigned = min(total_assigned, args.num_samples)
    print(
        f"[init] shard={args.shard_id}/{args.num_shards} assigned_samples={total_assigned} "
        f"min_duration_sec={args.min_duration_sec:.2f} "
        f"force={args.force} error_log={error_log_path}"
    )

    # 2) load CoTracker model once
    cotracker = load_cotracker_offline_model(device=device)

    # 3) load VAE once
    vae_pth = Path(args.vae_pth)
    vae = load_wan2_1_vae(
        vae_pth=vae_pth,
        device=device,
        dtype=vae_dtype,
    )
    if args.clip_pth is None:
        clip_pth = vae_pth.parent / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
    else:
        clip_pth = Path(args.clip_pth)
    if not clip_pth.exists():
        raise FileNotFoundError(f"CLIP checkpoint not found: {clip_pth}")
    clip_model = load_wan_clip_model(
        clip_pth=clip_pth,
        device=device,
        dtype=vae_dtype,
    )
    tokenizer = None
    text_encoder = None
    text_length = None
    if args.save_text_features:
        wan_cfg = OmegaConf.load(args.wan_config_path)
        text_kwargs = OmegaConf.to_container(wan_cfg["text_encoder_kwargs"])
        assert isinstance(text_kwargs, dict)
        tokenizer_name = str(text_kwargs.get("tokenizer_subpath", "google/umt5-xxl"))
        text_encoder_subpath = str(text_kwargs.get("text_encoder_subpath", "models_t5_umt5-xxl-enc-bf16.pth"))
        text_encoder_ckpt = vae_pth.parent / text_encoder_subpath
        if not text_encoder_ckpt.exists():
            raise FileNotFoundError(f"Text encoder checkpoint not found: {text_encoder_ckpt}")
        text_length = int(text_kwargs.get("text_length", 512))
        tokenizer, text_encoder = load_wan_text_modules(
            text_encoder_ckpt=text_encoder_ckpt,
            tokenizer_name_or_path=tokenizer_name,
            text_encoder_kwargs=text_kwargs,
            device=device,
            dtype=vae_dtype,
        )

    target_canon_ar = cfg.canonical_hw[1] / cfg.canonical_hw[0]  # 1280/720

    canon_need_seconds = cfg.canonical_num_frames / cfg.canonical_fps
    start_time = time.time()
    processed = 0
    succeeded = 0
    skipped_existing = 0
    skipped_short = 0
    failed = 0

    for _, video_name, caption, seconds in iter_csv_videos(openvid_csv):
        if not in_my_shard(video_name, args.num_shards, args.shard_id):
            continue
        if (seconds is not None) and (seconds < args.min_duration_sec):
            skipped_short += 1
            continue
        if args.num_samples > 0 and processed >= args.num_samples:
            break

        processed += 1
        sample_id = Path(video_name).stem
        elapsed = time.time() - start_time
        eta = estimate_eta(elapsed_sec=elapsed, done_count=processed - 1, total_count=total_assigned)
        print(
            f"[{processed}/{total_assigned}] sample={sample_id} "
            f"elapsed={elapsed/60:.1f}m eta={eta} "
            f"ok={succeeded} skip={skipped_existing} short={skipped_short} fail={failed}"
        )

        video_path = openvid_video_dir / video_name
        if not video_path.exists():
            failed += 1
            with open(error_log_path, "a", encoding="utf-8") as ef:
                ef.write(json.dumps({
                    "sample_id": sample_id,
                    "video_name": video_name,
                    "error_type": "FileNotFoundError",
                    "error": f"Input video missing: {video_path}",
                }, ensure_ascii=True) + "\n")
            print(f"[skip-missing] {video_path}")
            continue

        sample_out = out_root / sample_id
        canonical_out = sample_out / "canonical_1280x720_fps24"
        processed_out = sample_out / "processed_832x480_fps16"
        canonical_out.mkdir(parents=True, exist_ok=True)
        processed_out.mkdir(parents=True, exist_ok=True)

        canonical_mp4 = canonical_out / "canonical_1280x720_24fps.mp4"
        tracks_npz = canonical_out / f"cotracker_tracks_grid{cfg.grid_size}.npz"
        vis_tracks_path = canonical_out / "vis_cotracker.mp4"

        final_mp4 = processed_out / "final_832x480_16fps_81f.mp4"
        decoded_mp4 = processed_out / "decoded_from_vae_832x480_16fps_81f.mp4"
        latents_path = processed_out / "vae_latents.pt"
        transformed_tracks_npz = processed_out / f"transformed_tracks_grid{cfg.grid_size}_survived.npz"
        first_frame_png = processed_out / "first_frame.png"
        first_frame_clip_npz = processed_out / "first_frame_clip_feature.npz"
        text_feature_npz = processed_out / "text_feature_wan_t5.npz"
        overlay_mp4 = processed_out / "vis_tracks_on_decoded.mp4"

        try:
            is_done = (
                tracks_npz.exists()
                and latents_path.exists()
                and transformed_tracks_npz.exists()
                and first_frame_png.exists()
                and first_frame_clip_npz.exists()
            )
            if args.save_text_features:
                is_done = is_done and text_feature_npz.exists()
            if args.save_mp4_artifacts:
                is_done = is_done and final_mp4.exists() and decoded_mp4.exists()
            if args.save_overlay_vis:
                is_done = is_done and overlay_mp4.exists()
            if is_done and (not args.force):
                skipped_existing += 1
                print(f"[skip-existing] {sample_id}")
                continue

            frames_canon = None
            if args.force or (not canonical_mp4.exists()):
                src_fps = get_fps_mp4(video_path, fps_fallback=cfg.canonical_fps)
                src_frames_cap = int(np.ceil((canon_need_seconds + 0.25) * src_fps)) + 5
                frames_src, src_fps2 = read_frames_mp4(video_path, max_frames=max(src_frames_cap, 32))

                frames_canon = resample_frames_nearest(
                    frames_src,
                    source_fps=float(src_fps2),
                    target_fps=cfg.canonical_fps,
                    target_num_frames=cfg.canonical_num_frames,
                )
                frames_canon = center_crop_to_aspect(frames_canon, target_ar=target_canon_ar)
                frames_canon = resize_frames(frames_canon, out_h=cfg.canonical_hw[0], out_w=cfg.canonical_hw[1])
                save_video_mp4(frames_canon, canonical_mp4, fps=cfg.canonical_fps)

            if frames_canon is None:
                frames_canon, _ = read_frames_mp4(canonical_mp4, max_frames=cfg.canonical_num_frames)

            if args.force or (not tracks_npz.exists()):
                video_tensor = torch.from_numpy(frames_canon).permute(0, 3, 1, 2)[None].float().to(device)
                with torch.inference_mode():
                    pred_tracks, pred_visibility = cotracker(
                        video_tensor,
                        grid_size=cfg.grid_size,
                        grid_query_frame=cfg.grid_query_frame,
                        backward_tracking=False,
                    )
                tracks_npz_tmp = tracks_npz.parent / f"{tracks_npz.stem}.tmp{tracks_npz.suffix}"
                np.savez_compressed(
                    str(tracks_npz_tmp),
                    tracks=pred_tracks.detach().cpu().numpy(),
                    visibility=pred_visibility.detach().cpu().numpy(),
                )
                os.replace(tracks_npz_tmp, tracks_npz)

                if args.cotracker_vis:
                    vis = Visualizer(
                        save_dir=str(canonical_out),
                        pad_value=120,
                        linewidth=3,
                        fps=cfg.canonical_fps,
                        show_first_frame=0,
                    )
                    vis.visualize(
                        video=video_tensor.detach().cpu(),
                        tracks=pred_tracks.detach().cpu(),
                        visibility=pred_visibility.detach().cpu(),
                        filename=vis_tracks_path.stem,
                        query_frame=0,
                        save_video=True,
                    )

            tracks_full, visibility_full = extract_tracks_and_visibility(tracks_npz)
            if tracks_full.ndim != 4:
                raise ValueError(f"Unexpected tracks shape: {tracks_full.shape}")
            tracks_canon = tracks_full[0]

            if args.force or (not transformed_tracks_npz.exists()):
                tracks_stage2, visibility_stage2, survived_idx = transform_tracks_canon_to_stage2(
                    tracks_canon=tracks_canon,
                    visibility=visibility_full,
                    stage2_num_frames=cfg.stage2_num_frames,
                    canon_fps=cfg.canonical_fps,
                    stage2_fps=cfg.stage2_fps,
                    cfg=cfg,
                )
                np.savez_compressed(
                    str(transformed_tracks_npz),
                    tracks_compressed=tracks_stage2,
                    visibility_compressed=visibility_stage2,
                    valid_idx=survived_idx,
                )

            if (
                args.force
                or (not latents_path.exists())
                or (not first_frame_png.exists())
                or (not first_frame_clip_npz.exists())
                or (args.save_text_features and (not text_feature_npz.exists()))
                or (args.save_mp4_artifacts and ((not final_mp4.exists()) or (not decoded_mp4.exists())))
            ):
                frames_16 = resample_frames_nearest(
                    frames_canon,
                    source_fps=cfg.canonical_fps,
                    target_fps=cfg.stage2_fps,
                    target_num_frames=cfg.stage2_num_frames,
                )
                x0 = cfg.canonical_crop_x0
                frames_crop = frames_16[:, :, x0 : x0 + cfg.stage2_crop_w, :]
                frames_final = resize_frames(frames_crop, out_h=cfg.stage2_out_h, out_w=cfg.stage2_out_w)
                if args.save_mp4_artifacts:
                    save_video_mp4(frames_final, final_mp4, fps=cfg.stage2_fps)

                imageio.imwrite(str(first_frame_png), frames_final[0])
                clip_feat = extract_clip_feature_from_first_frame(
                    frames_uint8=frames_final,
                    clip_model=clip_model,
                    device=device,
                )
                np.savez_compressed(str(first_frame_clip_npz), clip_feature=clip_feat)
                if args.save_text_features:
                    assert tokenizer is not None and text_encoder is not None and text_length is not None
                    text_feat = extract_wan_text_feature(
                        caption=caption,
                        tokenizer=tokenizer,
                        text_encoder=text_encoder,
                        text_length=text_length,
                        device=device,
                        dtype=vae_dtype,
                    )
                    np.savez_compressed(
                        str(text_feature_npz),
                        prompt_embeds=text_feat["prompt_embeds"],
                        input_ids=text_feat["input_ids"],
                        attention_mask=text_feat["attention_mask"],
                        seq_len=text_feat["seq_len"],
                        caption=np.array(caption),
                    )

                if args.encode_decode:
                    vae_latents, decoded_frames_uint8 = encode_decode_with_vae(
                        frames_uint8=frames_final,
                        vae=vae,
                        device=device,
                        dtype=vae_dtype,
                    )
                    torch.save(vae_latents, latents_path)
                    if args.save_mp4_artifacts:
                        save_video_mp4(decoded_frames_uint8, decoded_mp4, fps=cfg.stage2_fps)

            if args.save_overlay_vis and (args.force or (not overlay_mp4.exists())):
                tdata = np.load(str(transformed_tracks_npz))
                tracks_stage2 = tdata["tracks_compressed"]
                visibility_stage2 = tdata["visibility_compressed"]

                if not decoded_mp4.exists():
                    raise FileNotFoundError(f"Decoded mp4 missing before overlay: {decoded_mp4}")
                decoded_frames, _ = read_frames_mp4(decoded_mp4, max_frames=cfg.stage2_num_frames)
                video_tensor = torch.from_numpy(decoded_frames).permute(0, 3, 1, 2)[None].float().to("cpu")
                tracks_tensor = torch.from_numpy(tracks_stage2).float()[None]
                vis_tensor = torch.from_numpy(visibility_stage2).float()[None]
                vis = Visualizer(
                    save_dir=str(processed_out),
                    pad_value=120,
                    linewidth=3,
                    fps=cfg.stage2_fps,
                    show_first_frame=0,
                )
                vis.visualize(
                    video=video_tensor,
                    tracks=tracks_tensor,
                    visibility=vis_tensor,
                    filename=overlay_mp4.stem,
                    query_frame=0,
                    save_video=True,
                )

            if (not args.keep_canonical_video) and canonical_mp4.exists():
                try:
                    os.remove(canonical_mp4)
                except Exception:
                    pass

            succeeded += 1
            print(f"[done] {sample_id} -> {sample_out}")
        except Exception as exc:
            failed += 1
            with open(error_log_path, "a", encoding="utf-8") as ef:
                ef.write(json.dumps({
                    "sample_id": sample_id,
                    "video_name": video_name,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }, ensure_ascii=True) + "\n")
            print(f"[skip-error] {sample_id}: {type(exc).__name__}: {exc}")
            continue

    total_elapsed = time.time() - start_time
    print(
        f"[summary] shard={args.shard_id}/{args.num_shards} processed={processed} "
        f"ok={succeeded} skip_existing={skipped_existing} skipped_short={skipped_short} failed={failed} "
        f"elapsed={total_elapsed/60:.2f}m"
    )


if __name__ == "__main__":
    main()

