import argparse
import html
import os
from pathlib import Path
from typing import Any

import imageio
import numpy as np
import torch
from diffusers import AutoencoderKLWan

from run_wan_parquet_pipeline import (
    _resolve_scaling_shift,
    apply_latent_transform,
    dtype_from_str,
    iter_parquet_rows,
    stable_sample_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build visual-only HTML comparison for Wan decode + mp4 encoding settings."
    )
    parser.add_argument(
        "--input_root",
        type=str,
        default="/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/train",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="/data/project-vilab/jaeseok/co-tracker/output_compare",
    )
    parser.add_argument(
        "--vae_model_path",
        type=str,
        default="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    )
    parser.add_argument("--decode_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--fps_fallback", type=float, default=24.0)
    parser.add_argument("--codecs", type=str, default="libx264,libx264rgb")
    parser.add_argument("--crfs", type=str, default="0,10,14,17")
    parser.add_argument("--pix_fmts", type=str, default="yuv420p,yuv444p")
    parser.add_argument("--video_preset", type=str, default="slow")
    parser.add_argument("--html_name", type=str, default="compare_gallery.html")
    return parser.parse_args()


def torch_dtype_from_name(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def load_vae(model_path: str, device: torch.device, decode_dtype: torch.dtype) -> torch.nn.Module:
    try:
        vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae")
    except Exception:
        vae = AutoencoderKLWan.from_pretrained(model_path)
    return vae.to(device=device, dtype=decode_dtype).eval()


def decode_frames(
    row: dict[str, Any],
    vae: torch.nn.Module,
    device: torch.device,
    decode_dtype: torch.dtype,
    transform_mode: str,
) -> np.ndarray:
    latent = np.frombuffer(row["vae_latent_bytes"], dtype=dtype_from_str(str(row["vae_latent_dtype"])))
    latent = latent.reshape(row["vae_latent_shape"]).copy()
    latents = torch.from_numpy(latent).to(device=device, dtype=decode_dtype).unsqueeze(0)
    latents = apply_latent_transform(latents, vae, transform_mode=transform_mode)
    with torch.inference_mode():
        decoded = vae.decode(latents)
    decoded_video = decoded.sample if hasattr(decoded, "sample") else decoded
    decoded_video = (decoded_video / 2 + 0.5).clamp(0, 1)
    return (decoded_video[0].permute(1, 2, 3, 0).detach().float().cpu().numpy() * 255.0).astype(np.uint8)


def get_reference_first_frame(row: dict[str, Any]) -> np.ndarray:
    arr = np.frombuffer(row["pil_image_bytes"], dtype=np.dtype(str(row["pil_image_dtype"])))
    return arr.reshape(row["pil_image_shape"]).copy()


def choose_best_transform(
    row: dict[str, Any],
    vae: torch.nn.Module,
    device: torch.device,
    decode_dtype: torch.dtype,
) -> str:
    candidates = ["none"]
    cfg = getattr(vae, "config", None)
    scaling_factor, shift_factor = _resolve_scaling_shift(cfg) if cfg is not None else (None, None)
    if (scaling_factor is not None) or (shift_factor is not None):
        candidates.append("scaling_shift")
    if (cfg is not None) and (getattr(cfg, "latents_mean", None) is not None) and (getattr(cfg, "latents_std", None) is not None):
        candidates.append("mean_std")

    ref = get_reference_first_frame(row).astype(np.float32)
    best_mode = "none"
    best_mae = float("inf")
    for mode in candidates:
        try:
            frames = decode_frames(row=row, vae=vae, device=device, decode_dtype=decode_dtype, transform_mode=mode)
            mae = float(np.mean(np.abs(frames[0].astype(np.float32) - ref)))
            if mae < best_mae:
                best_mae = mae
                best_mode = mode
        except Exception:
            continue
    return best_mode


def write_video(path: Path, frames: np.ndarray, fps: float, codec: str, crf: int, pix_fmt: str, preset: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        path,
        fps=float(fps),
        codec=codec,
        format="FFMPEG",
        ffmpeg_params=["-crf", str(crf), "-preset", preset, "-pix_fmt", pix_fmt],
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def write_reference_image(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(path, image_rgb)


def build_html(
    html_path: Path,
    conditions: list[str],
    sample_cards: list[dict[str, Any]],
) -> None:
    headers = "".join(f"<th>{html.escape(cond)}</th>" for cond in conditions)
    rows = []
    for sample in sample_cards:
        cells = [
            (
                "<td>"
                f"<div class='cell-title'>ref: first frame</div>"
                f"<img src='{html.escape(sample['ref_rel'])}' loading='lazy' />"
                "</td>"
            )
        ]
        for cond in conditions:
            video_rel = sample["videos"].get(cond)
            if video_rel is None:
                cells.append("<td><div class='err'>failed</div></td>")
            else:
                cells.append(
                    "<td>"
                    f"<div class='cell-title'>{html.escape(cond)}</div>"
                    f"<video controls preload='metadata' src='{html.escape(video_rel)}'></video>"
                    "</td>"
                )
        rows.append(
            "<tr>"
            f"<th class='row-head'>sample={html.escape(sample['sample_id'])}<br/>latent_transform={html.escape(sample['latent_transform'])}</th>"
            + "".join(cells)
            + "</tr>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Wan Encoding Compare Gallery</title>
  <style>
    body {{ margin: 0; font-family: "Segoe UI", sans-serif; background: #0d1117; color: #e6edf3; }}
    .wrap {{ padding: 16px; }}
    h1 {{ margin: 0 0 8px 0; font-size: 20px; }}
    .meta {{ color: #9da7b3; margin-bottom: 16px; }}
    .table-wrap {{ overflow: auto; border: 1px solid #2a3440; border-radius: 8px; }}
    table {{ border-collapse: collapse; min-width: 1400px; width: max-content; }}
    th, td {{ border: 1px solid #2a3440; vertical-align: top; padding: 8px; background: #11161d; }}
    th {{ background: #1a212b; position: sticky; top: 0; z-index: 2; }}
    .row-head {{ min-width: 260px; position: sticky; left: 0; z-index: 1; background: #1a212b; text-align: left; }}
    td {{ width: 280px; }}
    img, video {{ width: 260px; display: block; border-radius: 6px; background: #000; }}
    .cell-title {{ font-size: 12px; color: #9fb0c2; margin-bottom: 6px; word-break: break-word; }}
    .err {{ color: #ff8a8a; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Wan Decode/Encoding Visual Compare</h1>
    <div class="meta">Each row is one sample. First content cell is parquet first frame reference, followed by encoded MP4 variants.</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="row-head">Sample</th>
            <th>Reference</th>
            {headers}
          </tr>
        </thead>
        <tbody>
          {"".join(rows)}
        </tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
    html_path.write_text(doc, encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device != "cuda" else ("cuda" if torch.cuda.is_available() else "cpu"))
    decode_dtype = torch_dtype_from_name(args.decode_dtype)
    vae = load_vae(args.vae_model_path, device=device, decode_dtype=decode_dtype)

    codecs = [c.strip() for c in args.codecs.split(",") if c.strip()]
    crfs = [int(v.strip()) for v in args.crfs.split(",") if v.strip()]
    pix_fmts = [p.strip() for p in args.pix_fmts.split(",") if p.strip()]
    conditions = [f"{codec} | {pix} | crf={crf}" for codec in codecs for pix in pix_fmts for crf in crfs]

    sample_cards: list[dict[str, Any]] = []
    for _, rel_path, row_idx, row in iter_parquet_rows(input_root):
        if row.get("pil_image_bytes") is None:
            continue
        sample_id = stable_sample_id(str(rel_path), row_idx, str(row.get("id", "")))
        latent_transform = choose_best_transform(
            row=row,
            vae=vae,
            device=device,
            decode_dtype=decode_dtype,
        )
        frames = decode_frames(
            row=row,
            vae=vae,
            device=device,
            decode_dtype=decode_dtype,
            transform_mode=latent_transform,
        )
        fps = float(row.get("fps") or args.fps_fallback)
        sample_dir = output_root / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        ref_path = sample_dir / "reference_first_frame.png"
        write_reference_image(ref_path, get_reference_first_frame(row))
        ref_rel = os.path.relpath(ref_path, output_root)

        card = {
            "sample_id": sample_id,
            "latent_transform": latent_transform,
            "ref_rel": ref_rel,
            "videos": {},
        }
        for codec in codecs:
            for pix_fmt in pix_fmts:
                for crf in crfs:
                    key = f"{codec} | {pix_fmt} | crf={crf}"
                    out_mp4 = sample_dir / f"{codec}_{pix_fmt}_crf{crf}.mp4"
                    try:
                        write_video(
                            out_mp4,
                            frames=frames,
                            fps=fps,
                            codec=codec,
                            crf=crf,
                            pix_fmt=pix_fmt,
                            preset=args.video_preset,
                        )
                        card["videos"][key] = os.path.relpath(out_mp4, output_root)
                    except Exception:
                        card["videos"][key] = None
        sample_cards.append(card)
        print(f"[done] sample={sample_id} latent_transform={latent_transform}")
        if len(sample_cards) >= max(1, args.num_samples):
            break

    html_path = output_root / args.html_name
    build_html(html_path=html_path, conditions=conditions, sample_cards=sample_cards)
    print(f"[written] {html_path}")


if __name__ == "__main__":
    main()
