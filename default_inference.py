import argparse
from pathlib import Path

import numpy as np
import torch

from cotracker.utils.visualizer import Visualizer, read_video_from_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CoTracker3 on a local video and save tracks.")
    parser.add_argument("--video_path", type=str, required=True, help="Input video path.")
    parser.add_argument("--output_npz", type=str, required=True, help="Path to save .npz tracking output.")
    parser.add_argument(
        "--mode",
        type=str,
        default="offline",
        choices=["offline", "online"],
        help="CoTracker mode. offline is preferred for short clips.",
    )
    parser.add_argument("--grid_size", type=int, default=10, help="Grid size for query points.")
    parser.add_argument("--grid_query_frame", type=int, default=0, help="Frame index to seed the grid.")
    parser.add_argument("--backward_tracking", action="store_true", help="Track in both directions.")
    parser.add_argument("--save_vis", action="store_true", help="Save a visualization video with tracks overlay.")
    parser.add_argument("--vis_dir", type=str, default="./saved_videos", help="Directory for visualization video.")
    parser.add_argument("--vis_fps", type=int, default=24, help="FPS for visualization video.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    return parser.parse_args()


def load_model(mode: str, device: torch.device) -> torch.nn.Module:
    hub_name = "cotracker3_offline" if mode == "offline" else "cotracker3_online"
    model = torch.hub.load("facebookresearch/co-tracker", hub_name).to(device)
    model.eval()
    return model


def run_tracking(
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
    model = load_model(mode=mode, device=device)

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


def main() -> None:
    args = parse_args()
    video_path = Path(args.video_path)
    output_npz = Path(args.output_npz)
    vis_dir = Path(args.vis_dir)

    if not video_path.exists():
        raise FileNotFoundError(f"Input video does not exist: {video_path}")

    if output_npz.exists() and not args.force:
        print(f"[skip] tracking output already exists: {output_npz}")
        return

    tracks_shape, visibility_shape = run_tracking(
        video_path=video_path,
        output_npz=output_npz,
        mode=args.mode,
        grid_size=args.grid_size,
        grid_query_frame=args.grid_query_frame,
        backward_tracking=args.backward_tracking,
        save_vis=args.save_vis,
        vis_dir=vis_dir,
        vis_fps=args.vis_fps,
    )
    print(f"tracks shape: {tracks_shape}")
    print(f"visibility shape: {visibility_shape}")
    print(f"saved: {output_npz}")


if __name__ == "__main__":
    main()