import argparse
import json
from pathlib import Path

import lmdb
import numpy as np
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build training LMDB from reencoded Wan-Move outputs."
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Root produced by run_decoded_mp4_pipeline.py",
    )
    parser.add_argument(
        "--lmdb_path",
        type=str,
        required=True,
        help="Output LMDB directory path.",
    )
    parser.add_argument(
        "--map_size_gb",
        type=float,
        default=256.0,
        help="LMDB map size in GB.",
    )
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--flush_every", type=int, default=256)
    parser.add_argument(
        "--write_clip_fea_dim",
        type=int,
        default=0,
        help="If >0, write zero clip features with this dimension.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_done_rows(parts_dir: Path) -> dict[str, dict]:
    rows = {}
    for part in sorted(parts_dir.glob("*.parquet")):
        table = pq.read_table(part)
        for row in table.to_pylist():
            if row.get("status") == "done":
                rows[str(row["sample_id"])] = row
    return rows


def put_shape(txn: lmdb.Transaction, name: str, shape: tuple[int, ...]) -> None:
    shape_str = " ".join(str(int(v)) for v in shape)
    txn.put(f"{name}_shape".encode(), shape_str.encode())


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    lmdb_path = Path(args.lmdb_path)
    if not output_root.exists():
        raise FileNotFoundError(f"output_root does not exist: {output_root}")
    if lmdb_path.exists() and (not args.force):
        raise FileExistsError(f"lmdb_path already exists: {lmdb_path} (use --force)")

    reencode_parts = output_root / "manifests" / "reencode_manifest_parts"
    track_parts = output_root / "manifests" / "tracks_manifest_parts"
    reencode_rows = load_done_rows(reencode_parts)
    track_rows = load_done_rows(track_parts)

    sample_ids = sorted(set(reencode_rows.keys()) & set(track_rows.keys()))
    if args.max_samples > 0:
        sample_ids = sample_ids[: args.max_samples]
    if len(sample_ids) == 0:
        raise RuntimeError("No intersected done sample_ids found in reencode/tracks manifests.")

    if args.force and lmdb_path.exists():
        for p in lmdb_path.glob("*"):
            p.unlink()
        lmdb_path.rmdir()
    lmdb_path.mkdir(parents=True, exist_ok=False)

    map_size = int(args.map_size_gb * (1024**3))
    env = lmdb.open(
        str(lmdb_path),
        map_size=map_size,
        subdir=True,
        readonly=False,
        meminit=False,
        map_async=True,
        writemap=False,
    )

    first_latent_shape = None
    first_track_shape = None
    first_vis_shape = None
    first_clip_shape = None
    written = 0
    skipped = 0

    txn = env.begin(write=True)
    for i, sample_id in enumerate(sample_ids):
        re_row = reencode_rows[sample_id]
        tr_row = track_rows[sample_id]
        latent_path = Path(str(re_row["latent_path"]))
        track_path = Path(str(tr_row["track_path"]))
        if (not latent_path.exists()) or (not track_path.exists()):
            skipped += 1
            continue

        latent_npz = np.load(latent_path)
        latents = latent_npz["latents"]  # [C, T, H', W']
        if latents.ndim != 4:
            skipped += 1
            continue
        latents = np.transpose(latents, (1, 0, 2, 3)).astype(np.float16, copy=False)  # [T, C, H', W']

        track_npz = np.load(track_path)
        track = track_npz["tracks"]
        vis = track_npz["visibility"]
        if track.ndim == 4:
            track = track[0]
        if vis.ndim == 3:
            vis = vis[0]
        track = track.astype(np.float16, copy=False)  # [T, N, 2]
        vis = vis.astype(np.uint8, copy=False)  # [T, N]

        if (latents.shape[0] != track.shape[0]) or (latents.shape[0] != vis.shape[0]):
            skipped += 1
            continue

        if first_latent_shape is None:
            first_latent_shape = tuple(latents.shape)
            first_track_shape = tuple(track.shape)
            first_vis_shape = tuple(vis.shape)
            if args.write_clip_fea_dim > 0:
                first_clip_shape = (args.write_clip_fea_dim,)
            put_shape(txn, "latents", first_latent_shape)
            put_shape(txn, "track", first_track_shape)
            put_shape(txn, "track_visibility", first_vis_shape)
            if first_clip_shape is not None:
                put_shape(txn, "clip_fea", first_clip_shape)
        else:
            if (
                tuple(latents.shape) != first_latent_shape
                or tuple(track.shape) != first_track_shape
                or tuple(vis.shape) != first_vis_shape
            ):
                skipped += 1
                continue

        prompt = str(re_row.get("caption", ""))
        txn.put(f"latents_{written}_data".encode(), latents.tobytes())
        txn.put(f"track_{written}_data".encode(), track.tobytes())
        txn.put(f"track_visibility_{written}_data".encode(), vis.tobytes())
        txn.put(f"prompts_{written}_data".encode(), prompt.encode("utf-8"))
        txn.put(f"sample_id_{written}_data".encode(), sample_id.encode("utf-8"))

        if args.write_clip_fea_dim > 0:
            clip_fea = np.zeros((args.write_clip_fea_dim,), dtype=np.float16)
            txn.put(f"clip_fea_{written}_data".encode(), clip_fea.tobytes())

        written += 1
        if (i + 1) % args.flush_every == 0:
            txn.commit()
            txn = env.begin(write=True)
            print(f"[lmdb] processed={i+1}/{len(sample_ids)} written={written} skipped={skipped}")

    txn.put(b"num_samples", str(written).encode())
    txn.put(b"schema_version", b"wan_move_reencode_track_v1")
    meta = {
        "output_root": str(output_root),
        "num_samples_written": written,
        "num_samples_skipped": skipped,
        "write_clip_fea_dim": int(args.write_clip_fea_dim),
    }
    txn.put(b"build_meta_json", json.dumps(meta).encode("utf-8"))
    txn.commit()
    env.sync()
    env.close()

    print(f"[done] lmdb_path={lmdb_path}")
    print(f"[done] written={written} skipped={skipped}")


if __name__ == "__main__":
    main()
