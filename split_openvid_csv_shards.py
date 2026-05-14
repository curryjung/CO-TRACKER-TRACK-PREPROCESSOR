#!/usr/bin/env python3
import argparse
import csv
import hashlib
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split OpenVid CSV into deterministic shard CSV files."
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        required=True,
        help="Source OpenVid CSV path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to write shard CSV files.",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        required=True,
        help="Total shard count.",
    )
    parser.add_argument(
        "--min_duration_sec",
        type=float,
        default=0.0,
        help="Drop rows with seconds < threshold.",
    )
    return parser.parse_args()


def shard_of_video(video_name: str, num_shards: int) -> int:
    return int(hashlib.sha1(video_name.encode("utf-8")).hexdigest(), 16) % num_shards


def main() -> None:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")

    input_csv = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with input_csv.open("r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise RuntimeError(f"CSV header missing: {input_csv}")

        writers = []
        files = []
        for shard_id in range(args.num_shards):
            out_path = output_dir / f"openvid_shard_{shard_id:04d}_of_{args.num_shards:04d}.csv"
            f = out_path.open("w", encoding="utf-8", newline="")
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            files.append(f)
            writers.append(w)

        total_rows = 0
        kept_rows = 0
        dropped_short = 0
        dropped_invalid = 0
        per_shard = [0 for _ in range(args.num_shards)]

        try:
            for row in reader:
                video_name = (row.get("video") or "").strip()
                if not video_name.endswith(".mp4"):
                    continue

                total_rows += 1
                seconds_raw = row.get("seconds", "")
                try:
                    seconds = float(seconds_raw)
                except Exception:
                    dropped_invalid += 1
                    continue

                if seconds < args.min_duration_sec:
                    dropped_short += 1
                    continue

                shard_id = shard_of_video(video_name, args.num_shards)
                writers[shard_id].writerow(row)
                kept_rows += 1
                per_shard[shard_id] += 1
        finally:
            for f in files:
                f.close()

    print(f"input_csv={input_csv}")
    print(f"output_dir={output_dir}")
    print(f"num_shards={args.num_shards}")
    print(f"min_duration_sec={args.min_duration_sec}")
    print(f"total_rows={total_rows}")
    print(f"kept_rows={kept_rows}")
    print(f"dropped_short={dropped_short}")
    print(f"dropped_invalid_seconds={dropped_invalid}")
    print("per_shard_counts:")
    for shard_id, count in enumerate(per_shard):
        print(f"  shard_{shard_id:04d}: {count}")


if __name__ == "__main__":
    main()
