import argparse
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_OUTPUT_ROOT = "/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge parquet manifest parts into single files.")
    parser.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--force", action="store_true", help="Overwrite existing merged manifests.")
    return parser.parse_args()


def status_priority(status: Any) -> int:
    s = str(status).lower()
    if s == "done":
        return 2
    if s == "failed":
        return 1
    return 0


def merge_one(parts_dir: Path, merged_out: Path) -> None:
    part_files = sorted(parts_dir.glob("*.parquet"))
    if not part_files:
        print(f"[skip] no parts found: {parts_dir}")
        return

    merged_by_sample: dict[str, dict[str, Any]] = {}
    for part in part_files:
        try:
            table = pq.read_table(part)
        except Exception as exc:
            print(f"[warn] failed to read part {part}: {exc}")
            continue
        for row in table.to_pylist():
            sample_id = str(row.get("sample_id", ""))
            if not sample_id:
                continue
            prev = merged_by_sample.get(sample_id)
            if prev is None:
                merged_by_sample[sample_id] = row
                continue
            if status_priority(row.get("status")) >= status_priority(prev.get("status")):
                merged_by_sample[sample_id] = row

    if not merged_by_sample:
        print(f"[skip] no valid rows found in: {parts_dir}")
        return

    rows = sorted(merged_by_sample.values(), key=lambda x: str(x.get("sample_id", "")))
    table = pa.Table.from_pylist(rows)

    merged_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = merged_out.with_suffix(merged_out.suffix + ".tmp")
    pq.write_table(table, tmp_out)
    os.replace(tmp_out, merged_out)
    print(f"[done] merged {len(rows)} rows -> {merged_out}")


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    manifests_dir = output_root / "manifests"

    decode_parts_dir = manifests_dir / "decode_manifest_parts"
    tracks_parts_dir = manifests_dir / "tracks_manifest_parts"
    decode_out = manifests_dir / "decode_manifest.parquet"
    tracks_out = manifests_dir / "tracks_manifest.parquet"

    if decode_out.exists() and (not args.force):
        print(f"[info] keeping existing merged decode manifest: {decode_out}")
    else:
        merge_one(parts_dir=decode_parts_dir, merged_out=decode_out)

    if tracks_out.exists() and (not args.force):
        print(f"[info] keeping existing merged tracks manifest: {tracks_out}")
    else:
        merge_one(parts_dir=tracks_parts_dir, merged_out=tracks_out)


if __name__ == "__main__":
    main()
