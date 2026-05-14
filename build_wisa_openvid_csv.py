#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert WISA-80K JSON metadata to the OpenVid-style CSV expected by the preprocessing pipeline."
    )
    parser.add_argument("--wisa_json", type=str, required=True, help="Path to wisa-80k.json.")
    parser.add_argument(
        "--video_dir",
        type=str,
        required=True,
        help="Root directory containing WISA mp4 files. Nested directories are scanned.",
    )
    parser.add_argument("--out_csv", type=str, required=True, help="Output CSV path.")
    parser.add_argument("--video_key", type=str, default="video_name")
    parser.add_argument("--caption_key", type=str, default="captions")
    parser.add_argument("--duration_key", type=str, default="duration")
    parser.add_argument(
        "--missing_policy",
        choices=["skip", "keep", "error"],
        default="skip",
        help="How to handle JSON rows whose mp4 file is not found under video_dir.",
    )
    parser.add_argument(
        "--allow_duplicate_basenames",
        action="store_true",
        help="Deprecated; duplicate basenames are allowed by default for WISA-80K.",
    )
    parser.add_argument(
        "--strict_duplicate_basenames",
        action="store_true",
        help="Fail if repeated mp4 basenames are found in video_dir.",
    )
    parser.add_argument("--limit", type=int, default=-1, help="Write at most N rows after filtering.")
    return parser.parse_args()


def build_video_index(video_dir: Path, allow_duplicate_basenames: bool) -> dict[str, str]:
    index: dict[str, str] = {}
    duplicates: dict[str, list[str]] = {}

    for path in sorted(video_dir.rglob("*.mp4")):
        rel_path = path.relative_to(video_dir).as_posix()
        basename = path.name
        if basename in index:
            duplicates.setdefault(basename, [index[basename]]).append(rel_path)
            continue
        index[basename] = rel_path

    if duplicates:
        duplicate_files = sum(len(paths) - 1 for paths in duplicates.values())
        print(
            "[csv] warning: "
            f"found {len(duplicates)} duplicated mp4 basenames ({duplicate_files} extra files); "
            "using the first sorted path for each basename"
        )

    if duplicates and not allow_duplicate_basenames:
        preview = ", ".join(sorted(duplicates.keys())[:10])
        raise RuntimeError(
            f"Found duplicate mp4 basenames under {video_dir}. "
            f"Refusing to guess paths. Examples: {preview}"
        )

    return index


def normalize_caption(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(item) for item in value if item is not None)
    return str(value)


def normalize_duration(value) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return ""


def resolve_video_path(raw_video_name: str, video_dir: Path, video_index: dict[str, str]) -> str | None:
    if not raw_video_name:
        return None

    raw_path = Path(raw_video_name)
    if raw_path.is_absolute() and raw_path.exists():
        return raw_path.as_posix()

    direct_path = video_dir / raw_video_name
    if direct_path.exists():
        return Path(raw_video_name).as_posix()

    return video_index.get(raw_path.name)


def main() -> None:
    args = parse_args()

    wisa_json = Path(args.wisa_json)
    video_dir = Path(args.video_dir)
    out_csv = Path(args.out_csv)

    if not wisa_json.is_file():
        raise FileNotFoundError(f"WISA JSON not found: {wisa_json}")
    if not video_dir.is_dir():
        raise FileNotFoundError(f"WISA video_dir not found: {video_dir}")

    print(f"[csv] scanning mp4 files under {video_dir}")
    video_index = build_video_index(
        video_dir=video_dir,
        allow_duplicate_basenames=args.allow_duplicate_basenames or not args.strict_duplicate_basenames,
    )
    print(f"[csv] indexed {len(video_index)} mp4 files")

    print(f"[csv] loading {wisa_json}")
    with wisa_json.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise TypeError(f"Expected top-level JSON list, got {type(records).__name__}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    written = 0
    missing_video = 0
    missing_caption = 0
    missing_duration = 0
    fieldnames = [
        "video",
        "caption",
        "seconds",
        "source_video_name",
        "width",
        "height",
        "fps",
        "label",
    ]

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for item in records:
            total += 1
            if not isinstance(item, dict):
                continue

            raw_video_name = str(item.get(args.video_key, "") or "").strip()
            video = resolve_video_path(raw_video_name, video_dir=video_dir, video_index=video_index)
            if video is None:
                missing_video += 1
                if args.missing_policy == "error":
                    raise FileNotFoundError(f"Could not find video for JSON row: {raw_video_name}")
                if args.missing_policy == "skip":
                    continue
                video = raw_video_name

            caption = normalize_caption(item.get(args.caption_key))
            if not caption:
                missing_caption += 1

            seconds = normalize_duration(item.get(args.duration_key))
            if not seconds:
                missing_duration += 1

            writer.writerow(
                {
                    "video": video,
                    "caption": caption,
                    "seconds": seconds,
                    "source_video_name": raw_video_name,
                    "width": item.get("width", ""),
                    "height": item.get("height", ""),
                    "fps": item.get("fps", ""),
                    "label": item.get("label", ""),
                }
            )
            written += 1
            if args.limit > 0 and written >= args.limit:
                break

    if written == 0:
        raise RuntimeError(
            f"Wrote 0 rows to {out_csv}. Check --video_dir, --video_key, and --missing_policy."
        )

    print(f"[csv] wrote {written} rows -> {out_csv}")
    print(
        "[csv] stats "
        f"total_json={total} missing_video={missing_video} "
        f"missing_caption={missing_caption} missing_duration={missing_duration}"
    )


if __name__ == "__main__":
    main()
