import argparse
import html
import os
from pathlib import Path


DEFAULT_VIDEOS_ROOT = "/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/outputs/videos"
DEFAULT_OUTPUT_HTML = "/data/shared-vilab/datasets/Wan2.2-Syn-121x704x1280_32k/outputs/videos_gallery.html"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an HTML gallery for generated mp4 videos.")
    parser.add_argument("--videos_root", type=str, default=DEFAULT_VIDEOS_ROOT)
    parser.add_argument("--output_html", type=str, default=DEFAULT_OUTPUT_HTML)
    parser.add_argument("--limit", type=int, default=500, help="Max number of videos to include.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    videos_root = Path(args.videos_root)
    output_html = Path(args.output_html)

    if not videos_root.exists():
        raise FileNotFoundError(f"videos_root does not exist: {videos_root}")

    all_videos = sorted(videos_root.rglob("*.mp4"))
    videos = all_videos[: max(0, args.limit)]

    cards = []
    for idx, video_path in enumerate(videos, start=1):
        rel = video_path.relative_to(videos_root)
        title = html.escape(str(rel))
        video_src = html.escape(os.path.relpath(video_path, output_html.parent))
        cards.append(
            f"""
            <article class="card">
              <div class="meta">
                <span class="idx">#{idx}</span>
                <span class="name">{title}</span>
              </div>
              <video controls preload="metadata" src="{video_src}"></video>
            </article>
            """
        )

    output_html.parent.mkdir(parents=True, exist_ok=True)
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Wan Outputs Video Gallery</title>
  <style>
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0f1115;
      color: #f2f4f8;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 10;
      background: rgba(15, 17, 21, 0.95);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid #2a2f3a;
      padding: 12px 18px;
    }}
    .stats {{
      font-size: 14px;
      color: #c6cfdb;
      margin-top: 4px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
      gap: 14px;
      padding: 14px;
    }}
    .card {{
      border: 1px solid #2a2f3a;
      border-radius: 10px;
      overflow: hidden;
      background: #171b24;
    }}
    .meta {{
      display: flex;
      gap: 10px;
      align-items: center;
      padding: 8px 10px;
      font-size: 12px;
      border-bottom: 1px solid #2a2f3a;
      color: #c9d3e1;
      line-height: 1.3;
    }}
    .idx {{
      color: #8fb5ff;
      min-width: 40px;
    }}
    .name {{
      word-break: break-all;
    }}
    video {{
      width: 100%;
      display: block;
      background: #000;
    }}
  </style>
</head>
<body>
  <header>
    <h2 style="margin:0;">Wan Outputs Video Gallery</h2>
    <div class="stats">
      videos_root: {html.escape(str(videos_root))}<br/>
      shown: {len(videos)} / total: {len(all_videos)}
    </div>
  </header>
  <main class="grid">
    {"".join(cards) if cards else "<p style='padding:10px;'>No videos found.</p>"}
  </main>
</body>
</html>
"""
    output_html.write_text(html_doc, encoding="utf-8")
    print(f"written: {output_html}")
    print(f"videos shown: {len(videos)} / total: {len(all_videos)}")


if __name__ == "__main__":
    main()
