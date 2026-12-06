"""OCR of photos (macOS native engine, Apple Vision) with SQLite cache.

Serves stage 1: sewn-in labels become text that the rules
read ("Made in England", model codes). A photo is read only once.

    uv run flair ocr --db data/vinted.sqlite --ids data/eval/dev_v1.jsonl data/eval/eval_v1.jsonl
"""

import argparse
import json
import logging
import time
from pathlib import Path

from PIL import Image

from flair.config import Paths
from flair.ingest import store

log = logging.getLogger(__name__)
MIN_CONFIDENCE = 0.3


def read_boxes(path: Path, level: str = "accurate") -> list[tuple[str, tuple[float, float, float, float]]]:
    """Text read and its box (x, y, width, height, as fractions, origin at the bottom left)."""
    from ocrmac.ocrmac import text_from_image  # macOS only

    with Image.open(path) as im:
        boxes = text_from_image(im.convert("RGB"), recognition_level=level)
    return [(text, box) for text, conf, box in boxes if conf >= MIN_CONFIDENCE]


def read_text(path: Path, level: str = "accurate") -> str:
    return " ".join(text for text, _ in read_boxes(path, level))


def label_crop(path: Path, boxes: list[tuple[str, tuple[float, float, float, float]]]) -> Image.Image:
    """The text area of the photo (the label), with a margin: read up close, the brand reads better than on a
    reduced whole photo."""
    with Image.open(path) as im:
        im = im.convert("RGB")
    w, h = im.size
    x0 = min(b[0] for _, b in boxes)
    x1 = max(b[0] + b[2] for _, b in boxes)
    y0 = min(1 - b[1] - b[3] for _, b in boxes)
    y1 = max(1 - b[1] for _, b in boxes)
    mx, my = max(0.1, (x1 - x0) * 0.5), max(0.1, (y1 - y0) * 0.5)
    return im.crop(
        (int(max(0, x0 - mx) * w), int(max(0, y0 - my) * h), int(min(1, x1 + mx) * w), int(min(1, y1 + my) * h))
    )


def run(conn, source: str, images_dir: Path, listing_ids: list[int], level: str = "accurate") -> dict[str, float]:
    """Reads the text on the downloaded photos of these listings not read yet (Apple Vision) and stores it;
    returns counts and speed."""
    todo = store.pending_ocr(conn, source, listing_ids)
    t0, with_text = time.monotonic(), 0
    for i, (listing_id, position, path) in enumerate(todo, 1):
        start = time.monotonic()
        text = read_text(images_dir / path, level)
        store.record_ocr(conn, source, listing_id, position, level, text, int((time.monotonic() - start) * 1000))
        with_text += bool(text)
        if i % 100 == 0:
            log.info("%d/%d photos", i, len(todo))
    elapsed = time.monotonic() - t0
    return {
        "photos": len(todo),
        "with_text": with_text,
        "seconds": round(elapsed, 1),
        "s_per_photo": round(elapsed / len(todo), 3) if todo else 0.0,
    }


def ids_from_jsonl(paths: list[Path]) -> list[int]:
    return [json.loads(line)["listing_id"] for p in paths for line in p.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--images", type=Path, default=None, help="images folder (default: <db>/../images)")
    ap.add_argument("--ids", type=Path, nargs="+", required=True, help="JSONL files with listing_id")
    ap.add_argument("--source", default="vinted")
    ap.add_argument("--level", choices=("accurate", "fast"), default="accurate")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stats = run(
        store.connect(args.db), args.source, args.images or Paths(args.db).images, ids_from_jsonl(args.ids), args.level
    )
    print(json.dumps(stats))
