"""The photos sent to the model: resized JPEGs, label text read by OCR and the cropped label."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image

IMAGE_SIDE = 800  # px: stored photos are ≤ 800 px, so they are sent as is; Ollama resizes them (~1,050 tokens each)
OCR_PHOTOS = 12  # the label (brand) is often beyond the photos sent to the model; local OCR is cheap


def encode(path: Path) -> str:
    """Photo (AVIF) → reduced base64 JPEG, for the model."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=85)
    return base64.b64encode(out.getvalue()).decode()


def labels(photos: list[Path]) -> tuple[str, Image.Image | None]:
    """Text read on the photos (labels: brand, "Made in", model code) and the cropped label: the text
    area of the photo where OCR reads the most letters. Empty outside macOS."""
    try:
        from flair.extract.ocr import label_crop, read_boxes
    except ImportError:
        return "", None
    seen: list[str] = []
    best: tuple[int, Path | None, list] = (0, None, [])
    for p in photos[:OCR_PHOTOS]:
        try:
            boxes = read_boxes(p)
        except Exception:
            continue
        t = " ".join(w for text, _ in boxes for w in text.split() if any(c.isalpha() for c in w))  # not digit sequences
        if t and t not in seen:
            seen.append(t)
        words = [(text, b) for text, b in boxes if sum(c.isalpha() for c in text) >= 3]  # a label, not a tape measure
        if (n := sum(sum(c.isalpha() for c in text) for text, _ in words)) > best[0]:
            best = (n, p, words)
    crop = None
    if best[1] is not None:
        try:
            crop = label_crop(best[1], best[2])
        except Exception:
            pass
    return " | ".join(seen), crop


def ocr_text(photos: list[Path]) -> str:
    return labels(photos)[0]
