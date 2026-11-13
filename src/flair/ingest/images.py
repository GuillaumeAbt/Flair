"""Re-encoding of photos for local storage.

AVIF q45: ~23% of the size of the served webp (600×800), with no visible loss on
labels. zip/tar.gz gain nothing on already-compressed images.
"""

from __future__ import annotations

import io

from PIL import Image

AVIF_QUALITY = 45
AVIF_SPEED = 8  # ~30 ms/photo


def to_avif(data: bytes, quality: int = AVIF_QUALITY) -> bytes:
    with Image.open(io.BytesIO(data)) as im:
        out = io.BytesIO()
        im.convert("RGB").save(out, "AVIF", quality=quality, speed=AVIF_SPEED)
    return out.getvalue()
