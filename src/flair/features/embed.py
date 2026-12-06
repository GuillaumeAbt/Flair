"""Stage 2: photo encoding by a frozen image model, with SQLite cache.

Each photo becomes a normalized vector, computed once and stored
(float16) in a database separate from collection. A listing is represented
by the mean of its photos. The vectors feed the stage 2 classification
heads and the visual kNN of the price model.

    uv run flair embed --db data/vinted.sqlite --model siglip2
"""

import argparse
import json
import logging
import sqlite3
import time
from collections import deque
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from flair.config import Paths
from flair.ingest import store

log = logging.getLogger(__name__)
PREFETCH = 4  # batches decoded in advance

MODELS = {
    "siglip2": "google/siglip2-base-patch16-224",  # image + text: heads and zero-shot
    "dinov2": "facebook/dinov2-base",  # purely visual: ablation
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS photo_embedding (
    source      TEXT NOT NULL,
    listing_id  INTEGER NOT NULL,
    position    INTEGER NOT NULL,
    model       TEXT NOT NULL,
    vec         BLOB NOT NULL,     -- float16, norme 1
    PRIMARY KEY (source, listing_id, position, model)
);
"""


class Encoder(Protocol):
    name: str

    def encode(self, images: Sequence[Image.Image]) -> np.ndarray: ...


class HFEncoder:
    """Frozen Hugging Face encoder, on the Apple GPU when available."""

    def __init__(self, name: str):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.name = name
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        # float16 on the Apple GPU: faster, negligible difference (vectors are stored in float16 anyway).
        self.dtype = torch.float16 if self.device == "mps" else torch.float32
        self.model = AutoModel.from_pretrained(MODELS[name], dtype=self.dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(MODELS[name])
        self._torch = torch

    def encode(self, images: Sequence[Image.Image]) -> np.ndarray:
        with self._torch.inference_mode():
            inputs = self.processor(images=list(images), return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
            if self.name == "siglip2":
                out = self.model.get_image_features(**inputs)
                feats = out if isinstance(out, self._torch.Tensor) else out.pooler_output
            else:
                feats = self.model(**inputs).pooler_output  # CLS token
            feats = self._torch.nn.functional.normalize(feats, dim=-1)
        return feats.float().cpu().numpy()

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        """Text vectors (SigLIP only), for zero-shot."""
        with self._torch.inference_mode():
            inputs = self.processor(text=list(texts), padding="max_length", max_length=64, return_tensors="pt").to(
                self.device
            )
            out = self.model.get_text_features(**inputs)
            feats = out if isinstance(out, self._torch.Tensor) else out.pooler_output
            feats = self._torch.nn.functional.normalize(feats, dim=-1)
        return feats.float().cpu().numpy()


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def pending(
    conn: sqlite3.Connection, emb: sqlite3.Connection, source: str, model: str, listing_ids: Iterable[int] | None = None
) -> list[tuple[int, int, str]]:
    """Photos downloaded but not yet encoded by this model."""
    rows = conn.execute(
        "SELECT listing_id, position, path FROM item_photos WHERE source = ? AND path IS NOT NULL "
        "ORDER BY listing_id, position",
        (source,),
    ).fetchall()
    if listing_ids is not None:
        wanted = set(listing_ids)
        rows = [r for r in rows if r[0] in wanted]
    done = set(
        emb.execute(
            "SELECT listing_id, position FROM photo_embedding WHERE source = ? AND model = ?", (source, model)
        ).fetchall()
    )
    return [r for r in rows if (r[0], r[1]) not in done]


def _load(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except OSError:
        log.warning("unreadable photo: %s", path)
        return None


def run(
    conn: sqlite3.Connection,
    emb: sqlite3.Connection,
    encoder: Encoder,
    images_dir: Path,
    source: str,
    listing_ids: Iterable[int] | None = None,
    batch: int = 64,
) -> dict[str, float]:
    """Encodes every photo not encoded yet and stores its vector (float16); returns counts and speed. Photos are
    decoded in threads while the model encodes the previous batch; unreadable photos are skipped."""
    todo = pending(conn, emb, source, encoder.name, listing_ids)
    t0, done = time.monotonic(), 0

    def load_chunk(chunk: list[tuple[int, int, str]]) -> list[tuple[tuple[int, int, str], Image.Image | None]]:
        return [(r, _load(images_dir / r[2])) for r in chunk]

    def encode_chunk(loaded: list[tuple[tuple[int, int, str], Image.Image | None]]) -> int:
        ok = [(r, im) for r, im in loaded if im is not None]
        if not ok:
            return 0
        vecs = encoder.encode([im for _, im in ok]).astype(np.float16)
        with emb:
            emb.executemany(
                "INSERT OR REPLACE INTO photo_embedding VALUES (?, ?, ?, ?, ?)",
                [(source, r[0], r[1], encoder.name, v.tobytes()) for (r, _), v in zip(ok, vecs)],
            )
        return len(ok)

    # AVIF decoding (CPU) runs in parallel while the GPU encodes; at most
    # PREFETCH batches in memory.
    inflight: deque[Future] = deque()
    with ThreadPoolExecutor(max_workers=PREFETCH) as pool:
        for i in range(0, len(todo), batch):
            inflight.append(pool.submit(load_chunk, todo[i : i + batch]))
            if len(inflight) < PREFETCH:
                continue
            done += encode_chunk(inflight.popleft().result())
            if done % (batch * 50) < batch:
                rate = done / (time.monotonic() - t0)
                log.info("%d/%d photos, %.0f/s, ~%.0f min left", done, len(todo), rate, (len(todo) - done) / rate / 60)
        while inflight:
            done += encode_chunk(inflight.popleft().result())
    elapsed = time.monotonic() - t0
    return {
        "photos": done,
        "skipped": len(todo) - done,
        "seconds": round(elapsed, 1),
        "per_s": round(done / elapsed, 1) if elapsed else 0.0,
    }


def listing_vectors(
    emb: sqlite3.Connection, source: str, model: str, listing_ids: Iterable[int] | None = None, cover: bool = False
) -> tuple[list[int], np.ndarray]:
    """One vector per listing: the mean of its photos, renormalized (or the cover photo alone)."""
    sums: dict[int, np.ndarray] = {}
    for listing_id, blob in emb.execute(
        "SELECT listing_id, vec FROM photo_embedding WHERE source = ? AND model = ? ORDER BY listing_id, position",
        (source, model),
    ):
        if cover and listing_id in sums:
            continue
        v = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
        sums[listing_id] = sums[listing_id] + v if listing_id in sums else v
    ids = [i for i in (listing_ids if listing_ids is not None else sorted(sums)) if i in sums]
    if not ids:
        return [], np.zeros((0, 0), dtype=np.float32)
    mat = np.stack([sums[i] for i in ids])
    return ids, mat / np.linalg.norm(mat, axis=1, keepdims=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--emb", type=Path, default=None, help="default: <db>/../embeddings.sqlite")
    ap.add_argument("--images", type=Path, default=None, help="default: <db>/../images")
    ap.add_argument("--model", choices=sorted(MODELS), default="siglip2")
    ap.add_argument("--ids", type=Path, nargs="*", help="JSONL with listing_id (default: every listing)")
    ap.add_argument("--source", default="vinted")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ids = (
        [json.loads(line)["listing_id"] for p in args.ids for line in p.read_text().split("\n") if line.strip()]
        if args.ids
        else None
    )
    stats = run(
        store.connect(args.db),
        connect(args.emb or Paths(args.db).embeddings),
        HFEncoder(args.model),
        args.images or Paths(args.db).images,
        args.source,
        ids,
        args.batch,
    )
    print(json.dumps(stats))
