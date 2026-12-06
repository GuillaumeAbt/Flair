"""Computes the price features from the collected listings and caches them (needs torch: SigLIP).

Run before the price model, in its own process: torch and LightGBM must not share one.

    uv run flair features --db data/vinted.sqlite
"""

import argparse
import pickle
import sqlite3
from pathlib import Path

import numpy as np

from flair.config import Paths
from flair.extract.labels import weak
from flair.extract.rules import extract, sleeveless
from flair.features import embed, vision
from flair.features.table import PRICE_RANGE, Data, assemble, dedupe_reposts
from flair.ingest.population import GROUPS, load_population


def build(conn: sqlite3.Connection, emb: sqlite3.Connection) -> Data:
    """The price feature table: listings in the price range, reposts counted once, out-of-scope photos (vests,
    objects) left out, then the text rules fused with the vision heads."""
    lo, hi = PRICE_RANGE
    pop = [c for c in load_population(conn, set(GROUPS), sold_at_visit=True) if lo * 100 <= c.price_cents <= hi * 100]
    pop = dedupe_reposts(pop)
    ids, X = embed.listing_vectors(emb, "vinted", "siglip2", [c.listing_id for c in pop])
    by_id = {c.listing_id: c for c in pop}
    cands = [by_id[i] for i in ids]
    _, cover = embed.listing_vectors(emb, "vinted", "siglip2", ids, cover=True)
    keep = vision.in_scope(cover, embed.HFEncoder("siglip2")) & ~np.array([sleeveless(c.title) for c in cands])
    print(
        f"{len(cands)} listings ({lo}-{hi} €, reposts grouped, photos encoded), "
        f"of which {np.sum(~keep)} out of scope (vests, objects) left out"
    )
    cands, ids, X = [c for c, k in zip(cands, keep) if k], [i for i, k in zip(ids, keep) if k], X[keep]
    texts = [vision.to_text(c) for c in cands]
    labels = [weak(t) for t in texts]
    heads = vision.fit_heads(X, labels)
    preds = {f: h.predict(X) for f, h in heads.items()}
    wear = vision.train_wear(X, [c.condition for c in cands]).predict_proba(X)[:, 1]
    attrs = [extract(t).attributes for t in texts]
    fused = [
        {
            f: vision.fuse(
                f, a, lab.get(f, (None, None))[1], preds[f][0][n], float(preds[f][1][n]), vision.THRESHOLDS[f]
            )
            for f in heads
        }
        for n, (a, lab) in enumerate(zip(attrs, labels))
    ]
    pro = dict(conn.execute("SELECT id, is_pro FROM listings WHERE source = 'vinted'"))
    return assemble(cands, ids, X, attrs, fused, wear, pro)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Compute the price features (needs torch) and cache them.")
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--emb", type=Path, default=None)
    args = ap.parse_args(argv)
    cache = Paths(args.db).features_cache
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    emb = embed.connect(args.emb or Paths(args.db).embeddings)
    cache.write_bytes(pickle.dumps(vars(build(conn, emb))))  # a plain dict: readable without this module
    print(f"→ {cache}")
