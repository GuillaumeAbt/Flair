"""Evaluation of the seller side (`flair sell`) against what sellers declared.

Every collected listing gives the photos and the fields its seller filled in: brand, size, condition. A random
sample of the test period, never used for tuning, is read from its photos alone and compared field by field.
The price is checked on the seller's own asking price: comparables found from the photos (model read) against
the brand median alone, both on listings seen before it.

    uv run flair eval sell --n 100 --seed 1 --until 2026-11-20T17:00    # → data/eval/sell_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from flair.agent import sell
from flair.config import Paths
from flair.features.table import SIZES, SPLIT
from flair.pricing.sale import CURVE_BRANDS
from flair.text import normalize

CONDITIONS = ("Satisfaisant", "Bon état", "Très bon état", "Neuf sans étiquette", "Neuf avec étiquette")


def sample(conn: sqlite3.Connection, images: Path, n: int, seed: int, until: str | None = None) -> list[dict]:
    """`n` listings of the test period with at least two photos, drawn with `seed`. `until` (ISO date) keeps only
    listings first seen before it, so that the same draw can be made again once the database has grown."""
    start = datetime.fromisoformat(SPLIT[1]).timestamp()
    end = datetime.fromisoformat(until).timestamp() if until else float("inf")
    rows = conn.execute(
        """SELECT l.id, l.first_seen_at, l.brand, l.size, l.condition, l.title FROM listings l
           JOIN (SELECT listing_id FROM item_photos WHERE source = 'vinted' AND path IS NOT NULL
                 GROUP BY listing_id HAVING COUNT(*) >= 2) p ON p.listing_id = l.id
           WHERE l.source = 'vinted' AND l.first_seen_at >= ? AND l.first_seen_at < ?
           ORDER BY l.id""",
        (start, end),
    ).fetchall()
    rows = [r for r in rows if normalize(r[2] or "") in CURVE_BRANDS]
    out = []
    for lid, t, brand, size, condition, title in random.Random(seed).sample(rows, min(n, len(rows))):
        photos = [
            images / p
            for (p,) in conn.execute(
                "SELECT path FROM item_photos WHERE listing_id = ? AND path IS NOT NULL ORDER BY position", (lid,)
            )
        ]
        out.append(
            {"id": lid, "t": t, "brand": brand, "size": size, "condition": condition, "title": title, "photos": photos}
        )
    return out


def shares(rows: list[dict]) -> dict[str, list[bool]]:
    """Field by field, one hit or miss per listing the question applies to."""
    read = [r for r in rows if r["sheet"]]
    sized = [r for r in read if r["size"] in SIZES]
    worn = [r for r in read if r["condition"] in CONDITIONS[:3]]  # not new: the condition the photos can tell

    def suggested(r: dict) -> str:
        return sell.condition(sell.Sheet(**r["sheet"]))

    return {
        "marque juste": [sell.same_brand(r["sheet"]["brand"], r["brand"]) for r in read],
        "marque laissée vide": [not r["sheet"]["brand"] for r in read],
        "taille juste": [sell.size_code(r["sheet"]["size"]) == r["size"] for r in sized],
        "taille laissée vide": [not r["sheet"]["size"] for r in sized],
        "état juste (annonces non neuves)": [suggested(r) == r["condition"] for r in worn],
        "état à un cran près (non neuves)": [
            abs(CONDITIONS.index(suggested(r)) - CONDITIONS.index(r["condition"])) <= 1 for r in worn
        ],
        "étiquette vue (neuf avec étiquette)": [
            r["sheet"]["store_tag"] for r in read if r["condition"] == CONDITIONS[4]
        ],
        "étiquette vue à tort (non neuves)": [r["sheet"]["store_tag"] for r in worn],
        "modèle retrouvé (≥ 5 annonces)": [r["price"] is not None and r["price"]["basis"] == "model" for r in read],
    }


def price_errors(rows: list[dict]) -> dict[str, list[float]]:
    """Absolute error relative to the seller's asking price, for the comparables and for the brand median alone."""
    read = [r for r in rows if r["sheet"]]
    return {
        name: [abs(r[key]["p50"] / r["ask"] - 1) for r in read if r[key]]
        for key, name in (("price", "prix depuis les photos"), ("brand_price", "médiane de la marque seule"))
    }


def score(rows: list[dict]) -> str:
    read = [r for r in rows if r["sheet"]]
    lines = [
        f"{len(rows)} annonces, {len(read)} lectures valides, {np.mean([r['seconds'] for r in rows]):.1f} s par annonce"
    ]
    for name, hits in shares(rows).items():
        if hits:
            lines.append(f"  {name:<34} {np.mean(hits):>5.0%}  (n={len(hits)})")
    for name, ape in price_errors(rows).items():
        if ape:
            lines.append(
                f"  {name:<34} erreur médiane {np.median(ape):.0%}, à 20 % près {np.mean(np.array(ape) <= 0.2):.0%}"
            )
    return "\n".join(lines)


def rescore(path: Path) -> str:
    """The scores of a saved run, without calling the model again."""
    return score([json.loads(line) for line in path.read_text().splitlines()])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate flair sell against what sellers declared.")
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--until", default=None, help="draw only among listings first seen before this ISO date")
    ap.add_argument("--out", type=Path, default=None, help="default: <data>/eval/sell_v2.jsonl")
    args = ap.parse_args(argv)
    out = args.out or Paths(args.db).eval / "sell_v2.jsonl"
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    cat = sell.catalogue(conn)
    ask = {i: p for i, _, _, _, p in cat}
    rows = []
    for k, s in enumerate(sample(conn, Paths(args.db).images, args.n, args.seed, args.until), 1):
        t0 = time.monotonic()
        sheet, _ = sell.read(s["photos"])
        r = {key: v for key, v in s.items() if key != "photos"} | {
            "ask": ask.get(s["id"]),
            "sheet": sheet.model_dump() if sheet else None,
            "seconds": round(time.monotonic() - t0, 1),
        }
        before = {"before": s["t"], "exclude": s["id"]}
        price = sell.comparables(cat, sheet.brand, sheet.model, **before) if sheet else None
        brand_price = sell.comparables(cat, s["brand"], "", **before)
        r["price"] = vars(price) if price and r["ask"] else None
        r["brand_price"] = vars(brand_price) if brand_price and r["ask"] else None
        rows.append(r)
        print(
            f"{k}/{args.n} {s['brand']} · {s['condition']} → {r['sheet'] and r['sheet']['brand']} · "
            f"{sheet and sell.condition(sheet)} ({r['seconds']} s)",
            flush=True,
        )
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("\n" + score(rows) + f"\n→ {out}")
