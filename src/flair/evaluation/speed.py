"""Sale-speed matrix: the share of tracked listings sold before each revisit, by asking price relative to the
usual price. Observed counts, not model probabilities, for the project page.

Rows: how far the asking price sits from the predicted median (out of sample, as in `pricing/sale.py`).
Columns: sold before the 30 min, 7 h, 1 day and 2 day revisits, cumulated. Only listings whose 48 h horizon has
elapsed are counted, so that recent listings do not lean towards "sold".

Also writes, per brand, the logistic curve P(sold within a day) = σ(a + b·log(price / median)) that `flair sell`
reads to tell a seller how fast a price sells.

    uv run flair eval speed --db data/vinted.sqlite     # → data/eval/speed_matrix.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from flair.config import Paths
from flair.features import table as T
from flair.ingest.niche_selection import wilson
from flair.pricing import model as M
from flair.pricing import sale, targets

# Asking price relative to the predicted median: (low, high, label), on exp(log price - log median) - 1.
BUCKETS = (
    (-np.inf, -0.3, "30% or more below"),
    (-0.3, -0.1, "10 to 30% below"),
    (-0.1, 0.1, "within 10%"),
    (0.1, 0.3, "10 to 30% above"),
    (0.3, np.inf, "30% or more above"),
)
# Revisit → outcomes of targets.SALE_SPEED counted as "sold before" it (cumulative).
HORIZONS = {
    "30min": ("sold_30min",),
    "7h": ("sold_30min", "sold_3h", "sold_7h"),
    "1d": ("sold_30min", "sold_3h", "sold_7h", "sold_1d"),
    "2d": ("sold_30min", "sold_3h", "sold_7h", "sold_1d", "sold_2d"),
}
Z90 = 1.645  # 90% Wilson intervals, as for the per-brand curves
MIN_CELL = 30  # fewer listings in a row: flagged as thin


def matrix(rel: np.ndarray, outcome: list[str]) -> list[dict[str, Any]]:
    """`rel`: log(asking price) - log(predicted median), one per listing; `outcome`: its targets.SALE_SPEED slug."""
    shift = np.expm1(np.asarray(rel, dtype=float))
    out = []
    for lo, hi, label in BUCKETS:
        idx = [i for i, s in enumerate(shift) if lo <= s < hi]
        n = len(idx)
        row: dict[str, Any] = {
            "label": label,
            "low": lo if np.isfinite(lo) else None,
            "high": hi if np.isfinite(hi) else None,
            "n": n,
            "thin": n < MIN_CELL,
            "sold": {},
            "ci90": {},
        }
        for h, slugs in HORIZONS.items():
            k = sum(outcome[i] in slugs for i in idx)
            row["sold"][h] = k / n if n else None
            row["ci90"][h] = list(wilson(k, n, Z90)) if n else None
        out.append(row)
    return out


def curves(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per brand (and "all"), the logistic fit of sold within a day on log(price / median): {n, a, b}, and what the
    page shows: the share sold at each price of `sale.CURVE_GRID`, and the price for even odds with its 90% interval."""
    x, y = np.array([r["rel_price"] for r in rows]), sale.sold_by(rows, "1d")
    brand = np.array([r["brand"] for r in rows])
    out = {}
    for b in ("all", *sale.CURVE_BRANDS):
        m = np.ones(len(x), bool) if b == "all" else brand == b
        if m.sum() >= sale.MIN_CURVE:
            a, slope = sale.logistic(x[m], y[m])
            c = sale.brand_curve(x[m], y[m])
            out[b] = {
                "n": int(m.sum()),
                "a": a,
                "b": slope,
                "grid": list(sale.CURVE_GRID),
                "proba": [round(float(p), 3) for p in c["proba"]],
                "price_50": round(c["price_50"], 3),
                "price_50_ci": [round(float(v), 3) for v in c["price_50_ci"]],
            }
    return out


def table_text(rows: list[dict[str, Any]]) -> str:
    head = f"{'asking price vs usual':<22}{'n':>6}" + "".join(f"{h:>9}" for h in HORIZONS)
    lines = [head]
    for r in rows:
        cells = "".join(f"{(r['sold'][h] if r['n'] else float('nan')):>9.0%}" for h in HORIZONS)
        lines.append(f"{r['label']:<22}{r['n']:>6}{cells}" + ("  (thin)" if r["thin"] else ""))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Share of tracked listings sold before each revisit, by relative price.")
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--out", type=Path, default=None, help="default: <data>/eval/speed_matrix.json")
    args = ap.parse_args(argv)
    out = args.out or Paths(args.db).eval / "speed_matrix.json"
    cache = Paths(args.db).features_cache
    if not cache.exists():
        raise SystemExit(f"{cache} absent : lancer d'abord flair features")
    train, valid, test = T.split(T.Data(**pickle.loads(cache.read_bytes())))
    M.add_derived(train, valid, test)
    p50 = sale.honest_p50(train, valid, test)
    speed = targets.sale_speed(sqlite3.connect(f"file:{args.db}?mode=ro", uri=True))
    rows = [
        r for name, d in (("train", train), ("valid", valid), ("test", test)) for r in sale.samples(d, p50[name], speed)
    ]
    result = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "listings": len(rows),
        "horizons": list(HORIZONS),
        "rows": matrix(np.array([r["rel_price"] for r in rows]), [r["speed"] for r in rows]),
        "brands_1d": curves(rows),
        "note": "Observed shares on asking prices; 'sold' is inferred from revisits. Listings whose 48 h horizon "
        "has elapsed. The predicted median is out of sample.",
    }
    out.write_text(json.dumps(result, indent=1, allow_nan=False))
    print(table_text(result["rows"]))
    print(f"\n{len(rows)} annonces → {out}")
