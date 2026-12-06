"""Niche selection.

1. Filters: volume of fresh listings per hour of effective collection, and
   median asking price ≥ €40.
2. Ranking: liquidity × residual price dispersion.
   - Liquidity: share of tracked listings gone (sold or deleted) at
     +6 h, over observations made on time (≤ 1 h late) only, or
     deduced from an earlier terminal state. Accepted proxy: disappearance.
   - Residual dispersion: robust spread (MAD × 1.4826) of the log-price around
     the median of comparables (brand × condition). The higher it is, the more
     mispriced listings there are to catch.

    uv run flair niches --db data/vinted.sqlite
"""

import argparse
import math
import random
import sqlite3
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from flair.config import Paths

MAX_GAP_S = 1800  # like the collector: beyond this, the interval does not count
ON_TIME_S = 3600  # +6 h revisit kept if done ≤ 1 h after the due time
MIN_COMPARABLES = 5  # otherwise fall back on the brand median, then the niche's


def group_of(niche: str) -> str:
    return niche.split(":", 1)[0]


@dataclass
class NicheStats:
    group: str
    fresh: int
    coverage_h: float  # hours of effective collection (mean over the sub-queries)
    fresh_per_h: float
    median_price: float
    tracked_6h: int  # usable +6 h observations
    gone_6h: int  # of which gone (sold + deleted)
    sold_6h: int  # of which sold
    dispersion: float  # robust MAD of log-price residuals
    passes_volume: bool = False
    passes_price: bool = False
    score: float = 0.0
    top_freq: float = float("nan")  # share of resamples in which the niche ends up in the top

    @property
    def liquidity(self) -> float:
        return self.gone_6h / self.tracked_6h if self.tracked_6h else float("nan")

    @property
    def liquidity_ci(self) -> tuple[float, float]:
        return wilson(self.gone_6h, self.tracked_6h)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def coverage_hours(conn: sqlite3.Connection) -> dict[str, float]:
    """Hours of effective collection per niche (sub-query)."""
    out: dict[str, float] = defaultdict(float)
    rows = conn.execute(
        "SELECT niche, started_at FROM crawls WHERE error IS NULL ORDER BY niche, started_at"
    ).fetchall()
    prev: dict[str, int] = {}
    for niche, t in rows:
        if niche in prev and t - prev[niche] <= MAX_GAP_S:
            out[niche] += (t - prev[niche]) / 3600
        prev[niche] = t
    return dict(out)


def fresh_prices(conn: sqlite3.Connection) -> list[tuple[str, str, str, str, float]]:
    """(niche, id, brand, condition, price at first pass) of the fresh listings."""
    return conn.execute(
        """SELECT l.niche, l.id, lower(coalesce(l.brand, '')), coalesce(l.condition, ''),
                  s.price_cents / 100.0
           FROM listings l
           JOIN sightings s ON s.listing_id = l.id AND s.seen_at = l.first_seen_at
           WHERE l.fresh = 1
           GROUP BY l.id"""
    ).fetchall()


def residual_dispersion(rows: Sequence[tuple[str, str, float]]) -> float:
    """rows: (brand, condition, price). Robust MAD of log-price residuals
    around the median of brand × condition comparables (fall back on brand, then everything)."""
    logs = [(b, c, math.log(p)) for b, c, p in rows if p > 0]
    if len(logs) < MIN_COMPARABLES:
        return float("nan")
    by_bc: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_b: dict[str, list[float]] = defaultdict(list)
    for b, c, lp in logs:
        by_bc[(b, c)].append(lp)
        by_b[b].append(lp)
    overall = statistics.median(lp for _, _, lp in logs)
    resid = []
    for b, c, lp in logs:
        if len(by_bc[(b, c)]) >= MIN_COMPARABLES:
            ref = statistics.median(by_bc[(b, c)])
        elif len(by_b[b]) >= MIN_COMPARABLES:
            ref = statistics.median(by_b[b])
        else:
            ref = overall
        resid.append(lp - ref)
    med = statistics.median(resid)
    return 1.4826 * statistics.median(abs(r - med) for r in resid)


def liquidity_6h(conn: sqlite3.Connection) -> dict[str, tuple[int, int, int]]:
    """niche -> (usable observations, gone, sold) at +6 h."""
    rows = conn.execute(
        """SELECT l.niche, c.state
           FROM liquidity_checks c JOIN listings l ON l.id = c.listing_id AND l.source = c.source
           WHERE c.horizon_h = 6 AND c.checked_at IS NOT NULL
             AND c.state IN ('active', 'reserved', 'sold', 'gone')
             AND (c.checked_at - c.due_at <= ? OR c.checked_at < c.due_at)""",
        (ON_TIME_S,),
    ).fetchall()
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for niche, state in rows:
        o = out[niche]
        o[0] += 1
        o[1] += state in ("sold", "gone")
        o[2] += state == "sold"
    return {k: (v[0], v[1], v[2]) for k, v in out.items()}


def compute(conn: sqlite3.Connection, min_fresh_per_h: float, min_median_price: float) -> list[NicheStats]:
    """Statistics per niche group: fresh listings per hour, median price, liquidity at 6 h and residual price
    spread. Groups that pass the volume and price filters get a score (liquidity × spread) and a bootstrap top 3
    frequency; best first."""
    cov = coverage_hours(conn)
    prices = fresh_prices(conn)
    liq = liquidity_6h(conn)

    by_group: dict[str, dict] = defaultdict(lambda: {"fresh": 0, "rate": 0.0, "cov": [], "rows": [], "liq": [0, 0, 0]})
    fresh_by_niche: dict[str, int] = defaultdict(int)
    for niche, _, brand, cond, price in prices:
        fresh_by_niche[niche] += 1
        by_group[group_of(niche)]["rows"].append((brand, cond, price))
    for niche, hours in cov.items():
        g = by_group[group_of(niche)]
        g["cov"].append(hours)
        g["fresh"] += fresh_by_niche.get(niche, 0)
        g["rate"] += fresh_by_niche.get(niche, 0) / hours if hours else 0.0
    for niche, (n, gone, sold) in liq.items():
        acc = by_group[group_of(niche)]["liq"]
        acc[0] += n
        acc[1] += gone
        acc[2] += sold

    stats = []
    rows_by_group = {group: g["rows"] for group, g in by_group.items()}
    for group, g in by_group.items():
        rows = g["rows"]
        s = NicheStats(
            group=group,
            fresh=g["fresh"],
            coverage_h=statistics.mean(g["cov"]) if g["cov"] else 0.0,
            fresh_per_h=g["rate"],
            median_price=statistics.median(p for _, _, p in rows) if rows else float("nan"),
            tracked_6h=g["liq"][0],
            gone_6h=g["liq"][1],
            sold_6h=g["liq"][2],
            dispersion=residual_dispersion(rows),
        )
        s.passes_volume = s.fresh_per_h >= min_fresh_per_h
        s.passes_price = s.median_price >= min_median_price
        if s.passes_volume and s.passes_price and s.tracked_6h:
            s.score = s.liquidity * s.dispersion
        stats.append(s)
    bootstrap_top(stats, rows_by_group)
    return sorted(stats, key=lambda s: (s.score, s.fresh_per_h), reverse=True)


def bootstrap_top(
    stats: list[NicheStats], rows_by_group: dict[str, list], keep: int = 3, n_boot: int = 200, seed: int = 0
) -> None:
    """Resamples the +6 h outcomes and prices of each eligible niche, recomputes the
    score and counts how often it is in the top `keep`."""
    rng = random.Random(seed)
    eligible = [s for s in stats if s.passes_volume and s.passes_price and s.tracked_6h]
    counts = {s.group: 0 for s in eligible}
    for _ in range(n_boot):
        scores = {}
        for s in eligible:
            gone = sum(rng.random() < s.liquidity for _ in range(s.tracked_6h))
            rows = rows_by_group[s.group]
            sample = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
            scores[s.group] = gone / s.tracked_6h * residual_dispersion(sample)
        for group in sorted(scores, key=scores.__getitem__, reverse=True)[:keep]:
            counts[group] += 1
    for s in eligible:
        s.top_freq = counts[s.group] / n_boot


def render(stats: list[NicheStats], keep: int, min_fresh_per_h: float, min_median_price: float) -> str:
    """The niche selection report in Markdown: one row per group, ranked, with why it is kept or not, and the
    limits of the data."""

    def pct(x: float) -> str:
        return "—" if math.isnan(x) else f"{100 * x:.0f} %"

    lines = [
        f"# Niche selection — {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Filters: ≥ {min_fresh_per_h:g} fresh listings per hour of collection, median price ≥ {min_median_price:g} €.",
        "Score = liquidity (gone at +6 h) × residual spread (MAD of the log price against brand × condition comparables).",
        "",
        "| Rank | Niche | Fresh | /h | Median price | Liquidity +6 h [95% CI] (n) | of which sold | Spread | Score | Top 3 (bootstrap) | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rank = 0
    for s in stats:
        eligible = s.passes_volume and s.passes_price and s.tracked_6h > 0
        if eligible:
            rank += 1
        status = (
            "✅ kept"
            if eligible and rank <= keep
            else "eligible"
            if eligible
            else "❌ volume"
            if not s.passes_volume
            else "❌ price"
            if not s.passes_price
            else "❌ not tracked"
        )
        lo, hi = s.liquidity_ci
        sold = s.sold_6h / s.tracked_6h if s.tracked_6h else float("nan")
        lines.append(
            f"| {rank if eligible else '—'} | {s.group} | {s.fresh} | {s.fresh_per_h:.1f} | {s.median_price:.0f} € "
            f"| {pct(s.liquidity)} [{pct(lo)}–{pct(hi)}] ({s.tracked_6h}) | {pct(sold)} "
            f"| {s.dispersion:.2f} | {s.score:.3f} | {pct(s.top_freq)} | {status} |"
        )
    lines += [
        "",
        "Top 3 (bootstrap): share of 200 resamplings (+6 h outcomes and prices) in which the niche stays in the top 3.",
        "Below ~80%, the data do not settle the rank.",
        "",
        "Limits: asking prices (not sale prices); ~45 h of collection, a single weekday; a 7 h gap on the morning of 20/10;",
        '"deleted" counts as gone (the brief\'s proxy); spread without the LLM features (exact model, defects).',
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--min-fresh-per-h", type=float, default=4.0, help="≈ 100 fresh listings a day")
    ap.add_argument("--min-median-price", type=float, default=40.0)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None, help="output Markdown file")
    args = ap.parse_args(argv)

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    stats = compute(conn, args.min_fresh_per_h, args.min_median_price)
    report = render(stats, args.keep, args.min_fresh_per_h, args.min_median_price)
    print(report)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
