"""Stage 4, link 1: scoring of recent listings (no LLM).

For each listing published in the window (24 h by default): expected price and
calibrated lower bound (stage 3), deal score, sale-speed rank
(stage 3 bis), visual neighbours of the same brand; near the threshold, the expected price is
recomputed with past listings of the same model (`by_model.by_model`). Listings still buyable
above the deal threshold are ranked by priority (deal × speed);
the first SHORTLIST, without human review, feed the agent and the review
page.

Models are refitted at each pass on the listings preceding the window
(a few minutes; no model to version): calibration margin
learned on the last two days of that reference, then the model refitted
on the whole reference.

Three processes (torch and LightGBM do not coexist):
    uv run flair embed    # new photos → vectors
    uv run flair features # features
    uv run flair score    # scoring, shortlist
"""

from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from flair import decisions
from flair.config import Paths
from flair.features import table as T
from flair.ingest import store
from flair.pricing import model as M
from flair.pricing import sale, targets
from flair.pricing.by_model import by_model
from flair.pricing.policy import DEAL_MIN, GONE, RECHECK_MIN, SHORTLIST, WATCH_H

WINDOW_H = 24
CAL_DAYS = 2  # last days of the reference: margin calibration (CQR)
N_NEIGHBOURS = 5


def nearest(
    Xq: np.ndarray, bq: list[str | None], Xr: np.ndarray, br: list[str | None], k: int = N_NEIGHBOURS
) -> list[list[tuple[int, float]]]:
    """Indices and similarities of the k visual neighbours of the same brand (the whole reference if the brand is
    too rare), without near-duplicates: the evidence shown to the human and to the agent."""
    bq_, br_ = np.array(bq, dtype=object), np.array(br, dtype=object)
    out: list[list[tuple[int, float]]] = [[] for _ in range(len(Xq))]
    groups = [(bq_ == b, np.where(br_ == b)[0]) for b in set(bq) - {None} if (br_ == b).sum() >= M.MIN_KNN_BRAND]
    covered = np.zeros(len(Xq), bool)
    for q, _ in groups:
        covered |= q
    groups.append((~covered, np.arange(len(Xr))))
    for q, ref in groups:
        for i in np.where(q)[0]:
            sim = Xr[ref] @ Xq[i]
            sim[sim > M.SAME_ITEM] = -np.inf
            top = np.argsort(-sim)[:k]
            out[i] = [(int(ref[j]), float(sim[j])) for j in top if np.isfinite(sim[j])]
    return out


def pick_shortlist(rows: list[dict[str, Any]], reviewed: set[int], k: int = SHORTLIST) -> None:
    """Flags the k highest-priority listings among the deals still buyable and not yet reviewed."""
    eligible = [
        r for r in rows if r["deal_score"] >= DEAL_MIN and r["state"] not in GONE and r["listing_id"] not in reviewed
    ]
    keep = {r["listing_id"] for r in sorted(eligible, key=lambda r: -r["priority"])[:k]}
    for r in rows:
        r["shortlisted"] = int(r["listing_id"] in keep)


def latest_states(conn: sqlite3.Connection) -> dict[int, str]:
    states = {}
    for lid, state in conn.execute(
        "SELECT listing_id, state FROM liquidity_checks WHERE source = 'vinted' "
        "AND checked_at IS NOT NULL ORDER BY checked_at"
    ):
        states[lid] = state
    return states


def score(
    data: T.Data, conn: sqlite3.Connection, now: float, hours: float = WINDOW_H
) -> tuple[list[dict[str, Any]], M.Pricer | None]:
    """Scored listings, and the pass's price model (for the price agent)."""
    cutoff = now - hours * 3600
    ref, query = data.take(data.t < cutoff), data.take((data.t >= cutoff) & (data.t <= now))
    if not len(query.y):
        return [], None
    drop = M.VARIANTS["complet"]

    # Calibration margin: model fitted without the last days of the reference, calibrated on them.
    fit, cal = ref.take(ref.t < cutoff - CAL_DAYS * 86400), ref.take(ref.t >= cutoff - CAL_DAYS * 86400)
    M.add_derived(fit, cal)
    margin = M.run(fit, cal, cal, drop)["margin"]

    # Final model on the whole reference.
    M.add_derived(ref, query)
    res = M.run(ref, query, query, drop)
    pred = res["valid"]
    low = pred[0.1] - margin
    deal = M.deal_score(query.y, low, pred[0.5])

    # Sale speed: rank among the reference listings (raw probabilities are poorly calibrated).
    p50_ref = sale.honest_p50(ref, query, query)["train"]
    model = sale.SaleModel(sale.samples(ref, p50_ref, targets.sale_speed(conn)), "1d")
    known = ~np.isnan(p50_ref)
    reference = np.sort(model([r for r, k in zip(sale.features(ref, p50_ref), known) if k]))
    rank = np.searchsorted(reference, model(sale.features(query, pred[0.5]))) / len(reference)
    # Sale probabilities (discrete-time survival), displayed next to the rank.
    p_sold = sale.SurvivalModel(sale.samples(ref, p50_ref, targets.sale_speed(conn)))(sale.features(query, pred[0.5]))

    neighbours = nearest(query.X, [r["brand"] for r in query.rows], ref.X, [r["brand"] for r in ref.rows])
    states = latest_states(conn)
    titles = dict(conn.execute("SELECT id, title FROM listings WHERE source = 'vinted'"))
    rows = []
    for k, (i, t, y, r) in enumerate(zip(query.ids, query.t, query.y, query.rows)):
        rows.append(
            {
                "listing_id": int(i),
                "scored_at": int(now),
                "first_seen_at": int(t),
                "brand": r["brand"],
                "title": titles.get(int(i), r["title"]).strip(),
                "price": round(float(np.exp(y)), 2),
                "p50": round(float(np.exp(pred[0.5][k])), 2),
                "low": round(float(np.exp(low[k])), 2),
                "deal_score": float(deal[k]),
                "sale_rank": float(rank[k]),
                "p_sold_7h": float(p_sold[k, sale.INTERVALS.index("7h")]),
                "p_sold_1d": float(p_sold[k, sale.INTERVALS.index("1d")]),
                "priority": float(max(deal[k], 0) * rank[k]),
                "state": states.get(int(i), "active"),
                "neighbours": [
                    {"listing_id": int(ref.ids[j]), "price": round(float(np.exp(ref.y[j])), 2), "sim": round(s, 3)}
                    for j, s in neighbours[k]
                ],
            }
        )
    pricer = M.Pricer(
        res["enc"],
        res["models"],
        margin,
        {int(i): r for i, r in zip(query.ids, query.rows)},
        tuple((r["brand"], r["title"], r["condition"], round(float(np.exp(y)), 2)) for r, y in zip(ref.rows, ref.y)),
    )
    # Search by model: past listings of the same model replace the visual neighbours when there are
    # enough. Its effect is on the ranking, not on the threshold: it hardly ever drops a deal under
    # DEAL_MIN. Hence its place here, before the shortlist.

    for r in rows:
        if r["deal_score"] >= RECHECK_MIN:
            rule = by_model(r, pricer)
            if rule["corrections"]:
                a = rule["after"]
                r |= {
                    "p50": round(a["p50"], 2),
                    "low": round(a["low"], 2),
                    "deal_score": a["deal_score"],
                    "priority": max(a["deal_score"], 0) * r["sale_rank"],
                }
    return rows, pricer


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--agent-db", type=Path, default=None, help="défaut : <db>/../agent.sqlite")
    ap.add_argument("--hours", type=float, default=WINDOW_H)
    ap.add_argument("--now", type=datetime.fromisoformat, default=None, help="rejouer un passage passé")
    ap.add_argument(
        "--window",
        nargs=2,
        metavar=("FROM", "TO"),
        default=None,
        help="price every listing first seen in [FROM, TO) with a model fitted before FROM, write them to --out "
        "and nothing else (no shortlist, no candidates): the expected prices `flair find` shows for that window",
    )
    ap.add_argument("--out", type=Path, default=None, help="with --window: default <data>/eval/prices_FROM_TO.json")
    args = ap.parse_args(argv)
    cache = Paths(args.db).features_cache
    if not cache.exists():
        raise SystemExit(f"{cache} absent : lancer d'abord flair features")
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    if args.window:
        lo, hi = (datetime.fromisoformat(x).timestamp() for x in args.window)
        rows, _ = score(T.Data(**pickle.loads(cache.read_bytes())), conn, hi, (hi - lo) / 3600)
        out = args.out or Paths(args.db).eval / f"prices_{args.window[0]}_{args.window[1]}.json"
        out.write_text(json.dumps({r["listing_id"]: [r["p50"], round(r["deal_score"], 3)] for r in rows}))
        print(f"{len(rows)} annonces notées → {out}")
        return
    agent = decisions.connect(args.agent_db or Paths(args.db).agent_db)
    now = args.now.timestamp() if args.now else time.time()
    t0 = time.monotonic()
    rows, pricer = score(T.Data(**pickle.loads(cache.read_bytes())), conn, now, args.hours)
    if pricer:
        Paths(args.db).pricer.write_bytes(pickle.dumps(pricer))
    reviewed = {r[0] for r in agent.execute("SELECT listing_id FROM reviews")}
    pick_shortlist(rows, reviewed)
    decisions.save_candidates(agent, rows)
    with store.connect(args.db) as w:  # the collector revisits the shortlist (validation by the market)
        store.schedule_watch(w, "vinted", [r["listing_id"] for r in rows if r["shortlisted"]], WATCH_H)
    deals = [r for r in rows if r["deal_score"] >= DEAL_MIN]
    print(
        f"{len(rows)} annonces notées en {time.monotonic() - t0:.0f} s ; {len(deals)} affaires, dont "
        f"{sum(r['state'] in GONE for r in deals)} déjà parties ; {sum(r['shortlisted'] for r in rows)} en shortlist"
    )
    for r in sorted((r for r in rows if r["shortlisted"]), key=lambda r: -r["priority"])[:10]:
        print(
            f"  {r['price']:>6.0f} € (attendu {r['p50']:>4.0f} €, score {r['deal_score']:.1f}, "
            f"plus rapide que {r['sale_rank']:.0%})  {r['brand'] or '?':<16} {r['title'][:55]}"
        )
