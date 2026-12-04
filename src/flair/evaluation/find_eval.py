"""Evaluation of `flair find` on a frozen set of requests.

Each request of the set (`data/eval/find_v1.jsonl`) carries its text, the week of listings it is played on, and the
filters a person would set on the site. A system answers each request with its five best listings; the answers of
every system are then pooled and judged blind, relevant or not, and scored by precision at 5 and response time.

    uv run flair eval find --system filters      # → data/eval/find_v1.filters.jsonl
    uv run flair eval find --system agent        # → data/eval/find_v1.agent.jsonl (MLX, a few minutes per request)
    uv run flair eval judge                       # blind judging page → data/eval/find_v1.judged.jsonl
    uv run flair eval find --score                # precision at 5 per system and request type
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from flair.agent.search import Filters, search
from flair.config import Paths

SYSTEMS = ("filters", "agent")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_filters(conn: sqlite3.Connection, request: dict, k: int) -> list[dict]:
    hits = search(conn, Filters.from_dict(request["filters"]), request["window"], limit=k)
    return [{"listing_id": h.listing_id, "title": h.title, "price": h.price, "size": h.size} for h in hits]


def summary(rows: list[dict]) -> str:
    lines = [f"{'#':>3}  {'type':<8} {'found':>5} {'s':>6}  request"]
    for r in rows:
        lines.append(f"{r['id']:>3}  {r['type']:<8} {len(r['results']):>5} {r['seconds']:>6.2f}  {r['text']}")
    empty = sum(not r["results"] for r in rows)
    lines.append(f"\n{len(rows)} requests, {empty} without any result")
    return "\n".join(lines)


def score(requests: list[dict], runs: dict[str, list[dict]], verdicts: dict[tuple[int, int], bool], k: int = 5) -> str:
    """Precision at k (relevant answers / k: a missing answer counts as a miss), share of right answers among those
    given, right answers no other system gave ("alone"), and mean time; per system, overall and per request type.
    Unjudged answers are counted apart."""
    types = sorted({r["type"] for r in requests})
    lines = [f"{'system':<9}{'type':<9}{'P@' + str(k):>6}{'right':>8}{'given':>7}{'alone':>7}{'unjudged':>10}{'s':>8}"]
    top = {
        name: {(row["id"], x["listing_id"]) for row in run for x in row["results"][:k]} for name, run in runs.items()
    }
    for name, run in runs.items():
        others = set().union(*(v for n, v in top.items() if n != name))
        by_id = {row["id"]: row for row in run}
        for t in ["all", *types]:
            rows = [by_id[r["id"]] for r in requests if r["id"] in by_id and t in ("all", r["type"])]
            if not rows:
                continue
            given = [(row["id"], x["listing_id"]) for row in rows for x in row["results"][:k]]
            known = [verdicts[g] for g in given if g in verdicts]
            p = sum(known) / (k * len(rows))
            right = f"{sum(known) / len(known):.0%}" if known else "-"
            alone = sum(1 for g in given if verdicts.get(g) and g not in others)
            secs = sum(row["seconds"] for row in rows) / len(rows)
            lines.append(
                f"{name:<9}{t:<9}{p:>6.0%}{right:>8}{len(given):>7}{alone:>7}{len(given) - len(known):>10}{secs:>8.1f}"
            )
    return "\n".join(lines)


def gap(
    requests: list[dict], a: list[dict], b: list[dict], verdicts: dict[tuple[int, int], bool], k: int = 5
) -> list[tuple[str, int, float, float, int]]:
    """P@k of `a` minus P@k of `b`, per request, from the listings only one of them returned: a listing both returned
    counts the same for both, so it needs no verdict. Per type and overall: (type, requests, mean gap, 95% margin,
    listings left unjudged)."""
    tops = [{row["id"]: {x["listing_id"] for x in row["results"][:k]} for row in run} for run in (a, b)]
    per: list[tuple[str, float, int]] = []
    for r in requests:
        only_a = tops[0].get(r["id"], set()) - tops[1].get(r["id"], set())
        only_b = tops[1].get(r["id"], set()) - tops[0].get(r["id"], set())
        right = [sum(bool(verdicts.get((r["id"], lid))) for lid in only) for only in (only_a, only_b)]
        unjudged = sum((r["id"], lid) not in verdicts for lid in only_a | only_b)
        per.append((r["type"], (right[0] - right[1]) / k, unjudged))
    out = []
    for t in ["all", *sorted({r["type"] for r in requests})]:
        d = np.array([g for typ, g, _ in per if t in ("all", typ)])
        margin = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        out.append((t, len(d), float(d.mean()), float(margin), sum(u for typ, _, u in per if t in ("all", typ))))
    return out


def gap_text(rows: list[tuple[str, int, float, float, int]], names: tuple[str, str], k: int) -> str:
    lines = [f"\n{names[0]} − {names[1]}, P@{k} (listings both returned need no verdict)"]
    lines.append(f"{'type':<9}{'requests':>9}{'gap':>9}{'± 95%':>8}{'unjudged':>10}")
    for t, n, mean, margin, unjudged in rows:
        lines.append(f"{t:<9}{n:>9}{mean * 100:>+8.0f} {margin * 100:>7.0f}{unjudged:>10}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Answer the find requests with one system and save its top results.")
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--set", type=Path, default=None, help="default: <data>/eval/find_v1.jsonl")
    ap.add_argument("--system", choices=SYSTEMS, default="filters")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--only", type=int, nargs="*", default=None, help="request ids to play (default: all)")
    ap.add_argument("--out", type=Path, default=None, help="default: next to the set, <set>.<system>.jsonl")
    ap.add_argument("--score", action="store_true", help="score the saved runs with the blind verdicts")
    args = ap.parse_args(argv)
    path = args.set or Paths(args.db).eval / "find_v1.jsonl"
    if args.score:
        from flair.app.judge import judged

        runs = {s: load(path.with_suffix(f".{s}.jsonl")) for s in SYSTEMS if path.with_suffix(f".{s}.jsonl").exists()}
        verdicts = judged(path.with_suffix(".judged.jsonl"))
        print(score(load(path), runs, verdicts, args.k))
        if set(runs) == {"agent", "filters"}:
            print(
                gap_text(
                    gap(load(path), runs["agent"], runs["filters"], verdicts, args.k), ("agent", "filters"), args.k
                )
            )
        return
    out = args.out or path.with_suffix(f".{args.system}.jsonl")
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    requests = [r for r in load(path) if args.only is None or r["id"] in args.only]
    agent, catalogues = None, {}
    if args.system == "agent":
        from flair.agent.find import Agent

        agent = Agent()
    rows = []
    for request in requests:
        t0 = time.monotonic()
        extra: dict = {}
        if agent is None:
            results = run_filters(conn, request, args.k)
        else:
            key = tuple(request["window"])
            if key not in catalogues:
                from flair.agent.find import load_catalogue

                p = Paths(args.db)
                lo, hi = request["window"]
                prices = p.eval / f"prices_{lo}_{hi}.json"  # `flair score --window lo hi`
                catalogues[key] = load_catalogue(conn, request["window"], p.images, p.embeddings, p.agent_db, prices)
            cat = catalogues[key]
            answer = agent(request["text"], cat)
            known = cat.by_id()
            results = [
                {"listing_id": lid, "title": known[lid].title, "price": known[lid].price, "size": known[lid].size}
                for lid in answer.listings
            ]
            extra = {"reasons": answer.reasons, "chosen": answer.chosen, "steps": [vars(s) for s in answer.steps]}
            print(f"{request['id']:>3} {len(answer.steps)} étapes, {answer.seconds} s : {request['text']}", flush=True)
        seconds = round(time.monotonic() - t0, 2)
        rows.append({**request, "system": args.system, "results": results, "seconds": seconds, **extra})
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(summary(rows) + f"\n→ {out}")
