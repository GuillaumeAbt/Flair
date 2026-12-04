"""Evaluation of `flair find` on a frozen set of requests.

Each request of the set (`data/eval/find_v1.jsonl`) carries its text, the week of listings it is played on, and the
filters a person would set on the site. A system answers each request with its five best listings; the answers of
every system are then pooled and judged blind, relevant or not, and scored by precision at 5 and response time.

    uv run flair eval find --system filters      # → data/eval/find_v1.filters.jsonl
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

from flair.agent.search import Filters, search
from flair.config import Paths

SYSTEMS = ("filters",)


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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Answer the find requests with one system and save its top results.")
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--set", type=Path, default=None, help="default: <data>/eval/find_v1.jsonl")
    ap.add_argument("--system", choices=SYSTEMS, default="filters")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None, help="default: next to the set, <set>.<system>.jsonl")
    args = ap.parse_args(argv)
    path = args.set or Paths(args.db).eval / "find_v1.jsonl"
    out = args.out or path.with_suffix(f".{args.system}.jsonl")
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    rows = []
    for request in load(path):
        t0 = time.monotonic()
        results = run_filters(conn, request, args.k)
        rows.append({**request, "system": args.system, "results": results, "seconds": round(time.monotonic() - t0, 2)})
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(summary(rows) + f"\n→ {out}")
