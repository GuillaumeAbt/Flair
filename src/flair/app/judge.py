"""Blind judging page for `flair find`: is this listing a good answer to the request, yes or no?

The answers of every system to a request are pooled and shuffled, without saying which system found what; a listing
found by several systems is judged once. With `--differing`, a listing every system returned in its top k is left
out: it counts the same for all of them, so the gap between the systems does not depend on it, and the judging time
goes to what tells them apart. Each verdict is written at once to a jsonl, so judging resumes where it stopped.
`flair eval find --score` then reads it.

    uv run flair eval judge                       # http://127.0.0.1:8767
    uv run flair eval judge --host 0.0.0.0        # also from the local network
    uv run flair eval judge --differing --k 2     # only what the systems disagree on, in their top 2
"""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from flair.config import Paths

STATIC = Path(__file__).parent / "static"
DESC_CHARS = 400


class Verdict(BaseModel):
    request: int
    listing: int
    relevant: bool


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def pool(
    requests: list[dict], runs: list[list[dict]], k: int = 5, differing: bool = False
) -> list[tuple[dict, list[int]]]:
    """Per request, the listings any system returned in its top k, in an order that does not depend on the system;
    with `differing`, without those every system returned."""
    found: dict[int, set[int]] = {r["id"]: set() for r in requests}
    shared: dict[int, set[int]] = {}
    for run in runs:
        by_id = {row["id"]: {x["listing_id"] for x in row["results"][:k]} for row in run}
        for r in requests:
            top = by_id.get(r["id"], set())
            found[r["id"]] |= top
            shared[r["id"]] = shared[r["id"]] & top if r["id"] in shared else set(top)
    if differing:
        found = {rid: lids - shared.get(rid, set()) for rid, lids in found.items()}

    def key(rid: int, lid: int) -> str:
        return hashlib.sha256(f"{rid}:{lid}".encode()).hexdigest()

    return [(r, sorted(found[r["id"]], key=lambda lid, rid=r["id"]: key(rid, lid))) for r in requests]


def judged(path: Path) -> dict[tuple[int, int], bool]:
    return {(v["request"], v["listing"]): v["relevant"] for v in read_jsonl(path)}


def create_app(
    db: Path,
    images_dir: Path,
    requests: list[dict],
    runs: list[list[dict]],
    out: Path,
    differing: bool = False,
    k: int = 5,
) -> FastAPI:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, check_same_thread=False)
    app = FastAPI(title="Jugement à l'aveugle")
    app.mount("/images", StaticFiles(directory=images_dir), name="images")
    pooled = [(r, lids) for r, lids in pool(requests, runs, k, differing) if lids]
    wanted = {(r["id"], lid) for r, lids in pooled for lid in lids}

    def listing(lid: int) -> dict[str, Any]:
        """What the judge sees of one listing: title, brand, size, condition, last price, the start of the
        description and the photos. Nothing tells which system returned it."""
        row = conn.execute(
            "SELECT l.title, l.brand, l.size, l.condition, COALESCE(d.description, ''), "
            "(SELECT price_cents FROM sightings s WHERE s.source = 'vinted' AND s.listing_id = l.id "
            "ORDER BY seen_at DESC LIMIT 1) / 100.0 "
            "FROM listings l LEFT JOIN item_details d ON d.source = l.source AND d.listing_id = l.id "
            "WHERE l.source = 'vinted' AND l.id = ?",
            (lid,),
        ).fetchone()
        title, brand, size, condition, desc, price = row or ("?", None, None, None, "", None)
        photos = [
            f"/images/{p}"
            for (p,) in conn.execute(
                "SELECT path FROM item_photos WHERE source = 'vinted' AND listing_id = ? AND path IS NOT NULL "
                "ORDER BY position",
                (lid,),
            )
        ]
        return {
            "listing": lid,
            "title": title,
            "brand": brand,
            "size": size,
            "condition": condition,
            "price": price,
            "description": desc[:DESC_CHARS],
            "photos": photos,
        }

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return (STATIC / "judge.html").read_text()

    @app.get("/api/items")
    def items() -> list[dict[str, Any]]:
        done = judged(out)
        return [
            {"request": r["id"], "text": r["text"], **listing(lid), "relevant": done.get((r["id"], lid))}
            for r, lids in pooled
            for lid in lids
        ]

    @app.post("/api/verdicts")
    def save(v: Verdict) -> dict[str, Any]:
        if (v.request, v.listing) not in wanted:
            raise HTTPException(404, "annonce absente des réponses à cette demande")
        done = judged(out) | {(v.request, v.listing): v.relevant}
        out.write_text(
            "".join(
                json.dumps({"request": r, "listing": lid, "relevant": rel}) + "\n" for (r, lid), rel in done.items()
            )
        )
        return {"request": v.request, "listing": v.listing, "relevant": v.relevant}

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Judge blind the listings that the find systems returned.")
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--set", type=Path, default=None, help="default: <data>/eval/find_v1.jsonl")
    ap.add_argument("--systems", nargs="+", default=["filters", "agent"])
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 opens the page to the local network (home only)")
    ap.add_argument("--differing", action="store_true", help="leave out the listings every system returned")
    ap.add_argument("--k", type=int, default=5, help="judge each system's top k")
    args = ap.parse_args(argv)
    paths = Paths(args.db)
    path = args.set or paths.eval / "find_v1.jsonl"
    runs = [read_jsonl(path.with_suffix(f".{s}.jsonl")) for s in args.systems]
    app = create_app(
        args.db, paths.images, read_jsonl(path), runs, path.with_suffix(".judged.jsonl"), args.differing, args.k
    )
    uvicorn.run(app, host=args.host, port=args.port)
