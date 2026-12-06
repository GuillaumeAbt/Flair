"""Stage 4, link 3: human review page for the candidates.

One card per shortlist listing, by priority: photos, price compared with the
expected price, visual neighbours with their prices, sale-speed rank, the
agent's opinion if it ran. The human validates or rejects (with a reason): that is
the useful alert, and the agent's growing eval set.

Tracking page (`/suivi`): is the collector running, the passes, and all the
scored deals with the agent's opinion, the review and what the market did with them.

    uv run flair review --db data/vinted.sqlite        # http://127.0.0.1:8766
    uv run flair review --host 0.0.0.0                 # also http://<mac>.local:8766 from the local network
"""

import argparse
import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from flair import decisions
from flair.config import Paths
from flair.ingest import store

REASONS = {
    "off_brand": "Hors marque / contrefaçon",
    "defect": "Défaut",
    "not_a_jacket": "Pas une veste à manches",
    "womens": "Veste femme",
    "price": "Prix pas si intéressant",
    "gone": "Déjà partie",
    "other": "Autre",
}
TRACK_H = 48  # histogram of new listings, by hour


class Review(BaseModel):
    decision: str  # valid | reject
    reason: str | None = None
    note: str | None = None


def create_app(
    db: Path, agent_db: Path, images_dir: Path, on_review: Callable[[int, Review], None] | None = None
) -> FastAPI:
    agent = decisions.connect(agent_db)
    app = FastAPI(title="Validation des affaires")
    app.mount("/images", StaticFiles(directory=images_dir), name="images")

    def record(listing_id: int, review: Review) -> None:
        decisions.save_review(agent, listing_id, review.decision, review.reason, review.note)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return (Path(__file__).parent / "static" / "review.html").read_text()

    @app.get("/api/candidates")
    def candidates() -> dict[str, Any]:
        """The shortlist for the review page: each listing with the agent's verdict, what the market did since
        (collector revisits) and its visual neighbours; listings still for sale come first."""
        rows = decisions.shortlist(agent)
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        neighbour_ids = [n["listing_id"] for r in rows for n in json.loads(r["neighbours"])]
        info = store.listing_info(conn, [r["listing_id"] for r in rows] + neighbour_ids)
        market = store.outcomes(conn, "vinted", [r["listing_id"] for r in rows])
        out = []
        for r in rows:
            item = dict(r) | info.get(r["listing_id"], {})
            item["title"] = info.get(r["listing_id"], {}).get("title") or r["title"]
            item["agent"] = json.loads(r["agent"]) if r["agent"] else None
            item["market"] = market.get(r["listing_id"])  # collector revisits: sold, and how fast
            if item["market"]:
                item["state"] = item["market"]["state"]
            item["neighbours"] = [
                n
                | {k: info.get(n["listing_id"], {}).get(k) for k in ("url", "title")}
                | {"photo": (info.get(n["listing_id"], {}).get("photos") or [None])[0]}
                for n in json.loads(r["neighbours"])
            ]
            out.append(item)
        out.sort(key=lambda it: it["state"] in ("sold", "reserved", "gone"))  # still buyable first
        return {"items": out, "reasons": REASONS}

    @app.get("/suivi", response_class=HTMLResponse)
    def track_page() -> str:
        return (Path(__file__).parent / "static" / "suivi.html").read_text()

    @app.get("/api/suivi")
    def track() -> dict[str, Any]:
        """All scored deals (score ≥ 1), with agent opinion, review and what became of them on the market."""
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        now = int(time.time())
        hours = dict(
            conn.execute(
                "SELECT (? - first_seen_at) / 3600, count(*) FROM listings WHERE source = 'vinted' "
                "AND first_seen_at > ? GROUP BY 1",
                (now, now - TRACK_H * 3600),
            )
        )
        collector = {
            "now": now,
            "last_seen": conn.execute("SELECT max(last_seen_at) FROM listings").fetchone()[0],
            "per_hour": [hours.get(h, 0) for h in range(TRACK_H)],
        }  # [0]: the hour that has just elapsed
        rows = [
            dict(r)
            for r in agent.execute(
                """SELECT c.listing_id, c.scored_at, c.first_seen_at, c.brand, c.title, c.price, c.p50, c.deal_score,
                      c.p_sold_1d, c.shortlisted, v.verdict AS agent, r.decision, r.reason, r.note
               FROM candidates c LEFT JOIN verdicts v USING (listing_id) LEFT JOIN reviews r USING (listing_id)
               WHERE c.deal_score >= 1"""
            )
        ]
        ids = [r["listing_id"] for r in rows]
        market = store.outcomes(conn, "vinted", ids)
        urls = (
            dict(
                conn.execute(
                    f"SELECT id, url FROM listings WHERE source = 'vinted' AND id IN ({','.join('?' * len(ids))})", ids
                )
            )
            if ids
            else {}
        )
        for r in rows:
            a = json.loads(r.pop("agent")) if r["agent"] else None
            m = market.get(r["listing_id"], {})
            r |= {
                "verdict": a and a.get("verdict"),
                "url": urls.get(r["listing_id"]),
                "checked": bool(m),
                "state": m.get("state", "active"),
                "sold_within_h": m.get("sold_within_h"),
            }
        passes = [
            {"scored_at": t, "scored": n, "deals": d, "shortlisted": k}
            for t, n, d, k in agent.execute(
                "SELECT scored_at, count(*), sum(deal_score >= 1), sum(shortlisted) FROM candidates GROUP BY scored_at "
                "ORDER BY scored_at DESC"
            )
        ]
        return {"collector": collector, "passes": passes, "rows": rows, "reasons": REASONS}

    @app.post("/api/reviews/{listing_id}")
    def review(listing_id: int, payload: Review) -> dict[str, Any]:
        if payload.decision not in ("valid", "reject"):
            raise HTTPException(422, "décision : valid ou reject")
        if payload.reason is not None and payload.reason not in REASONS:
            raise HTTPException(422, f"raison inconnue : {payload.reason}")
        if not agent.execute("SELECT 1 FROM candidates WHERE listing_id = ?", (listing_id,)).fetchone():
            raise HTTPException(404, f"annonce {listing_id} absente des candidates")
        (on_review or record)(listing_id, payload)
        return {"listing_id": listing_id, "decision": payload.decision}

    @app.delete("/api/reviews/{listing_id}")
    def undo(listing_id: int) -> dict[str, Any]:
        if not decisions.delete_review(agent, listing_id):
            raise HTTPException(404, f"pas de revue pour l'annonce {listing_id}")
        return {"listing_id": listing_id, "decision": None}

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--agent-db", type=Path, default=None, help="default: <db>/../agent.sqlite")
    ap.add_argument("--images", type=Path, default=None, help="default: <db>/../images")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument(
        "--host", default="127.0.0.1", help="0.0.0.0 opens the page to the local network (no password: home only)"
    )
    args = ap.parse_args(argv)
    agent_db = args.agent_db or Paths(args.db).agent_db
    from flair.agent.graph import resume_with_review  # the review resumes the agent's graph when the agent has run

    app = create_app(
        args.db,
        agent_db,
        args.images or Paths(args.db).images,
        on_review=lambda lid, r: resume_with_review(agent_db, lid, r.decision, r.reason, r.note),
    )
    uvicorn.run(app, host=args.host, port=args.port)
