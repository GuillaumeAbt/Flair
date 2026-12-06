"""Stage 4, link 2: candidate inspection agent, with human review.

LangGraph graph with three nodes, one thread per listing, saved in SQLite (the
review may arrive hours later):
- `inspect`: a local multimodal LLM (Qwen3-VL 8B under MLX; Ollama as fallback) reads title, description, declared
  condition, photos (cover, label cropped by OCR) and the visual neighbours; it answers factual questions
  (brand, sleeves, defects, consistent condition, two sentences of explanation). A
  second, text-only call picks out the avowed defects (`avowed`): during
  inspection, text drowned among photos is read poorly. The
  verdict (deal / doubtful / reject) is computed in code from these
  facts. Text calls run first for the whole shortlist (instruction
  cache); an avowed defect or an imitation in the title decides without photos. If the sheet leaves
  "deal", the price is re-checked and explained in code (`price_check.py`): the search by model, already
  applied at scoring, and where the gap comes from;
- `review`: interrupt, waiting for the decision taken on the review page;
- `record`: stores the review together with the agent's verdict (a growing eval set).

Local model, no paid LLM: Qwen3-VL 8B reads the images under MLX (`mlx_vision`), with Ollama as fallback when an
MLX answer is unreadable. The prompt receives hints from the earlier stages: avowed defects spotted by the lexicon,
label text read by OCR. Question-by-question eval: `evaluation/agent_eval.py`. Module map: `checks` (answers), `prompts`, `pictures`,
`llm` (calls), `decide` (verdict in code), `graph`, `loop` (tool-using variant), `price_check`.

    uv run flair agent --db data/vinted.sqlite                 # inspect the shortlist
"""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from flair import decisions
from flair.agent import llm
from flair.agent.graph import build, load_pricer, thread
from flair.agent.llm import ENGINE, MODEL
from flair.config import Paths
from flair.ingest.store import listing_info


def inspect_shortlist(
    db: Path,
    agent_db: Path,
    images_dir: Path,
    model: str = MODEL,
    limit: int | None = None,
    loop: bool = False,
    engine: str = ENGINE,
) -> None:
    """Runs the agent on the shortlisted listings still for sale and not yet inspected. The admitted defects
    of every listing are read first, then the photos listing by listing: each series keeps its instructions in the
    model's cache."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    store = decisions.connect(agent_db)
    pricer = load_pricer(agent_db)
    graph = build(agent_db, model, loop, pricer, engine)
    todo = [
        r
        for r in decisions.shortlist(store)
        if r["agent"] is None
        and r["state"] not in ("sold", "reserved", "gone")
        and not graph.get_state(thread(r["listing_id"])).values
    ][:limit]
    neighbours = {r["listing_id"]: json.loads(r["neighbours"]) for r in todo}
    info = listing_info(
        conn, [r["listing_id"] for r in todo] + [n["listing_id"] for ns in neighbours.values() for n in ns]
    )
    print(f"{len(todo)} candidates to inspect with {model} ({engine} for the photos)")
    listings = {}
    for r in todo:
        lid = r["listing_id"]
        listings[lid] = (
            dict(r)
            | info.get(lid, {})
            | {
                "neighbours": [
                    n | {k: info.get(n["listing_id"], {}).get(k) for k in ("title", "condition")}
                    for n in neighbours[lid]
                ]
            }
        )
        listings[lid].pop("agent", None)
    # All text calls first, then all inspections: each series finds its instructions in
    # Ollama's cache. A failure here sends the text call back to the inspection.
    t0 = time.monotonic()
    for lid, listing in listings.items():
        try:
            listing["avowed"] = [d.model_dump(mode="json") for d in llm.avowed(listing, model, engine)]
        except Exception:
            pass
    print(f"  admitted defects read in {time.monotonic() - t0:.0f} s")
    for k, r in enumerate(todo, 1):
        lid = r["listing_id"]
        listing = listings[lid]
        t0 = time.monotonic()
        state = graph.invoke(
            {
                "listing_id": lid,
                "listing": listing,
                "photos": [str(images_dir / p) for p in info.get(lid, {}).get("photos", [])],
            },
            thread(lid),
        )
        v = state.get("verdict")
        print(
            f"  [{k}/{len(todo)}] {time.monotonic() - t0:4.0f} s  {(v or {}).get('verdict', 'erreur'):<10} "
            f"{r['price']:>5.0f} € / {r['p50']:>4.0f} €  {listing.get('title', '')[:55]}"
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--agent-db", type=Path, default=None, help="default: <db>/../agent.sqlite")
    ap.add_argument("--images", type=Path, default=None, help="default: <db>/../images")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--loop", action="store_true", help="tool-using agent (loop) instead of the single call")
    ap.add_argument("--engine", choices=("mlx", "ollama"), default=ENGINE, help="engine for the photo inspection")
    args = ap.parse_args(argv)
    images = args.images or Paths(args.db).images
    inspect_shortlist(
        args.db, args.agent_db or Paths(args.db).agent_db, images, args.model, args.limit, args.loop, args.engine
    )
