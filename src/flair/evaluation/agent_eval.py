"""Agent eval, question by question: sleeved jacket, brand, defects.

Sets share one format (one listing per line, `gold` field: `sleeves`, `off_brand`,
`defects`, None when the question is not labelled):
- `agent_v1`: the human gold eval_v1 (vests and linings excluded → no sleeves;
  defects seen on photos; brand assumed correct) and 30 "style Barbour" traps
  drawn at random (off brand if the title imitates the declared brand; "Belstaff
  (tipo Barbour)" is a real Belstaff);
- `agent_tbe_v1`: the 96 "Très bon état" of tbe_v1, defects checked on photos.
  Note: tbe_v1 served as dev set for the defect lexicon, so the hints have an advantage there;
- `agent_deals_v1`: 60 real deals (score ≥ 1, replayed passes) drawn at random,
  annotated by Claude on the text alone (`kids` in addition: child's jacket); defects
  visible only on photos are not labelled there. Expected price and neighbours are given
  to the agent, as in production.

    uv run flair eval agent --build
    uv run flair eval agent --set data/eval/agent_v1.jsonl [--no-hints] [--loop]
"""

import argparse
import json
import random
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from flair.agent.decide import defect_alert
from flair.agent.llm import MODEL, ask
from flair.config import Paths
from flair.extract.rules import brand_key, sleeveless

EVAL_DIR = Paths.default().eval
SILVER_DIR = Paths.default().silver
N_TRAPS = 30
USED = (
    EVAL_DIR / "eval_v1.jsonl",
    EVAL_DIR / "dev_v1.jsonl",
    SILVER_DIR / "silver_v1.jsonl",
    SILVER_DIR / "tbe_v1.jsonl",
    SILVER_DIR / "tbe_v2.jsonl",
)
# Trap sampling (frozen); the pipeline uses `rules.imitates`, same idea.
IMITATION = re.compile(
    r"\b(style|type|fa[cç]on|look|inspired|inspir[ée]e?|imitation|replica|r[ée]plique|stile|tipo"
    r"|estilo|stil|like|ähnlich|wie|genre|esprit)\s+(barbour|carhartt|arc.?teryx|belstaff|alpha"
    r"|sandro|a\.?p\.?c|avirex|schott)",
    re.I,
)
QUESTIONS = {
    "sleeves": lambda v: not v["jacket_with_sleeves"],  # alert = not a sleeved jacket
    # model ∪ title rule; on the traps, drawn by that same rule, the second term is a given
    "off_brand": lambda v: v["off_brand"] or v.get("imitation", False) or v.get("brand_mismatch", False),
    "defects": defect_alert,
}
FIELDS = ("listing_id", "niche", "brand", "condition", "size", "title", "price_cents", "description", "photos")


def _jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def trap_gold(title: str, brand: str | None) -> bool | None:
    """Off brand if the title imitates the declared brand; real brand if the title names it
    next to the one it imitates; otherwise unknown."""
    m = IMITATION.search(title)
    if not m:
        return None
    if brand_key(m.group(2)) == brand_key(brand):
        return True
    rest = IMITATION.sub(" ", title)
    return False if brand and brand_key(brand) and re.search(re.escape(brand), rest, re.I) else None


def build(db: Path) -> None:
    """Writes the agent's evaluation sets: `agent_v1` (the annotated eval listings, plus imitation traps
    drawn from the rest of the collection, with photos) and `agent_tbe_v1` ("Très bon état" listings, defects from
    the silver labels)."""
    items = {it["listing_id"]: it for it in _jsonl(EVAL_DIR / "eval_v1.jsonl")}
    rows = []
    for a in _jsonl(EVAL_DIR / "eval_v1.annotations.jsonl"):
        it = items[a["listing_id"]]
        doubt = "ne fait pas de vintage" in a.get("notes", "")
        if a["excluded"]:  # vests, lining; the "asstseries" bomber is a real jacket, with no brand verdict
            gold = {"sleeves": "asstseries" in it["title"].lower(), "off_brand": None, "defects": None}
        else:
            gold = {
                "sleeves": True,
                "off_brand": None if doubt else False,
                "defects": None if a["attributes"]["defects"] is None else bool(a["attributes"]["defects"]),
            }
        rows.append({k: it.get(k) for k in FIELDS} | {"set": "eval_v1", "gold": gold})

    used = {r["listing_id"] for p in USED for r in _jsonl(p)}
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    traps = [
        (i, n, t, b)
        for i, n, t, b in conn.execute("SELECT id, niche, title, brand FROM listings WHERE source = 'vinted'")
        if i not in used and IMITATION.search(t) and trap_gold(t, b) is not None
    ]
    marks = ",".join("?" * len(traps))
    with_photos = {
        i
        for (i,) in conn.execute(
            f"SELECT DISTINCT listing_id FROM item_photos WHERE path IS NOT NULL AND listing_id IN ({marks})",
            [t[0] for t in traps],
        )
    }
    traps = sorted(t for t in traps if t[0] in with_photos)
    for lid, niche, title, brand in random.Random("agent-v1").sample(traps, min(N_TRAPS, len(traps))):
        size, cond, price = conn.execute(
            "SELECT l.size, l.condition, s.price_cents FROM listings l JOIN sightings s "
            "ON s.source = l.source AND s.listing_id = l.id WHERE l.source = 'vinted' "
            "AND l.id = ? LIMIT 1",
            (lid,),
        ).fetchone()
        desc = (conn.execute("SELECT description FROM item_details WHERE listing_id = ?", (lid,)).fetchone() or [""])[0]
        photos = [
            p
            for (p,) in conn.execute(
                "SELECT path FROM item_photos WHERE listing_id = ? AND path IS NOT NULL ORDER BY position", (lid,)
            )
        ]
        rows.append(
            {
                "listing_id": lid,
                "niche": niche,
                "brand": brand,
                "condition": cond,
                "size": size,
                "title": title,
                "price_cents": price,
                "description": desc,
                "photos": photos,
                "set": "traps",
                "gold": {
                    "sleeves": False if sleeveless(title) else None,
                    "off_brand": trap_gold(title, brand),
                    "defects": None,
                },
            }
        )
    (EVAL_DIR / "agent_v1.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    gold = {g["listing_id"]: g for g in _jsonl(SILVER_DIR / "tbe_v1.claude.jsonl")}
    tbe = [
        {k: it.get(k) for k in FIELDS}
        | {
            "set": "tbe_v1",
            "gold": {"sleeves": None, "off_brand": None, "defects": bool(gold[it["listing_id"]]["defects"])},
        }
        for it in _jsonl(SILVER_DIR / "tbe_v1.jsonl")
        if it["listing_id"] in gold and not gold[it["listing_id"]]["excluded"]
    ]
    (EVAL_DIR / "agent_tbe_v1.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tbe))
    print(f"agent_v1: {len(rows)} listings ({len(rows) - len(items)} traps); agent_tbe_v1: {len(tbe)}")


def metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per question: correct alerts (precision), cases found (recall), over the labelled listings."""
    out = {}
    for q, alert in QUESTIONS.items():
        pairs = [
            (r["gold"][q] if q != "sleeves" else not r["gold"][q], alert(r["agent"]))
            for r in rows
            if r["gold"][q] is not None and "error" not in r["agent"]
        ]
        if not pairs:
            continue
        tp = sum(t and f for t, f in pairs)
        out[q] = {
            "n": len(pairs),
            "positives": sum(t for t, _ in pairs),
            "alerts": sum(f for _, f in pairs),
            "recall": tp / max(sum(t for t, _ in pairs), 1),
            "precision": tp / max(sum(f for _, f in pairs), 1),
        }
    return out


def evaluate(
    sample: Path,
    images_dir: Path,
    model: str = MODEL,
    with_hints: bool = True,
    limit: int | None = None,
    loop: bool = False,
    tag: str | None = None,
) -> dict[str, Any]:
    """Runs the agent on a set and prints its metrics against the gold. Each answer is appended to the
    output file as it comes, so an interrupted run resumes where it stopped."""
    items = _jsonl(sample)[:limit]
    run = ask
    if loop:
        from flair.agent.loop import investigate as run
    out_path = EVAL_DIR / (
        f"{sample.stem}.{model.replace(':', '_')}.{'hints' if with_hints else 'nohints'}"
        f"{'.loop' if loop else ''}{'.' + tag if tag else ''}.jsonl"
    )
    done = {r["listing_id"]: r for r in _jsonl(out_path)} if out_path.exists() else {}
    for k, it in enumerate(items, 1):
        if it["listing_id"] in done:
            continue
        listing = {
            "title": it["title"],
            "brand": it.get("brand"),
            "condition": it.get("condition"),
            "size": it.get("size"),
            "price": (it.get("price_cents") or 0) / 100,
            "description": it.get("description"),
        }
        listing |= {k: it[k] for k in ("p50", "low", "neighbours") if it.get(k)}  # real deals: as in production
        t0 = time.monotonic()
        try:
            v = run(listing, [images_dir / p for p in it.get("photos") or []], model, with_hints)
        except Exception as e:
            v = {"error": repr(e)[:300]}
        done[it["listing_id"]] = {
            "listing_id": it["listing_id"],
            "seconds": round(time.monotonic() - t0, 1),
            "agent": v,
        }
        with out_path.open("a") as f:
            f.write(json.dumps(done[it["listing_id"]], ensure_ascii=False) + "\n")
        print(
            f"  [{k}/{len(items)}] {done[it['listing_id']]['seconds']:4.0f} s  {v.get('verdict', 'error'):<10} "
            f"{it['title'][:60]}",
            flush=True,
        )
    rows = [done[it["listing_id"]] | {"gold": it["gold"]} for it in items if it["listing_id"] in done]
    stats = {
        "n": len(rows),
        "errors": sum("error" in r["agent"] for r in rows),
        "seconds_median": sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else 0.0,
        **metrics(rows),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--images", type=Path, default=None, help="default: <db>/../images")
    ap.add_argument("--build", action="store_true", help="build agent_v1 and agent_tbe_v1")
    ap.add_argument("--set", type=Path, default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--no-hints", action="store_true", help="without the lexicon + OCR hints (ablation)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--loop", action="store_true", help="tool-using agent (loop) instead of the single call")
    ap.add_argument("--tag", default=None, help="output file suffix (the code variant to compare)")
    args = ap.parse_args(argv)
    if args.build:
        build(args.db)
    if args.set:
        evaluate(
            args.set,
            args.images or Paths(args.db).images,
            args.model,
            not args.no_hints,
            args.limit,
            args.loop,
            args.tag,
        )
