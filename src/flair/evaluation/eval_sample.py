"""Draw of the annotation sets: eval (100) and dev (15), disjoint.

Population: listings of the selected niches whose page was visited while
they were online, with at least one photo downloaded. No filter
on the description: empty or short descriptions are part of reality.

Stratification: quotas per niche (and per brand for multi-brand
niches), then proportional allocation by condition (at least 1 per condition
present). Duplicates (same normalized title and same price) excluded. Deterministic
draw: rank = hash(seed, id).

The dev set is used to tune the extraction prompt; the eval set is
never looked at meanwhile.

    uv run flair eval sample --db data/vinted.sqlite --out data/eval
"""

import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from flair.config import Paths
from flair.ingest.population import Candidate, load_population
from flair.text import normalize

MIN_CELL = 3  # a condition is only guaranteed if it has at least 3 candidates

# Quotas per block. Key: (niche or group prefix, normalized brand or None).
# Heritage: one sub-query per brand, so the block is the sub-niche.
EVAL_QUOTAS = {"carhartt": 30, "barbour": 25, "heritage": 25, "premium_eu": 20}
# Groups whose brands are drawn in equal shares (models specific to each
# brand); the others pro rata, at least 1 per brand.
EQUAL_BLOCKS = {"heritage"}
DEV_QUOTAS = {"carhartt": 4, "barbour": 4, "heritage": 4, "premium_eu": 3}


def rank(seed: str, listing_id: int) -> str:
    return hashlib.sha256(f"{seed}:{listing_id}".encode()).hexdigest()


def allocate(total: int, sizes: dict[str, int], min_size: int = MIN_CELL) -> dict[str, int]:
    """Allocates `total` among cells pro rata to their size (largest
    remainders), with at least 1 per cell of size ≥ `min_size` if possible, and
    never more than the cell's size."""
    keys = [k for k, n in sizes.items() if n > 0]
    alloc = {k: 0 for k in sizes}
    if not keys or total <= 0:
        return alloc
    total = min(total, sum(sizes[k] for k in keys))
    guaranteed = sorted((k for k in keys if sizes[k] >= min_size), key=lambda k: -sizes[k])
    for k in guaranteed[:total]:
        alloc[k] = 1
    while sum(alloc.values()) < total:
        rest = total - sum(alloc.values())
        free = [k for k in keys if alloc[k] < sizes[k]]
        pool = sum(sizes[k] for k in free)
        shares = {k: rest * sizes[k] / pool for k in free}
        floors = {k: min(int(shares[k]), sizes[k] - alloc[k]) for k in free}
        if sum(floors.values()) == 0:
            # Largest remainders: one unit at a time.
            k = max(free, key=lambda k: (shares[k] - int(shares[k]), sizes[k]))
            alloc[k] += 1
        else:
            for k in free:
                alloc[k] += floors[k]
    return alloc


def allocate_equal(total: int, sizes: dict[str, int]) -> dict[str, int]:
    """Equal shares (round robin), capped by the size of each cell."""
    alloc = {k: 0 for k in sizes}
    total = min(total, sum(sizes.values()))
    while sum(alloc.values()) < total:
        for k in sorted(sizes, key=lambda k: -sizes[k]):
            if alloc[k] < sizes[k] and sum(alloc.values()) < total:
                alloc[k] += 1
    return alloc


def dedupe(cands: list[Candidate], seed: str) -> list[Candidate]:
    """Keeps one representative per (normalized title, price): republications."""
    best: dict[tuple[str, int], Candidate] = {}
    for c in cands:
        key = (" ".join(c.title.casefold().split()), c.price_cents)
        if key not in best or rank(seed, c.listing_id) < rank(seed, best[key].listing_id):
            best[key] = c
    return list(best.values())


def blocks(cands: list[Candidate]) -> dict[str, list[Candidate]]:
    """Block = sub-niche for multi-query groups (heritage), brand
    for premium_eu, otherwise the niche."""
    out: dict[str, list[Candidate]] = defaultdict(list)
    for c in cands:
        if ":" in c.niche:
            out[c.niche].append(c)
        elif c.group == "premium_eu":
            out[f"premium_eu:{normalize(c.brand or '?')}"].append(c)
        else:
            out[c.niche].append(c)
    return out


def draw(
    cands: list[Candidate], quotas: dict[str, int], seed: str, exclude: frozenset[int] | set[int] = frozenset()
) -> list[Candidate]:
    """Stratified draw: each group's quota is split over its blocks (equally or in proportion), then over
    conditions; within a cell, listings come in a seeded order, so the draw is reproducible."""
    pool = [c for c in cands if c.listing_id not in exclude]
    by_block = blocks(pool)
    picked: list[Candidate] = []
    for group, quota in quotas.items():
        group_blocks = {b: cs for b, cs in by_block.items() if b.split(":", 1)[0] == group}
        sizes = {b: len(cs) for b, cs in group_blocks.items()}
        per_block = allocate_equal(quota, sizes) if group in EQUAL_BLOCKS else allocate(quota, sizes, min_size=1)
        for b, n in per_block.items():
            by_cond: dict[str, list[Candidate]] = defaultdict(list)
            for c in group_blocks[b]:
                by_cond[c.condition or "?"].append(c)
            per_cond = allocate(n, {k: len(v) for k, v in by_cond.items()})
            for cond, k in per_cond.items():
                picked += sorted(by_cond[cond], key=lambda c: rank(seed, c.listing_id))[:k]
    return sorted(picked, key=lambda c: (c.group, c.niche, c.listing_id))


def write(path: Path, items: list[Candidate]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for c in items:
            f.write(json.dumps(asdict(c) | {"group": c.group}, ensure_ascii=False) + "\n")


def summary(name: str, items: list[Candidate]) -> list[str]:
    """Markdown summary of a drawn set: listings per block with their conditions, and how many have no usable
    description."""
    lines = [f"## {name} ({len(items)} listings)", "", "| Block | n | Conditions |", "|---|---|---|"]
    by_block = blocks(items)
    for b in sorted(by_block):
        conds = defaultdict(int)
        for c in by_block[b]:
            conds[c.condition or "?"] += 1
        lines.append(
            f"| {b} | {len(by_block[b])} | "
            + ", ".join(f"{k} {v}" for k, v in sorted(conds.items(), key=lambda kv: -kv[1]))
            + " |"
        )
    no_desc = sum(1 for c in items if not c.description or len(c.description.strip()) < 30)
    lines += ["", f"Descriptions empty or < 30 characters: {no_desc}.", ""]
    return lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--out", type=Path, default=Paths.default().eval)
    ap.add_argument("--seed", default="eval-v1")
    ap.add_argument("--version", default="v1")
    args = ap.parse_args(argv)

    eval_path = args.out / f"eval_{args.version}.jsonl"
    if eval_path.exists():
        raise SystemExit(f"{eval_path} already exists: an eval set is never drawn again (change --version).")
    args.out.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    pop = dedupe(load_population(conn, set(EVAL_QUOTAS)), args.seed)
    eval_set = draw(pop, EVAL_QUOTAS, args.seed)
    dev_set = draw(pop, DEV_QUOTAS, args.seed + "-dev", exclude={c.listing_id for c in eval_set})

    write(eval_path, eval_set)
    write(args.out / f"dev_{args.version}.jsonl", dev_set)
    manifest = {
        "version": args.version,
        "seed": args.seed,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "population": len(pop),
        "eval": len(eval_set),
        "dev": len(dev_set),
        "quotas_eval": EVAL_QUOTAS,
        "quotas_dev": DEV_QUOTAS,
        "criteria": "kept niches; page visited online; ≥ 1 photo; title+price duplicates left out",
    }
    (args.out / f"manifest_{args.version}.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    report = [f"# Annotation sets {args.version}", "", f"Population: {len(pop)} listings.", ""]
    report += summary("Eval", eval_set) + summary("Dev", dev_set)
    (args.out / f"sample_{args.version}.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
