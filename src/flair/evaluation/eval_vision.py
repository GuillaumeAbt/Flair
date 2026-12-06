"""Stage 2 evaluation: trains the vision heads and measures them on the silver set, then (once) on the gold.

uv run flair eval vision --db data/vinted.sqlite
"""

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from flair.config import Paths
from flair.evaluation.evaluate import load_truths
from flair.extract.labels import weak
from flair.extract.rules import extract
from flair.features import embed
from flair.features.vision import THRESHOLDS, Head, ZeroShot, fit_heads, fuse, to_text, train_wear
from flair.ingest.population import GROUPS, load_population
from flair.schema import JacketAttributes


def accuracy(pred: dict[int, Any], gold: dict[int, JacketAttributes], field: str) -> tuple[int, int, int]:
    """(correct, verifiable predicted, labelled)."""
    ok = n = 0
    for i, g in gold.items():
        truth = getattr(g, field)
        if truth is None or pred.get(i) is None:
            continue
        n += 1
        ok += pred[i] == truth
    return ok, n, sum(getattr(g, field) is not None for g in gold.values())


def load(conn: sqlite3.Connection, emb: sqlite3.Connection, exclude: set[int]):
    pop = [c for c in load_population(conn, set(GROUPS)) if c.listing_id not in exclude]
    ids, X = embed.listing_vectors(emb, "vinted", "siglip2", [c.listing_id for c in pop])
    by_id = {c.listing_id: c for c in pop}
    return ids, X, [weak(to_text(by_id[i])) for i in ids], [by_id[i].condition for i in ids]


def evaluate_split(
    name: str,
    rows: list[dict],
    gold: dict[int, JacketAttributes],
    emb: sqlite3.Connection,
    heads: dict[str, Head | ZeroShot],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Accuracy on one labelled split of the rules alone, the fusion and vision alone, field by field;
    printed and returned."""
    ids, X = embed.listing_vectors(emb, "vinted", "siglip2", [r["listing_id"] for r in rows])
    by_id = {r["listing_id"]: r for r in rows}
    report: dict[str, Any] = {}
    for field, head in heads.items():
        preds, confs = head.predict(X)
        rule_pred, fused = {}, {}
        for i, p, c in zip(ids, preds, confs):
            item = to_text(by_id[i])
            e = extract(item)
            via = weak(item).get(field, (None, None))[1]
            rule_pred[i] = getattr(e.attributes, field)
            fused[i] = fuse(field, e.attributes, via, p, float(c), thresholds[field])
        report[field] = {
            "rules": accuracy(rule_pred, gold, field),
            "fusion": accuracy(fused, gold, field),
            "vision alone": accuracy(dict(zip(ids, preds)), gold, field),
        }
    print(f"\n== {name} ({len(ids)} listings encoded) ==")
    for field, r in report.items():
        cells = "  ".join(
            f"{k}: {ok}/{n} right ({ok / n:.0%} prec., cov. {n}/{lab})" if n else f"{k}: —"
            for k, (ok, n, lab) in r.items()
        )
        print(f"  {field:<13} {cells}")
    return report


def evaluate_wear(
    rows: list[dict], gold: dict[int, JacketAttributes], emb: sqlite3.Connection, model: LogisticRegression
) -> None:
    """AUC of the wear score against "at least one defect", over the whole set and among the "Très bon état" listings."""
    ids, X = embed.listing_vectors(emb, "vinted", "siglip2", [r["listing_id"] for r in rows])
    condition = {r["listing_id"]: r.get("condition") for r in rows}
    scored = [
        (s, bool(gold[i].defects), condition[i])
        for i, s in zip(ids, model.predict_proba(X)[:, 1])
        if i in gold and gold[i].defects is not None
    ]
    for name, sub in (("all", scored), ("« Très bon état »", [x for x in scored if x[2] == "Très bon état"])):
        y = [d for _, d, _ in sub]
        auc = f"AUC {roc_auc_score(y, [s for s, _, _ in sub]):.2f}" if 0 < sum(y) < len(y) else "AUC —"
        print(f"  wear ({name}): {auc} ({len(sub)} listings, {sum(y)} with a defect)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--emb", type=Path, default=None)
    ap.add_argument("--text-weight", type=float, default=0.5, help='weight of the type\'s "text" labels')
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--test", action="store_true", help="also score the gold set (once, at the end)")
    args = ap.parse_args(argv)
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    emb = embed.connect(args.emb or Paths(args.db).embeddings)
    paths = Paths(args.db)
    eval_rows = [json.loads(l) for l in (paths.eval / "eval_v1.jsonl").read_text().splitlines()]
    dev_rows = [json.loads(l) for l in (paths.eval / "dev_v1.jsonl").read_text().splitlines()]
    silver_rows = [json.loads(l) for l in (paths.silver / "silver_v1.jsonl").read_text().splitlines()]
    exclude = {r["listing_id"] for r in eval_rows + dev_rows + silver_rows}

    ids, X, labels, conditions = load(conn, emb, exclude)
    print(f"training: {len(ids)} listings encoded")
    heads = fit_heads(X, labels, args.text_weight, args.C)

    silver = {
        r["listing_id"]: JacketAttributes.model_validate(r["attributes"])
        for r in map(json.loads, (paths.silver / "silver_v1.claude.jsonl").read_text().splitlines())
        if not r["excluded"]
    }
    wear = train_wear(X, conditions, args.C)
    evaluate_split("validation (silver)", silver_rows, silver, emb, heads, THRESHOLDS)
    evaluate_wear(silver_rows, silver, emb, wear)
    if args.test:
        gold = load_truths(paths.eval / "eval_v1.annotations.jsonl")
        evaluate_split("test (gold humain)", eval_rows, gold, emb, heads, THRESHOLDS)
        evaluate_wear(eval_rows, gold, emb, wear)
