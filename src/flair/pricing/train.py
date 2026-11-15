"""Stage 3: expected asking price of a jacket, in quantiles (training and evaluation).

Target: log of the asking price at the listing's first appearance. The
sale price is not observable (accepted limit): the model says "what is usually
asked for this jacket", and a deal is a listing clearly below that.

Features: Vinted fields (brand, condition, size, colour), stage 1 (model,
type, material, era, country, defects…), stage 2 (type, material and hood
completed by vision, wear score), and prices drawn from other listings:
visual neighbours of the same brand, price suggested by the title (TF-IDF), price
suggested by the image (ridge on SigLIP).

Protocol: temporal split, we predict listings published after those used for
training. Train / validation (tuning, interval calibration) /
test (looked at once). Republications are grouped and near-identical
visual neighbours (same photos) ignored, so as not to read a listing's price
in its own republication. In the train set, prices drawn from other
listings only look at previous days, as in production.

Two processes: torch and LightGBM each ship their own OpenMP and do not
coexist (segmentation fault). Features are computed and cached
first, then the model trains.

    uv run flair features --db data/vinted.sqlite
    uv run flair price --db data/vinted.sqlite
    uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db   # tracked runs
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from flair.config import Paths
from flair.features import table
from flair.features.table import PRICE_RANGE, SPLIT, Data, split
from flair.pricing import model, targets
from flair.pricing.model import (
    ALPHA,
    IMAGE_ALPHA,
    K_NEIGHBOURS,
    KNN_TEMPERATURE,
    LGB_PARAMS,
    MIN_BRAND,
    MIN_CELL,
    QUANTILES,
    SAME_ITEM,
    TEXT_ALPHA,
    VARIANTS,
    add_derived,
    comparables,
    deal_score,
    knn_condition,
    pinball,
    point_metrics,
    point_scores,
    run,
)
from flair.pricing.targets import FAV_AGE_H, SALE_SPEED, favourites_at, sale_speed, sold_within
from flair.pricing.tracking import experiment

EXPERIMENT = "price_v1"

RIVALS = ("score du modèle", "kNN + état", "comparables", "prix bas")  # competitors' labels
DEAL_BUCKETS = (
    (-np.inf, 0, "au-dessus du médian", "above_median"),
    (0, 0.5, "0-0,5", "0-0.5"),
    (0.5, 1, "0,5-1", "0.5-1"),
    (1, np.inf, "≥ 1 : affaire", "deal"),
)


def track(
    uri: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    variants: dict[str, dict[str, float]],
    report: str,
    res: dict[str, Any],
) -> None:
    """One MLflow run per launch, one child run per variant (same keys: comparable in the UI)."""
    import tempfile

    mlflow = experiment(uri, EXPERIMENT)
    with mlflow.start_run(run_name="test" if "test/median_ape" in metrics else "validation"):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "report.txt")
        for source in (table, model, targets, sys.modules[__name__]):  # the exact code of the run
            mlflow.log_artifact(source.__file__, "code")
        gain = res["models"][0.5].booster_.feature_importance("gain")
        mlflow.log_dict({n: float(g / gain.sum()) for n, g in zip(res["enc"].names, gain)}, "importance_p50.json")
        with tempfile.TemporaryDirectory() as tmp:
            for q, m in res["models"].items():
                m.booster_.save_model(f"{tmp}/lgbm_q{round(q * 100):02d}.txt")
            mlflow.log_artifacts(tmp, "model")
        for variant, scores in variants.items():
            with mlflow.start_run(run_name=variant, nested=True):
                mlflow.log_params({"variant": variant, "dropped": ",".join(sorted(VARIANTS[variant])) or "-"})
                mlflow.log_metrics(scores)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--test", action="store_true", help="évaluer aussi sur le test (une fois, à la fin)")
    ap.add_argument("--mlflow", default=None, help="URI de suivi (défaut : sqlite dans le dossier de la base)")
    ap.add_argument("--no-track", action="store_true", help="ne rien enregistrer dans MLflow")
    args = ap.parse_args(argv)
    cache = Paths(args.db).features_cache

    if not cache.exists():
        raise SystemExit(f"{cache} absent : lancer d'abord flair features")
    blob = cache.read_bytes()
    train, valid, test = split(Data(**pickle.loads(blob)))
    add_derived(train, valid, test)
    lines: list[str] = []
    metrics: dict[str, float] = {}

    def say(line: str) -> None:
        print(line)
        lines.append(line)

    say(f"train {len(train.y)}, validation {len(valid.y)}, test {len(test.y)}")
    evals = [("valid", valid)] + ([("test", test)] if args.test else [])
    titles = {"valid": "validation", "test": "test"}

    for name, d in evals:
        baselines = {
            "global_median": np.full(len(d.y), np.median(train.y)),
            "comparables": comparables(train, d),
            "visual_knn": np.array([r["knn_price"] for r in d.rows]),
        }
        say(f"\n== {titles[name]} : références ==")
        for (key, pred), label in zip(baselines.items(), ("médiane globale", "comparables (repli)", "voisins visuels")):
            say(f"  {label:<21} {point_metrics(d.y, pred)}")
            metrics |= {f"{name}/{key}/{k}": v for k, v in point_scores(d.y, pred).items()}

    results = {name: run(train, valid, test, drop) for name, drop in VARIANTS.items()}
    variants: dict[str, dict[str, float]] = defaultdict(dict)
    for name, d in evals:
        say(f"\n== {titles[name]} : LightGBM quantile ==")
        for variant, res in results.items():
            p = res[name]
            say(
                f"  {variant:<21} {point_metrics(d.y, p[0.5])}  pinball "
                + " / ".join(f"{pinball(d.y, p[q], q):.3f}" for q in QUANTILES)
            )
            variants[variant] |= {f"{name}/{k}": v for k, v in point_scores(d.y, p[0.5]).items()}
            variants[variant] |= {f"{name}/pinball_q{round(q * 100):02d}": pinball(d.y, p[q], q) for q in QUANTILES}
        res = results["complet"]
        p, m = res[name], res["margin"]
        raw = np.mean((d.y >= p[0.1]) & (d.y <= p[0.9]))
        cal = np.mean((d.y >= p[0.1] - m) & (d.y <= p[0.9] + m))
        width = np.median(np.exp(p[0.9] - p[0.1] + 2 * m))
        say(
            f"  intervalle 80 % : couverture brute {raw:.0%}, après CQR {cal:.0%} "
            f"(marge {m:+.3f} en log, rapport haut/bas médian {width:.1f})"
        )
        metrics |= variants["complet"] | {
            f"{name}/coverage_raw": float(raw),
            f"{name}/coverage_cqr": float(cal),
            f"{name}/interval_ratio": float(width),
            "cqr_margin": m,
        }

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    res = results["complet"]
    for name, d in evals:
        p = res[name]
        score = deal_score(d.y, p[0.1] - res["margin"], p[0.5])
        say(f"\n== {titles[name]} : score d'affaire contre liquidité (part vendue) ==")
        for h in (24, 48):
            sold = sold_within(conn, h)
            cells = []
            for lo, hi, label, slug in DEAL_BUCKETS:
                s = [sold[i] for i, v in zip(d.ids, score) if lo <= v < hi and i in sold]
                cells.append(f"{label} {np.mean(s):.0%} (n={len(s)})" if s else f"{label} —")
                if s:
                    metrics[f"{name}/sold{h}h/{slug}"] = float(np.mean(s))
            say(f"  à {h} h : " + " | ".join(cells))
        # The model must do better than "a cheap jacket sells fast" and than the comparables.
        sold = sold_within(conn, 48)
        keep = np.array([i in sold for i in d.ids])
        y48 = [sold[i] for i in d.ids[keep]]
        rivals = {
            "model": score,
            "knn_condition": knn_condition(train, d) - d.y,
            "comparables": comparables(train, d) - d.y,
            "low_price": -d.y,
        }
        aucs = {k: float(roc_auc_score(y48, v[keep])) for k, v in rivals.items()}
        metrics |= {f"{name}/auc_sold48h/{k}": v for k, v in aucs.items()}
        say("  AUC « vendue à 48 h » : " + ", ".join(f"{k} {v:.2f}" for k, v in zip(RIVALS, aucs.values())))

        # Dense validation: favourites at 1 h, known for ~60% of listings (sales: ~10%).
        fav = favourites_at(conn)
        known = np.array([i in fav for i in d.ids])
        f1 = np.array([fav.get(i, np.nan) for i in d.ids])
        sold_known = keep & known
        hot = f1 >= np.percentile(f1[known], 75)
        say(f"\n== {titles[name]} : score d'affaire contre favoris à {FAV_AGE_H} h (n={known.sum()}) ==")
        say(
            f"  les favoris prédisent la vente : AUC « vendue à 48 h » {roc_auc_score(np.array([sold[i] for i in d.ids[sold_known]]), f1[sold_known]):.2f}"
        )
        cells = []
        for lo, hi, label, slug in DEAL_BUCKETS:
            m = known & (score >= lo) & (score < hi)
            cells.append(f"{label} {hot[m].mean():.0%} (n={m.sum()})")
            metrics[f"{name}/hot/{slug}"] = float(hot[m].mean())
        say(f"  part « recherchée » (≥ {np.percentile(f1[known], 75):.0f} favoris) : " + " | ".join(cells))
        aucs = {k: float(roc_auc_score(hot[known], v[known])) for k, v in rivals.items()}
        metrics |= {f"{name}/auc_hot/{k}": v for k, v in aucs.items()}
        say("  AUC « recherchée » : " + ", ".join(f"{k} {v:.2f}" for k, v in zip(RIVALS, aucs.values())))

        # Sale discount: displayed price of sold listings, relative to the predicted median price.
        speed = sale_speed(conn)
        cells = []
        for _, label, slug in SALE_SPEED:
            m = np.array([speed.get(i) == slug for i in d.ids])
            if m.any():
                discount = float(np.exp(np.median(d.y[m] - p[0.5][m])) - 1)
                metrics[f"{name}/price_vs_p50/{slug}"] = discount
                cells.append(f"{label} {discount:+.0%} (n={m.sum()})")
        say("  prix affiché / médiane prédite, selon la vitesse de vente : " + " | ".join(cells))

    gain = res["models"][0.5].booster_.feature_importance("gain")
    say(
        "\nimportance (gain, P50) : "
        + ", ".join(
            f"{n} {g / gain.sum():.0%}" for n, g in sorted(zip(res["enc"].names, gain), key=lambda x: -x[1])[:12]
        )
    )
    if not args.no_track:
        params = {
            "split": "/".join(SPLIT),
            "price_range": "-".join(map(str, PRICE_RANGE)),
            "alpha": ALPHA,
            "k_neighbours": K_NEIGHBOURS,
            "same_item": SAME_ITEM,
            "knn_temperature": KNN_TEMPERATURE,
            "text_alpha": TEXT_ALPHA,
            "image_alpha": IMAGE_ALPHA,
            "min_cell": MIN_CELL,
            "min_brand": MIN_BRAND,
            "n_train": len(train.y),
            "n_valid": len(valid.y),
            "n_test": len(test.y),
            "features_sha256": hashlib.sha256(blob).hexdigest()[:12],
        } | LGB_PARAMS
        track(args.mlflow or Paths(args.db).mlflow_uri, params, metrics, dict(variants), "\n".join(lines), res)
