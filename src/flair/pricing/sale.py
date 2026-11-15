"""Stage 3 bis: probability that a jacket is sold before a horizon (1 and 2 days).

Target: sold (or reserved) at the revisit, among the listings tracked for
liquidity (one per niche group and per cycle, drawn independently of the price).
Main feature: the price relative to the median predicted by stage 3, out of
sample for every listing (train: day by day, from the previous days).
Added: brand, type, condition, photos, publication day.

Curves per brand, for display: logistic on the relative price, bootstrap
intervals, and the price for a 50% chance of selling within a day.

Protocol: trained on the listings of the training period, evaluated on the
validation set (test once, at the end). Reads the stage 3 feature cache.

    uv run flair sale --db data/vinted.sqlite [--test]
"""

from __future__ import annotations

import argparse
import pickle
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from flair.config import Paths
from flair.features import table as T
from flair.pricing import model as M
from flair.pricing import targets, tracking

EXPERIMENT = "sale_v1"
# Horizon → outcomes of targets.SALE_SPEED counted as "sold before".
HORIZONS = {
    "1d": ("sold_30min", "sold_3h", "sold_7h", "sold_1d"),
    "2d": ("sold_30min", "sold_3h", "sold_7h", "sold_1d", "sold_2d"),
}
CAT = ("brand", "garment_type", "material", "group")
NUM = ("rel_price", "p50", "condition", "size", "knn_sim", "wear", "n_photos", "desc_len", "is_pro", "hour", "dow")
LGB_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.02,
    "num_leaves": 7,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "cat_smooth": 20,
    "reg_lambda": 5.0,
}
SEEDS = 5  # mean of 5 seeds: ~1,400 training examples, a single model is unstable
CURVE_BRANDS = ("carhartt", "barbour", "alpha industries", "belstaff", "arc'teryx", "sandro")
CURVE_GRID = (-0.4, -0.2, 0.0, 0.2, 0.4)  # displayed relative price
MIN_CURVE, N_BOOT = 120, 300


def honest_p50(train: T.Data, valid: T.Data, test: T.Data) -> dict[str, np.ndarray]:
    """Predicted median that the model did not see in training. Train: day by day from the previous
    days; validation and test: model fitted on the whole train set. First day without features: NaN."""
    drop = M.VARIANTS["complet"]

    def fit(ref: T.Data):
        keep = ~np.isnan([r["knn_price"] for r in ref.rows])
        if not keep.any():
            return None
        rows = [r for r, k in zip(ref.rows, keep) if k]
        enc = M.Encoder(rows, drop)
        return enc, M.fit_quantiles(enc(rows), ref.y[keep], len(enc.cat), quantiles=(0.5,))[0.5]

    def derive(ref: T.Data, query: T.Data) -> np.ndarray:
        model = fit(ref)
        return np.full((len(query.y), 1), np.nan) if model is None else model[1].predict(model[0](query.rows))[:, None]

    model = fit(train)
    assert model is not None, "train sans variables"
    enc, m = model
    return {
        "train": M.past_only(train, derive, 1)[:, 0],
        "valid": m.predict(enc(valid.rows)),
        "test": m.predict(enc(test.rows)),
    }


def features(d: T.Data, p50: np.ndarray, speed: dict[int, str] | None = None) -> list[dict[str, Any]]:
    """Sale-model features for each listing of `d` (known outcome or None)."""
    out = []
    for i, y, t, r, m in zip(d.ids, d.y, d.t, d.rows, p50):
        dt = datetime.fromtimestamp(int(t))
        out.append(
            r
            | {
                "rel_price": float(y - m),
                "p50": float(m),
                "hour": float(dt.hour),
                "dow": float(dt.weekday()),
                "speed": (speed or {}).get(int(i)),
            }
        )
    return out


def samples(d: T.Data, p50: np.ndarray, speed: dict[int, str]) -> list[dict[str, Any]]:
    """Listings tracked for sale with a predicted median: features + outcome."""
    return [r for r, m in zip(features(d, p50, speed), p50) if r["speed"] and not np.isnan(m)]


def sold_by(rows: list[dict[str, Any]], horizon: str) -> np.ndarray:
    return np.array([r["speed"] in HORIZONS[horizon] for r in rows], dtype=int)


# Discrete-time survival: revisits split time into intervals; an outcome of targets.SALE_SPEED says
# in which interval the jacket left (len(INTERVALS): unsold at 2 days). Recent revisits at 3 h are
# folded into the 30 min - 7 h interval.
INTERVALS = ("30min", "7h", "1d", "2d")
INTERVAL_OF = {"sold_30min": 0, "sold_3h": 1, "sold_7h": 1, "sold_1d": 2, "sold_2d": 3, "unsold_2d": 4}


def person_period(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray]:
    """One row per (listing, interval in which it was still for sale); target: sold in that interval."""
    out, y = [], []
    for r in rows:
        k = INTERVAL_OF[r["speed"]]
        for j in range(min(k, len(INTERVALS) - 1) + 1):
            out.append(r | {"interval": float(j)})
            y.append(int(j == k))
    return out, np.array(y, dtype=int)


class SurvivalModel:
    """P(sold before 30 min, 7 h, 1 d, 2 d): sale hazard per interval (binary LightGBM, the interval as a
    feature), cumulated; the horizons stay consistent with each other."""

    def __init__(self, rows: list[dict[str, Any]]):
        import lightgbm as lgb  # never in the same process as torch

        pp, y = person_period(rows)
        self.enc = M.Encoder(pp, set(), cat=CAT, num=NUM + ("interval",))
        F = self.enc(pp)
        self.models = [
            lgb.LGBMClassifier(random_state=s, verbose=-1, **LGB_PARAMS).fit(
                F, y, categorical_feature=list(range(len(self.enc.cat)))
            )
            for s in range(SEEDS)
        ]

    def __call__(self, rows: list[dict[str, Any]]) -> np.ndarray:
        """(n, len(INTERVALS)): P(sold before each horizon)."""
        hazard = np.array(
            [
                np.mean(
                    [m.predict_proba(self.enc([r | {"interval": float(j)} for r in rows]))[:, 1] for m in self.models],
                    axis=0,
                )
                for j in range(len(INTERVALS))
            ]
        ).T
        return 1 - np.cumprod(1 - hazard, axis=1)


class SaleModel:
    """P(sold before the horizon): binary LightGBM, mean of several seeds."""

    def __init__(self, rows: list[dict[str, Any]], horizon: str):
        import lightgbm as lgb  # never in the same process as torch

        self.enc = M.Encoder(rows, set(), cat=CAT, num=NUM)
        F, y = self.enc(rows), sold_by(rows, horizon)
        self.models = [
            lgb.LGBMClassifier(random_state=s, verbose=-1, **LGB_PARAMS).fit(
                F, y, categorical_feature=list(range(len(self.enc.cat)))
            )
            for s in range(SEEDS)
        ]

    def __call__(self, rows: list[dict[str, Any]]) -> np.ndarray:
        F = self.enc(rows)
        return np.mean([m.predict_proba(F)[:, 1] for m in self.models], axis=0)

    def importance(self) -> dict[str, float]:
        gain = np.sum([m.booster_.feature_importance("gain") for m in self.models], axis=0)
        return {n: float(g / gain.sum()) for n, g in zip(self.enc.names, gain)}


def logistic(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """P(sold) = σ(a + b·x), x = log(price / predicted median)."""
    m = LogisticRegression(C=1e3).fit(x[:, None], y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def brand_curve(x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict[str, Any]:
    """Sale probabilities over CURVE_GRID and relative price for 50%, with 90% intervals (bootstrap)."""
    grid = np.log1p(np.array(CURVE_GRID))
    rng = np.random.default_rng(seed)
    a, b = logistic(x, y)
    boots = np.array([logistic(x[k], y[k]) for k in (rng.integers(0, len(x), len(x)) for _ in range(N_BOOT))])
    proba = 1 / (1 + np.exp(-(boots[:, :1] + boots[:, 1:] * grid)))
    half = np.expm1(-boots[:, 0] / boots[:, 1])
    return {
        "proba": 1 / (1 + np.exp(-(a + b * grid))),
        "proba_ci": np.percentile(proba, [5, 95], axis=0),
        "price_50": float(np.expm1(-a / b)),
        "price_50_ci": np.percentile(half, [5, 95]),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--test", action="store_true", help="évaluer aussi sur le test (une fois, à la fin)")
    ap.add_argument("--mlflow", default=None, help="URI de suivi (défaut : sqlite dans le dossier de la base)")
    ap.add_argument("--no-track", action="store_true")
    args = ap.parse_args(argv)
    cache = Paths(args.db).features_cache
    if not cache.exists():
        raise SystemExit(f"{cache} absent : lancer d'abord flair features")
    train, valid, test = T.split(T.Data(**pickle.loads(cache.read_bytes())))
    M.add_derived(train, valid, test)
    p50 = honest_p50(train, valid, test)
    speed = targets.sale_speed(sqlite3.connect(f"file:{args.db}?mode=ro", uri=True))
    data = {name: samples(d, p50[name], speed) for name, d in (("train", train), ("valid", valid), ("test", test))}
    lines: list[str] = []
    metrics: dict[str, float] = {}

    def say(line: str) -> None:
        print(line)
        lines.append(line)

    say("annonces suivies en vente : " + ", ".join(f"{k} {len(v)}" for k, v in data.items()))
    evals = ["valid"] + (["test"] if args.test else [])
    models = {}
    for h in HORIZONS:
        models[h] = model = SaleModel(data["train"], h)
        y_tr = sold_by(data["train"], h)
        rel_only = LogisticRegression().fit(np.array([[r["rel_price"]] for r in data["train"]]), y_tr)
        for name in evals:
            rows, y = data[name], sold_by(data[name], h)
            preds = {
                "base_rate": np.full(len(y), y_tr.mean()),
                "rel_price": rel_only.predict_proba(np.array([[r["rel_price"]] for r in rows]))[:, 1],
                "model": model(rows),
            }
            say(f"\n== {name} : vendue avant {h} ({y.mean():.0%} des annonces, n={len(y)}) ==")
            for k, p in preds.items():
                auc = roc_auc_score(y, p) if k != "base_rate" else 0.5
                metrics |= {f"{name}/{h}/auc/{k}": float(auc), f"{name}/{h}/brier/{k}": float(brier_score_loss(y, p))}
                say(f"  {k:<10} AUC {auc:.3f}  Brier {brier_score_loss(y, p):.4f}")
            p = preds["model"]
            bins = np.digitize(p, [0.2, 0.35, 0.5, 0.65])
            say(
                "  calibration (prédit → observé) : "
                + " | ".join(
                    f"{p[bins == k].mean():.0%} → {y[bins == k].mean():.0%} (n={np.sum(bins == k)})"
                    for k in range(5)
                    if np.any(bins == k)
                )
            )
    say(
        "\nimportance (gain, 1 jour) : "
        + ", ".join(f"{n} {v:.0%}" for n, v in sorted(models["1d"].importance().items(), key=lambda x: -x[1])[:8])
    )

    # Descriptive curves over all tracked listings (for display, not for selection).
    rows = [r for v in data.values() for r in v]
    x, y, brand = np.array([r["rel_price"] for r in rows]), sold_by(rows, "1d"), np.array([r["brand"] for r in rows])
    say("\n== P(vendue en 1 jour) selon le prix / médiane prédite (toutes périodes, IC 90 % bootstrap) ==")
    say(f"  {'marque':<18} {'n':>5} " + " ".join(f"{f'{g:+.0%}':>15}" for g in CURVE_GRID) + f"  {'prix à 50 %':>18}")
    for b in ("(toutes)", *CURVE_BRANDS):
        m = np.ones(len(x), bool) if b == "(toutes)" else brand == b
        if m.sum() < MIN_CURVE:
            continue
        c = brand_curve(x[m], y[m])
        slug = "all" if b == "(toutes)" else b.replace(" ", "_").replace("'", "")
        metrics[f"curve/{slug}/price_50"] = c["price_50"]
        cells = " ".join(f"{p:>4.0%} [{lo:.0%}-{hi:.0%}]".rjust(15) for p, lo, hi in zip(c["proba"], *c["proba_ci"]))
        say(
            f"  {b:<18} {m.sum():>5} {cells}  {c['price_50']:>+5.0%} [{c['price_50_ci'][0]:+.0%};{c['price_50_ci'][1]:+.0%}]"
        )

    if not args.no_track:
        mlflow = tracking.experiment(args.mlflow or Paths(args.db).mlflow_uri, EXPERIMENT)
        with mlflow.start_run(run_name="test" if args.test else "validation"):
            mlflow.log_params(
                {
                    "split": "/".join(T.SPLIT),
                    "seeds": SEEDS,
                    **{f"n_{k}": len(v) for k, v in data.items()},
                    **LGB_PARAMS,
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.log_text("\n".join(lines), "report.txt")
            mlflow.log_dict(models["1d"].importance(), "importance_1d.json")
            mlflow.log_artifact(__file__, "code")
