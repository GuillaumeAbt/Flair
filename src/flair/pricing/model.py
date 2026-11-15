"""The price model: neighbour and title/image prices, LightGBM quantiles, conformal calibration, deal score.

LightGBM is imported lazily and never in the same process as torch.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from flair.features.table import CATEGORICAL, DERIVED, KNN, NUMERIC, RULE_TWINS, VISION, Data

QUANTILES = (0.1, 0.5, 0.9)
ALPHA = 0.2  # 80% interval
K_NEIGHBOURS = 20
MIN_KNN_BRAND = 2 * K_NEIGHBOURS  # listings of the brand in the train set needed to restrict to it
SAME_ITEM = 0.97  # similarity above which two listings show the same photos
KNN_TEMPERATURE = 0.01  # weighted mean: a neighbour less similar by 0.01 weighs e⁻¹ times less
TEXT_ALPHA, IMAGE_ALPHA = 3.0, 1.0  # regularization of the title and image ridges
MIN_CELL = 10  # comparables: minimum size of a cell before falling back
MIN_BRAND = 20  # rarer brands grouped together

VARIANTS: dict[str, set[str]] = {
    # Columns removed relative to the full model.
    "complet": set(RULE_TWINS.values()),
    "sans vision": VISION,
    "sans usure": set(RULE_TWINS.values()) | {"wear"},
    "sans voisins visuels": set(RULE_TWINS.values()) | set(KNN),
    "sans prix image": set(RULE_TWINS.values()) | {"image_price"},
    "sans prix titre": set(RULE_TWINS.values()) | {"text_price"},
    "sans défauts texte": set(RULE_TWINS.values()) | {"has_defect", "defect"},
    "Vinted seul": set(CATEGORICAL + NUMERIC) - {"group", "brand", "condition", "size", "color", "is_pro", "n_photos"},
}
COMPARABLE_LEVELS = (
    ("brand", "model_line", "garment_type", "condition"),
    ("brand", "model_line"),
    ("brand", "garment_type", "condition"),
    ("brand", "condition"),
    ("brand",),
    ("group",),
)


def knn_price(Xq: np.ndarray, Xr: np.ndarray, yr: np.ndarray, k: int = K_NEIGHBOURS) -> np.ndarray:
    """The k closest visual neighbours in the reference, without near-duplicates
    (the listing itself, its republications): KNN columns (median log-price,
    similarity-weighted mean, mean similarity)."""
    out = np.empty((len(Xq), len(KNN)))
    for s in range(0, len(Xq), 2048):
        sim = Xq[s : s + 2048] @ Xr.T
        sim[sim > SAME_ITEM] = -np.inf
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        ys, ss = yr[idx], np.take_along_axis(sim, idx, 1)
        w = np.exp((ss - ss.max(1, keepdims=True)) / KNN_TEMPERATURE)
        out[s : s + 2048] = np.c_[np.median(ys, 1), (w * ys).sum(1) / w.sum(1), ss.mean(1)]
    return out


def knn_by_brand(
    Xq: np.ndarray,
    bq: list[str | None],
    Xr: np.ndarray,
    br: list[str | None],
    yr: np.ndarray,
    k: int = K_NEIGHBOURS,
    min_brand: int = MIN_KNN_BRAND,
) -> np.ndarray:
    """Visual neighbours taken within the same brand; unknown or too rare brand: the whole reference.
    (Global neighbours are already 91% of the same brand: same error, but readable.)"""
    bq, br = np.array(bq, dtype=object), np.array(br, dtype=object)
    out = np.full((len(Xq), len(KNN)), np.nan)
    for b in set(bq) - {None}:
        ref = br == b
        if ref.sum() >= min_brand:
            q = bq == b
            out[q] = knn_price(Xq[q], Xr[ref], yr[ref], k)
    rest = np.isnan(out[:, 0])
    if rest.any():
        out[rest] = knn_price(Xq[rest], Xr, yr, k)
    return out


def text_price(titles: list[str], y: np.ndarray) -> Callable[[list[str]], np.ndarray]:
    """Price suggested by the title: ridge on character n-grams (brands, models, codes
    and collaborations are written the same in every language) and on words."""
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    model = Ridge(alpha=TEXT_ALPHA).fit(
        hstack([chars.fit_transform(titles), words.fit_transform(titles)]), y - y.mean()
    )
    return lambda t: model.predict(hstack([chars.transform(t), words.transform(t)])) + y.mean()


def image_price(X: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Price suggested by the image: ridge on the SigLIP vector (leather, shearling, cut…)."""
    model = Ridge(alpha=IMAGE_ALPHA).fit(X, y - y.mean())
    return lambda Xq: model.predict(Xq) + y.mean()


def derived(ref: Data, query: Data) -> np.ndarray:
    """DERIVED columns for `query`, learned from the listings of `ref` only."""
    titles = [r["title"] for r in ref.rows]
    return np.c_[
        knn_by_brand(query.X, [r["brand"] for r in query.rows], ref.X, [r["brand"] for r in ref.rows], ref.y),
        text_price(titles, ref.y)([r["title"] for r in query.rows]),
        image_price(ref.X, ref.y)(query.X),
    ]


def past_only(d: Data, derive: Callable[[Data, Data], np.ndarray], width: int) -> np.ndarray:
    """Each day computed from the previous days only; the first day stays empty."""
    days = np.array([datetime.fromtimestamp(int(t)).date() for t in d.t])
    out = np.full((len(d.y), width), np.nan)
    for day in sorted(set(days))[1:]:
        q = days == day
        out[q] = derive(d.take(days < day), d.take(q))
    return out


def knn_condition(train: Data, query: Data) -> np.ndarray:
    """Simple baseline to beat: median of visual neighbours of the same brand and condition (no model)."""
    key = lambda d: [f"{r['brand']}|{r['condition']}" for r in d.rows]
    return knn_by_brand(query.X, key(query), train.X, key(train), train.y)[:, 0]


def comparables(train: Data, query: Data) -> np.ndarray:
    """Median log-price of the training listings of the same cell, falling back
    to wider cells as long as the size is under MIN_CELL."""
    cells = [defaultdict(list) for _ in COMPARABLE_LEVELS]
    for r, y in zip(train.rows, train.y):
        for level, cell in zip(COMPARABLE_LEVELS, cells):
            cell[tuple(r[k] for k in level)].append(y)
    medians = [{k: float(np.median(v)) for k, v in cell.items() if len(v) >= MIN_CELL} for cell in cells]
    fallback = float(np.median(train.y))
    return np.array(
        [
            next(
                (m[key] for level, m in zip(COMPARABLE_LEVELS, medians) if (key := tuple(r[k] for k in level)) in m),
                fallback,
            )
            for r in query.rows
        ]
    )


class Encoder:
    """Feature rows → LightGBM matrix; category vocabulary learned on the train set."""

    def __init__(
        self,
        train_rows: list[dict[str, Any]],
        drop: set[str],
        cat: tuple[str, ...] = CATEGORICAL,
        num: tuple[str, ...] = NUMERIC,
    ):
        self.cat = [c for c in cat if c not in drop]
        self.num = [c for c in num if c not in drop]
        counts: dict[str, dict[Any, int]] = {c: defaultdict(int) for c in self.cat}
        for r in train_rows:
            for c in self.cat:
                if r[c] is not None:
                    counts[c][r[c]] += 1
        self.vocab = {
            c: {
                v: i
                for i, v in enumerate(
                    sorted((v for v, n in counts[c].items() if n >= (MIN_BRAND if c == "brand" else 1)), key=str)
                )
            }
            for c in self.cat
        }

    @property
    def names(self) -> list[str]:
        return self.cat + self.num

    def __call__(self, rows: list[dict[str, Any]]) -> np.ndarray:
        M = np.full((len(rows), len(self.names)), np.nan)
        for i, r in enumerate(rows):
            for j, c in enumerate(self.cat):
                M[i, j] = self.vocab[c].get(r[c], np.nan)
            for j, c in enumerate(self.num, len(self.cat)):
                M[i, j] = np.nan if r[c] is None else float(r[c])
        return M


LGB_PARAMS = {
    "n_estimators": 800,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "cat_smooth": 10,
}


def fit_quantiles(
    F: np.ndarray, y: np.ndarray, n_cat: int, seed: int = 0, quantiles: tuple[float, ...] = QUANTILES
) -> dict[float, Any]:
    import lightgbm as lgb  # never in the same process as torch

    models = {}
    for q in quantiles:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=seed, verbose=-1, **LGB_PARAMS)
        models[q] = m.fit(F, y, categorical_feature=list(range(n_cat)))
    return models


def conformal_margin(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> float:
    """CQR (Romano et al., 2019): widening that guarantees 1 - alpha coverage on
    data exchangeable with the calibration."""
    scores = np.maximum(lo - y, y - hi)
    level = min(1.0, np.ceil((len(y) + 1) * (1 - alpha)) / len(y))
    return float(np.quantile(scores, level, method="higher"))


def pinball(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    d = y - pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def point_scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    ape = np.abs(np.exp(pred - y) - 1)
    return {
        "mae_log": float(np.mean(np.abs(pred - y))),
        "median_ape": float(np.median(ape)),
        "within_20": float(np.mean(ape <= 0.2)),
        "within_50": float(np.mean(ape <= 0.5)),
    }


def point_metrics(y: np.ndarray, pred: np.ndarray) -> str:
    s = point_scores(y, pred)
    return (
        f"MAE log {s['mae_log']:.3f}  erreur médiane {s['median_ape']:.0%}  "
        f"à ±20 % : {s['within_20']:.0%}  à ±50 % : {s['within_50']:.0%}"
    )


def deal_score(y: np.ndarray, low: np.ndarray, p50: np.ndarray) -> np.ndarray:
    """0 at the expected median price, 1 at the calibrated lower bound of the 80% interval;
    above 1, the listing is cheaper than 90% of comparable jackets."""
    return (p50 - y) / np.maximum(p50 - low, 1e-6)


def add_derived(train: Data, *others: Data) -> None:
    """Train: previous days only. Validation, test: the whole train set."""
    values = [(train, past_only(train, derived, len(DERIVED)))] + [(d, derived(train, d)) for d in others]
    for d, v in values:
        for r, row in zip(d.rows, v):
            r.update(zip(DERIVED, map(float, row)))


@dataclass
class Pricer:
    """Price model of a scoring pass, kept so that the price agent can recompute a corrected listing."""

    enc: Encoder
    models: dict[float, Any]
    margin: float  # CQR, in log
    rows: dict[int, dict[str, Any]]  # features of the scored listings, by listing_id
    # Reference listings (before the pass): (brand, title, condition, price €), to search for comparables.
    catalogue: tuple[tuple[str, str, float, float], ...] = ()

    def quote(self, row: dict[str, Any]) -> dict[str, float]:
        """Expected price and calibrated lower bound (€) for a feature row."""
        F = self.enc([row])
        p10, p50 = (float(self.models[q].predict(F)[0]) for q in (0.1, 0.5))
        return {"p50": float(np.exp(p50)), "low": float(np.exp(p10 - self.margin))}


def run(train: Data, valid: Data, test: Data, drop: set[str]) -> dict[str, Any]:
    enc = Encoder(train.rows, drop)
    fit = ~np.isnan([r["knn_price"] for r in train.rows])  # first day: no past, reference only
    models = fit_quantiles(enc(train.rows)[fit], train.y[fit], len(enc.cat))
    pv = {q: m.predict(enc(valid.rows)) for q, m in models.items()}
    pt = {q: m.predict(enc(test.rows)) for q, m in models.items()}
    margin = conformal_margin(pv[0.1], pv[0.9], valid.y)
    return {"enc": enc, "models": models, "valid": pv, "test": pt, "margin": margin}
