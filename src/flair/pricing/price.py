"""Stage 3: expected asking price of a jacket, in quantiles.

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

    uv run python -m flair.pricing.price --db data/vinted.sqlite --features
    uv run python -m flair.pricing.price --db data/vinted.sqlite
    uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db   # tracked runs
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from flair.config import Paths
from flair.extract.labels import weak
from flair.extract.rules import brand_key, extract, sleeveless
from flair.features import embed, vision
from flair.ingest.population import GROUPS, Candidate, load_population
from flair.text import normalize

PRICE_RANGE = (5, 3000)  # €; outside: swap or fanciful prices
SPLIT = ("2026-10-29", "2026-10-31")  # train < Oct 29 ≤ validation < Oct 31 ≤ test
QUANTILES = (0.1, 0.5, 0.9)
ALPHA = 0.2  # 80% interval
CONDITION = {"Satisfaisant": 0, "Bon état": 1, "Très bon état": 2, "Neuf sans étiquette": 3, "Neuf avec étiquette": 4}
SIZES = ("XS", "S", "M", "L", "XL", "XXL", "XXXL", "4XL", "5XL", "6XL", "7XL")
K_NEIGHBOURS = 20
MIN_KNN_BRAND = 2 * K_NEIGHBOURS  # listings of the brand in the train set needed to restrict to it
SAME_ITEM = 0.97  # similarity above which two listings show the same photos
KNN_TEMPERATURE = 0.01  # weighted mean: a neighbour less similar by 0.01 weighs e⁻¹ times less
TEXT_ALPHA, IMAGE_ALPHA = 3.0, 1.0  # regularization of the title and image ridges
MIN_CELL = 10  # comparables: minimum size of a cell before falling back
MIN_BRAND = 20  # rarer brands grouped together
EXPERIMENT = "price_v1"

CATEGORICAL = ("group", "brand", "model_line", "garment_type", "material", "color", "era", "made_in", "lining",
               "defect", "motivation", "garment_type_rule", "material_rule")
NUMERIC = ("condition", "size", "is_pro", "hooded", "hooded_rule", "vintage", "reworked", "collab", "has_defect",
           "pit_to_pit_cm", "n_photos", "desc_len", "wear", "knn_price", "knn_w", "knn_sim", "text_price",
           "image_price")
KNN = ("knn_price", "knn_w", "knn_sim")  # median, mean weighted by similarity, mean similarity
DERIVED = KNN + ("text_price", "image_price")  # drawn from other listings
VISION = {"garment_type", "material", "hooded", "wear", "image_price", *KNN}
RULE_TWINS = {"garment_type": "garment_type_rule", "material": "material_rule", "hooded": "hooded_rule"}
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
COMPARABLE_LEVELS = (("brand", "model_line", "garment_type", "condition"), ("brand", "model_line"),
                     ("brand", "garment_type", "condition"), ("brand", "condition"), ("brand",), ("group",))


@dataclass
class Data:
    ids: np.ndarray
    t: np.ndarray
    y: np.ndarray  # log of the price in €
    rows: list[dict[str, Any]]
    X: np.ndarray  # SigLIP vectors, one row per listing

    def take(self, mask: np.ndarray) -> Data:
        return Data(self.ids[mask], self.t[mask], self.y[mask], [r for r, m in zip(self.rows, mask) if m], self.X[mask])


def repost_key(c: Candidate) -> tuple:
    desc = normalize(c.description or "")
    return (brand_key(c.brand) or c.brand, desc[:300]) if len(desc) >= 40 else (normalize(c.title), c.price_cents)


def dedupe_reposts(cands: list[Candidate]) -> list[Candidate]:
    """A republished listing (same description, or same title and price) counts once: the first."""
    first: dict[tuple, Candidate] = {}
    for c in sorted(cands, key=lambda c: c.first_seen_at):
        first.setdefault(repost_key(c), c)
    return list(first.values())


def size_rank(size: str | None) -> float:
    return float(SIZES.index(size)) if size in SIZES else np.nan


def features(c: Candidate, attrs, fused: dict[str, Any], is_pro: bool) -> dict[str, Any]:
    defects = attrs.defects
    return {
        "group": c.group, "brand": normalize(c.brand or "") or None,
        "model_line": attrs.model_line, "era": attrs.era, "made_in": attrs.made_in, "lining": attrs.lining,
        "garment_type": fused["garment_type"], "material": fused["material"], "hooded": fused["hooded"],
        "garment_type_rule": attrs.garment_type, "material_rule": attrs.material, "hooded_rule": attrs.hooded,
        "color": (c.attributes.get("color") or "").split(",")[0].strip() or None,
        "condition": CONDITION.get(c.condition or "", np.nan), "size": size_rank(c.size), "is_pro": is_pro,
        "vintage": attrs.vintage, "reworked": attrs.reworked, "collab": attrs.collab is not None,
        "has_defect": None if defects is None else bool(defects), "defect": defects[0] if defects else None,
        "motivation": attrs.seller_motivation, "pit_to_pit_cm": attrs.pit_to_pit_cm,
        "n_photos": len(c.photos), "desc_len": len(c.description or ""),
        "title": f"{c.brand or ''} {c.title}",  # for the title-suggested price, not a column
    }


def build(conn: sqlite3.Connection, emb: sqlite3.Connection) -> Data:
    lo, hi = PRICE_RANGE
    pop = [c for c in load_population(conn, set(GROUPS)) if lo * 100 <= c.price_cents <= hi * 100]
    pop = dedupe_reposts(pop)
    ids, X = embed.listing_vectors(emb, "vinted", "siglip2", [c.listing_id for c in pop])
    by_id = {c.listing_id: c for c in pop}
    cands = [by_id[i] for i in ids]
    _, cover = embed.listing_vectors(emb, "vinted", "siglip2", ids, cover=True)
    keep = vision.in_scope(cover, embed.HFEncoder("siglip2")) & ~np.array([sleeveless(c.title) for c in cands])
    print(f"{len(cands)} annonces ({lo}-{hi} €, republications regroupées, photos encodées), "
          f"dont {np.sum(~keep)} hors périmètre (gilets, objets) écartées")
    cands, ids, X = [c for c, k in zip(cands, keep) if k], [i for i, k in zip(ids, keep) if k], X[keep]
    texts = [vision.to_text(c) for c in cands]
    labels = [weak(t) for t in texts]
    heads = vision.fit_heads(X, labels)
    preds = {f: h.predict(X) for f, h in heads.items()}
    wear = vision.train_wear(X, [c.condition for c in cands]).predict_proba(X)[:, 1]
    pro = dict(conn.execute("SELECT id, is_pro FROM listings WHERE source = 'vinted'"))
    rows = []
    for n, (c, t, lab) in enumerate(zip(cands, texts, labels)):
        attrs = extract(t).attributes
        fused = {f: vision.fuse(f, attrs, lab.get(f, (None, None))[1], preds[f][0][n], float(preds[f][1][n]),
                                vision.THRESHOLDS[f]) for f in heads}
        rows.append(features(c, attrs, fused, bool(pro.get(c.listing_id))) | {"wear": float(wear[n])})
    return Data(np.array(ids), np.array([c.first_seen_at for c in cands]),
                np.log(np.array([c.price_cents for c in cands]) / 100), rows, X)


def split(d: Data) -> tuple[Data, Data, Data]:
    a, b = (datetime.fromisoformat(s).timestamp() for s in SPLIT)
    return d.take(d.t < a), d.take((d.t >= a) & (d.t < b)), d.take(d.t >= b)


def knn_price(Xq: np.ndarray, Xr: np.ndarray, yr: np.ndarray, k: int = K_NEIGHBOURS) -> np.ndarray:
    """The k closest visual neighbours in the reference, without near-duplicates
    (the listing itself, its republications): KNN columns (median log-price,
    similarity-weighted mean, mean similarity)."""
    out = np.empty((len(Xq), len(KNN)))
    for s in range(0, len(Xq), 2048):
        sim = Xq[s:s + 2048] @ Xr.T
        sim[sim > SAME_ITEM] = -np.inf
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        ys, ss = yr[idx], np.take_along_axis(sim, idx, 1)
        w = np.exp((ss - ss.max(1, keepdims=True)) / KNN_TEMPERATURE)
        out[s:s + 2048] = np.c_[np.median(ys, 1), (w * ys).sum(1) / w.sum(1), ss.mean(1)]
    return out


def knn_by_brand(Xq: np.ndarray, bq: list[str | None], Xr: np.ndarray, br: list[str | None], yr: np.ndarray,
                 k: int = K_NEIGHBOURS, min_brand: int = MIN_KNN_BRAND) -> np.ndarray:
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
    model = Ridge(alpha=TEXT_ALPHA).fit(hstack([chars.fit_transform(titles), words.fit_transform(titles)]), y - y.mean())
    return lambda t: model.predict(hstack([chars.transform(t), words.transform(t)])) + y.mean()


def image_price(X: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Price suggested by the image: ridge on the SigLIP vector (leather, shearling, cut…)."""
    model = Ridge(alpha=IMAGE_ALPHA).fit(X, y - y.mean())
    return lambda Xq: model.predict(Xq) + y.mean()


def derived(ref: Data, query: Data) -> np.ndarray:
    """DERIVED columns for `query`, learned from the listings of `ref` only."""
    titles = [r["title"] for r in ref.rows]
    return np.c_[knn_by_brand(query.X, [r["brand"] for r in query.rows], ref.X, [r["brand"] for r in ref.rows], ref.y),
                 text_price(titles, ref.y)([r["title"] for r in query.rows]), image_price(ref.X, ref.y)(query.X)]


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
    return np.array([next((m[key] for level, m in zip(COMPARABLE_LEVELS, medians)
                           if (key := tuple(r[k] for k in level)) in m), fallback) for r in query.rows])


class Encoder:
    """Feature rows → LightGBM matrix; category vocabulary learned on the train set."""

    def __init__(self, train_rows: list[dict[str, Any]], drop: set[str],
                 cat: tuple[str, ...] = CATEGORICAL, num: tuple[str, ...] = NUMERIC):
        self.cat = [c for c in cat if c not in drop]
        self.num = [c for c in num if c not in drop]
        counts: dict[str, dict[Any, int]] = {c: defaultdict(int) for c in self.cat}
        for r in train_rows:
            for c in self.cat:
                if r[c] is not None:
                    counts[c][r[c]] += 1
        self.vocab = {c: {v: i for i, v in enumerate(sorted((v for v, n in counts[c].items()
                                                              if n >= (MIN_BRAND if c == "brand" else 1)), key=str))}
                      for c in self.cat}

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


LGB_PARAMS = {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "cat_smooth": 10}


def fit_quantiles(F: np.ndarray, y: np.ndarray, n_cat: int, seed: int = 0,
                  quantiles: tuple[float, ...] = QUANTILES) -> dict[float, Any]:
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
    return {"mae_log": float(np.mean(np.abs(pred - y))), "median_ape": float(np.median(ape)),
            "within_20": float(np.mean(ape <= 0.2)), "within_50": float(np.mean(ape <= 0.5))}


def point_metrics(y: np.ndarray, pred: np.ndarray) -> str:
    s = point_scores(y, pred)
    return (f"MAE log {s['mae_log']:.3f}  erreur médiane {s['median_ape']:.0%}  "
            f"à ±20 % : {s['within_20']:.0%}  à ±50 % : {s['within_50']:.0%}")


def deal_score(y: np.ndarray, low: np.ndarray, p50: np.ndarray) -> np.ndarray:
    """0 at the expected median price, 1 at the calibrated lower bound of the 80% interval;
    above 1, the listing is cheaper than 90% of comparable jackets."""
    return (p50 - y) / np.maximum(p50 - low, 1e-6)


RIVALS = ("score du modèle", "kNN + état", "comparables", "prix bas")  # competitors' labels
DEAL_BUCKETS = ((-np.inf, 0, "au-dessus du médian", "above_median"), (0, 0.5, "0-0,5", "0-0.5"),
                (0.5, 1, "0,5-1", "0.5-1"), (1, np.inf, "≥ 1 : affaire", "deal"))


FAV_AGE_H = 1  # beyond this, the listing leaves the "new" pages and is hardly sampled any more


def favourites_at(conn: sqlite3.Connection, hours: float = FAV_AGE_H) -> dict[int, int]:
    """Favourites of a listing `hours` h after its first appearance: last reading before that age,
    if it dates from at least 70% of that age. Promoted listings excluded (paid exposure)."""
    seen: dict[int, tuple[float, int]] = {}
    promoted: set[int] = set()
    for lid, age, fav, promo in conn.execute(
            "SELECT s.listing_id, (s.seen_at - l.first_seen_at) / 3600.0, s.favourites, "
            "s.is_promoted OR l.first_seen_promoted FROM sightings s "
            "JOIN listings l ON l.source = s.source AND l.id = s.listing_id WHERE s.source = 'vinted'"):
        if promo:
            promoted.add(lid)
        if age <= hours and (lid not in seen or age > seen[lid][0]):
            seen[lid] = (age, fav)
    return {lid: fav for lid, (age, fav) in seen.items() if age >= 0.7 * hours and lid not in promoted}


# Sale speed: first revisit horizon at which the listing is sold (horizon 0: review ~30 min later;
# 2 h: only for listings tracked at that horizon).
SALE_SPEED = ((0, "vendue < 30 min", "sold_30min"), (2, "vendue < 3 h", "sold_3h"), (6, "vendue < 7 h", "sold_7h"), (24, "vendue < 1 jour", "sold_1d"),
              (48, "vendue < 2 jours", "sold_2d"), (None, "invendue à 2 jours", "unsold_2d"))


# A detected sale immediately fills the later horizons, whereas an unsold listing waits for its
# revisit: a listing is labelled only once the horizon has elapsed by this delay (late revisits included),
# otherwise recent listings lean towards "sold".
CHECK_LAG_H = 24


def _snapshot(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT max(checked_at) FROM liquidity_checks WHERE source = 'vinted'").fetchone()[0] or 0


def sale_speed(conn: sqlite3.Connection) -> dict[int, str]:
    """Slug of SALE_SPEED for each listing whose 48 h horizon has elapsed; listings gone without a sale signal are ignored."""
    mature = _snapshot(conn) - CHECK_LAG_H * 3600
    states: dict[int, dict[int, str]] = defaultdict(dict)
    due48: dict[int, int] = {}
    for lid, h, state, due in conn.execute("SELECT listing_id, horizon_h, state, due_at FROM liquidity_checks "
                                           "WHERE source = 'vinted' AND checked_at IS NOT NULL"):
        states[lid][h] = state
        if h == 48:
            due48[lid] = due
    out = {}
    for lid, s in states.items():
        if due48.get(lid, mature + 1) > mature:
            continue
        sold = next((slug for h, _, slug in SALE_SPEED[:-1] if s.get(h) in ("sold", "reserved")), None)
        if sold or s.get(48) == "active":
            out[lid] = sold or SALE_SPEED[-1][2]
    return out


def sold_within(conn: sqlite3.Connection, horizon_h: int) -> dict[int, bool]:
    """Listings revisited at the elapsed horizon: sold (or reserved), or still online.
    Listings gone without a sale signal are ignored."""
    return {lid: state in ("sold", "reserved") for lid, state in conn.execute(
        "SELECT listing_id, state FROM liquidity_checks WHERE source = 'vinted' AND horizon_h = ? "
        "AND state IN ('sold', 'reserved', 'active') AND due_at <= ?",
        (horizon_h, _snapshot(conn) - CHECK_LAG_H * 3600))}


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


def experiment(uri: str, name: str):
    """MLflow pointed at the experiment `name` (created if needed, artifacts next to the tracking database)."""
    import mlflow

    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(name) is None:
        root = Path(uri.removeprefix("sqlite:///")).parent / "mlartifacts"
        mlflow.create_experiment(name, artifact_location=root.resolve().as_uri())
    mlflow.set_experiment(name)
    return mlflow


def track(uri: str, params: dict[str, Any], metrics: dict[str, float], variants: dict[str, dict[str, float]],
          report: str, res: dict[str, Any]) -> None:
    """One MLflow run per launch, one child run per variant (same keys: comparable in the UI)."""
    import tempfile

    mlflow = experiment(uri, EXPERIMENT)
    with mlflow.start_run(run_name="test" if "test/median_ape" in metrics else "validation"):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "report.txt")
        mlflow.log_artifact(__file__, "code")  # the exact code of the run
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--emb", type=Path, default=None)
    ap.add_argument("--features", action="store_true", help="calculer les variables et les mettre en cache")
    ap.add_argument("--test", action="store_true", help="évaluer aussi sur le test (une fois, à la fin)")
    ap.add_argument("--mlflow", default=None, help="URI de suivi (défaut : sqlite dans le dossier de la base)")
    ap.add_argument("--no-track", action="store_true", help="ne rien enregistrer dans MLflow")
    args = ap.parse_args()
    cache = Paths(args.db).features_cache
    if args.features:
        conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
        emb = embed.connect(args.emb or Paths(args.db).embeddings)
        cache.write_bytes(pickle.dumps(vars(build(conn, emb))))  # dict: readable outside __main__
        print(f"→ {cache}")
        return
    if not cache.exists():
        raise SystemExit(f"{cache} absent : lancer d'abord avec --features")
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
        baselines = {"global_median": np.full(len(d.y), np.median(train.y)), "comparables": comparables(train, d),
                     "visual_knn": np.array([r["knn_price"] for r in d.rows])}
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
            say(f"  {variant:<21} {point_metrics(d.y, p[0.5])}  pinball "
                + " / ".join(f"{pinball(d.y, p[q], q):.3f}" for q in QUANTILES))
            variants[variant] |= {f"{name}/{k}": v for k, v in point_scores(d.y, p[0.5]).items()}
            variants[variant] |= {f"{name}/pinball_q{round(q * 100):02d}": pinball(d.y, p[q], q) for q in QUANTILES}
        res = results["complet"]
        p, m = res[name], res["margin"]
        raw = np.mean((d.y >= p[0.1]) & (d.y <= p[0.9]))
        cal = np.mean((d.y >= p[0.1] - m) & (d.y <= p[0.9] + m))
        width = np.median(np.exp(p[0.9] - p[0.1] + 2 * m))
        say(f"  intervalle 80 % : couverture brute {raw:.0%}, après CQR {cal:.0%} "
            f"(marge {m:+.3f} en log, rapport haut/bas médian {width:.1f})")
        metrics |= variants["complet"] | {f"{name}/coverage_raw": float(raw), f"{name}/coverage_cqr": float(cal),
                                          f"{name}/interval_ratio": float(width), "cqr_margin": m}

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
        rivals = {"model": score, "knn_condition": knn_condition(train, d) - d.y,
                  "comparables": comparables(train, d) - d.y, "low_price": -d.y}
        aucs = {k: float(roc_auc_score(y48, v[keep])) for k, v in rivals.items()}
        metrics |= {f"{name}/auc_sold48h/{k}": v for k, v in aucs.items()}
        say("  AUC « vendue à 48 h » : " + ", ".join(f"{k} {v:.2f}" for k, v in
                                                     zip(RIVALS, aucs.values())))

        # Dense validation: favourites at 1 h, known for ~60% of listings (sales: ~10%).
        fav = favourites_at(conn)
        known = np.array([i in fav for i in d.ids])
        f1 = np.array([fav.get(i, np.nan) for i in d.ids])
        sold_known = keep & known
        hot = f1 >= np.percentile(f1[known], 75)
        say(f"\n== {titles[name]} : score d'affaire contre favoris à {FAV_AGE_H} h (n={known.sum()}) ==")
        say(f"  les favoris prédisent la vente : AUC « vendue à 48 h » {roc_auc_score(np.array([sold[i] for i in d.ids[sold_known]]), f1[sold_known]):.2f}")
        cells = []
        for lo, hi, label, slug in DEAL_BUCKETS:
            m = known & (score >= lo) & (score < hi)
            cells.append(f"{label} {hot[m].mean():.0%} (n={m.sum()})")
            metrics[f"{name}/hot/{slug}"] = float(hot[m].mean())
        say(f"  part « recherchée » (≥ {np.percentile(f1[known], 75):.0f} favoris) : " + " | ".join(cells))
        aucs = {k: float(roc_auc_score(hot[known], v[known])) for k, v in rivals.items()}
        metrics |= {f"{name}/auc_hot/{k}": v for k, v in aucs.items()}
        say("  AUC « recherchée » : " + ", ".join(f"{k} {v:.2f}" for k, v in
                                                zip(RIVALS, aucs.values())))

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
    say("\nimportance (gain, P50) : " + ", ".join(f"{n} {g / gain.sum():.0%}" for n, g in
                                                 sorted(zip(res["enc"].names, gain), key=lambda x: -x[1])[:12]))
    if not args.no_track:
        params = {"split": "/".join(SPLIT), "price_range": "-".join(map(str, PRICE_RANGE)), "alpha": ALPHA,
                  "k_neighbours": K_NEIGHBOURS, "same_item": SAME_ITEM, "knn_temperature": KNN_TEMPERATURE,
                  "text_alpha": TEXT_ALPHA, "image_alpha": IMAGE_ALPHA, "min_cell": MIN_CELL, "min_brand": MIN_BRAND,
                  "n_train": len(train.y), "n_valid": len(valid.y), "n_test": len(test.y),
                  "features_sha256": hashlib.sha256(blob).hexdigest()[:12]} | LGB_PARAMS
        track(args.mlflow or Paths(args.db).mlflow_uri, params, metrics, dict(variants),
              "\n".join(lines), res)


if __name__ == "__main__":
    main()
