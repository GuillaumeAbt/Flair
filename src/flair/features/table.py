"""The price feature table: columns, rows of features and the temporal split. Pure numpy, no torch."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from flair.extract.rules import brand_key
from flair.ingest.population import Candidate
from flair.text import normalize

PRICE_RANGE = (5, 3000)  # €; outside: swap or fanciful prices
SPLIT = ("2026-10-29", "2026-10-31")  # train < Oct 29 ≤ validation < Oct 31 ≤ test
CONDITION = {"Satisfaisant": 0, "Bon état": 1, "Très bon état": 2, "Neuf sans étiquette": 3, "Neuf avec étiquette": 4}
SIZES = ("XS", "S", "M", "L", "XL", "XXL", "XXXL", "4XL", "5XL", "6XL", "7XL")

CATEGORICAL = (
    "group",
    "brand",
    "model_line",
    "garment_type",
    "material",
    "color",
    "era",
    "made_in",
    "lining",
    "defect",
    "motivation",
    "garment_type_rule",
    "material_rule",
)
NUMERIC = (
    "condition",
    "size",
    "is_pro",
    "hooded",
    "hooded_rule",
    "vintage",
    "reworked",
    "collab",
    "has_defect",
    "pit_to_pit_cm",
    "n_photos",
    "desc_len",
    "wear",
    "knn_price",
    "knn_w",
    "knn_sim",
    "text_price",
    "image_price",
)
KNN = ("knn_price", "knn_w", "knn_sim")  # median, mean weighted by similarity, mean similarity
DERIVED = KNN + ("text_price", "image_price")  # drawn from other listings
VISION = {"garment_type", "material", "hooded", "wear", "image_price", *KNN}
RULE_TWINS = {"garment_type": "garment_type_rule", "material": "material_rule", "hooded": "hooded_rule"}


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
    """One row of price features: the rules' attributes, the vision-fused fields (with the rules' own values
    kept apart, for the ablations), condition, size, number of photos and description length."""
    defects = attrs.defects
    return {
        "group": c.group,
        "brand": normalize(c.brand or "") or None,
        "model_line": attrs.model_line,
        "era": attrs.era,
        "made_in": attrs.made_in,
        "lining": attrs.lining,
        "garment_type": fused["garment_type"],
        "material": fused["material"],
        "hooded": fused["hooded"],
        "garment_type_rule": attrs.garment_type,
        "material_rule": attrs.material,
        "hooded_rule": attrs.hooded,
        "color": (c.attributes.get("color") or "").split(",")[0].strip() or None,
        "condition": CONDITION.get(c.condition or "", np.nan),
        "size": size_rank(c.size),
        "is_pro": is_pro,
        "vintage": attrs.vintage,
        "reworked": attrs.reworked,
        "collab": attrs.collab is not None,
        "has_defect": None if defects is None else bool(defects),
        "defect": defects[0] if defects else None,
        "motivation": attrs.seller_motivation,
        "pit_to_pit_cm": attrs.pit_to_pit_cm,
        "n_photos": len(c.photos),
        "desc_len": len(c.description or ""),
        "title": f"{c.brand or ''} {c.title}",  # for the title-suggested price, not a column
    }


def assemble(
    cands: list[Candidate],
    ids: list[int],
    X: np.ndarray,
    attrs: list,
    fused: list[dict[str, Any]],
    wear: np.ndarray,
    pro: dict[int, Any],
) -> Data:
    """Feature rows of the listings, with the target (log price) and the SigLIP vectors."""
    rows = [
        features(c, a, f, bool(pro.get(c.listing_id))) | {"wear": float(w)}
        for c, a, f, w in zip(cands, attrs, fused, wear)
    ]
    return Data(
        np.array(ids),
        np.array([c.first_seen_at for c in cands]),
        np.log(np.array([c.price_cents for c in cands]) / 100),
        rows,
        X,
    )


def split(d: Data) -> tuple[Data, Data, Data]:
    a, b = (datetime.fromisoformat(s).timestamp() for s in SPLIT)
    return d.take(d.t < a), d.take((d.t >= a) & (d.t < b)), d.take(d.t >= b)
