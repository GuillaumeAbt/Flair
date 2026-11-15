"""Price rule, without LLM: expected price recomputed with the past listings of the same model.

Applied at scoring (`score.py`), before the shortlist; the price check (`agent/price_check.py`) redoes it to explain it.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from flair.features import table as T
from flair.pricing import model as M
from flair.text import normalize

UNKNOWN = "inconnu"
SEARCH = (
    "recherche"  # correction: the model searched for; the median of the listings found replaces the visual neighbours
)
MIN_FOUND = 5
CONDITIONS = {v: k for k, v in T.CONDITION.items()}


def show(col: str, value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return UNKNOWN
    if col == "condition":
        return CONDITIONS.get(int(value), UNKNOWN)
    if col == "size":
        return T.SIZES[int(value)]
    if isinstance(value, bool):
        return "oui" if value else "non"
    return str(value)


def search(query: str, listing: dict[str, Any], pricer: M.Pricer) -> list[tuple[str, str, float, float]]:
    """Reference listings of the same brand whose title contains all the words of the query (brand excluded)."""
    brand = pricer.rows[listing["listing_id"]]["brand"]
    skip = set(normalize(listing.get("brand") or "").split())
    words = [w for w in normalize(query).split() if w not in skip]
    if not words:
        return []
    pattern = re.compile("".join(rf"(?=.*\b{re.escape(w)}\b)" for w in words))
    return [c for c in pricer.catalogue if c[0] == brand and pattern.match(normalize(c[1]))]


def corrected(
    row: dict[str, Any], corrections: dict[str, str], pricer: M.Pricer, listing: dict[str, Any]
) -> dict[str, Any]:
    out = dict(row)
    if query := corrections.get(SEARCH):
        out["knn_price"] = out["knn_w"] = float(np.median(np.log([c[3] for c in search(query, listing, pricer)])))
    return out


def quote(row: dict[str, Any], price: float, pricer: M.Pricer) -> dict[str, float]:
    q = pricer.quote(row)
    deal = M.deal_score(np.log([price]), np.log([q["low"]]), np.log([q["p50"]]))[0]
    return q | {"deal_score": float(deal)}


def by_model(listing: dict[str, Any], pricer: M.Pricer) -> dict[str, Any]:
    """The rule, without LLM: expected price recomputed with past listings of the same model, if there are enough.
    Applied at scoring (`score.py`), before the shortlist; the agent redoes it to explain it."""
    row = pricer.rows[listing["listing_id"]]
    model_line = show("model_line", row.get("model_line"))
    query = model_line.replace("_", " ") if model_line != UNKNOWN else None  # "beta_lt" → "Beta LT" in titles
    found = len(search(query, listing, pricer)) if query else 0
    corrections = {SEARCH: query} if query and found >= MIN_FOUND else {}
    return {
        "query": query,
        "found": found,
        "corrections": corrections,
        "before": quote(row, listing["price"], pricer),
        "after": quote(corrected(row, corrections, pricer, listing), listing["price"], pricer),
    }
