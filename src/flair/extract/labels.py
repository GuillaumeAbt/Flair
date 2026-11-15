"""Weak labels for stage 2: what the rules and Vinted already know.

The vision heads train on these labels (thousands of listings,
free, imperfect) and on the silver set; the human gold is used only for
eval. Each label keeps its route of origin (`via`) so that its precision
can be measured on the gold and only the reliable routes kept.

OCR is excluded: on material it reads the padding or the lining (50% precision).
"""

from __future__ import annotations

from typing import Any

from flair.extract import lexicon as lx
from flair.extract.rules import ListingText, brand_key, extract
from flair.schema import JacketAttributes, Source

FIELDS = ("garment_type", "material", "hooded", "lining")
Label = tuple[Any, str]  # (value, route)


def weak(item: ListingText) -> dict[str, Label]:
    e = extract(ListingText(item.listing_id, item.brand, item.title, item.description, item.material_attr))
    a, out = e.attributes, {}
    if a.garment_type is not None and a.garment_type not in lx.GENERIC_GARMENTS:
        implied = lx.MODEL_GARMENT.get(brand_key(item.brand) or "", {}).get(a.model_line or "")
        out["garment_type"] = (a.garment_type, "model" if implied == a.garment_type else "text")
    if a.material is not None:
        out["material"] = (a.material, e.sources["material"].value)
    for f in ("hooded", "lining"):
        if getattr(a, f) is not None and e.sources[f] is Source.TEXT:
            out[f] = (getattr(a, f), "text")
    return out


def precision_by_via(
    items: list[ListingText], gold: dict[int, JacketAttributes]
) -> dict[tuple[str, str], tuple[int, int]]:
    """(field, route) → (correct, verifiable) over the annotated listings."""
    out: dict[tuple[str, str], tuple[int, int]] = {}
    for it in items:
        if it.listing_id not in gold:
            continue
        for f, (value, via) in weak(it).items():
            truth = getattr(gold[it.listing_id], f)
            if truth is None:
                continue
            ok, n = out.get((f, via), (0, 0))
            out[(f, via)] = (ok + (value == truth), n + 1)
    return out
