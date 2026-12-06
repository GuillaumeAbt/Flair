"""Seller side: from the photos of a jacket, a pre-filled listing, a price and how fast that price sells.

The vision model (Qwen3-VL under MLX) reads the photos: brand on the label, model, size, visible defects, a store tag
still attached. Everything after is code: the condition follows from the defects (whether the jacket is new only
the seller knows; a visible store tag is suggested), the price is the median of past listings of the same brand and model (of the brand
alone when fewer than MIN_FOUND match), and the chance of selling within a day comes from the per-brand curves
measured by `flair eval speed` on tracked listings.

    uv run flair sell photo1.jpg photo2.jpg photo3.jpg
"""

import argparse
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from flair.agent.checks import Found
from flair.agent.prompts import json_rule
from flair.config import Paths
from flair.features.table import PRICE_RANGE
from flair.schema import DEFECT_RULE
from flair.text import normalize

N_PHOTOS = 4  # sent to the model, besides the cropped label
MIN_FOUND = 5  # past listings of the model needed to price on the model rather than the brand
OFFERS = (-0.4, -0.2, 0.0, 0.2, 0.4)  # asking prices shown, relative to the usual price
SERIOUS = {"hole", "tear", "broken_zip"}  # defects that make a jacket "Satisfaisant"; any other one, "Bon état"


class Sheet(BaseModel):
    """What the model reads on the photos: the fields of a Vinted listing."""

    brand: str = Field(
        max_length=60, description="marque lue sur l'étiquette ou un logo, telle quelle ; vide si illisible"
    )
    model: str = Field(
        max_length=60, description="nom du modèle s'il est lisible ou certain (Bedale, Detroit, Beta LT…) ; sinon vide"
    )
    size: str = Field(
        max_length=20, description="taille lue sur l'étiquette (XS, S, M, L, XL, XXL…) ; vide si illisible"
    )
    defects: list[Found]
    store_tag: bool = Field(description="étiquette cartonnée de magasin encore attachée, visible sur une photo")
    title: str = Field(max_length=100, description="titre d'annonce court : marque, modèle, type de veste, couleur")


SYSTEM = f"""Tu aides un particulier à mettre en vente une veste d'occasion sur Vinted. On te donne ses photos et,
s'il y en a, le texte lu sur l'étiquette. Remplis l'annonce uniquement avec ce que tu vois ; n'invente rien, laisse
vide ce que tu ne lis pas.

- marque : celle de l'étiquette ou du logo, recopiée telle quelle ;
- modèle : seulement s'il est écrit ou reconnaissable sans doute possible ;
- taille : celle de l'étiquette ;
- défauts visibles, selon cette règle : {DEFECT_RULE} Source « photo », preuve : ce que tu vois. Liste vide s'il n'y a rien ;
- étiquette de magasin : vrai seulement si une étiquette cartonnée de vente pend encore à la veste sur une photo ;
- titre : court, comme sur Vinted (marque, modèle, type, couleur).
""" + json_rule(Sheet.model_json_schema())


def read(photos: list[Path]) -> tuple[Sheet | None, dict]:
    """The model's reading of the photos, or None if its answer is unreadable."""
    from flair.agent import mlx_vision, pictures
    from flair.agent.llm import ask_json

    ocr, crop = pictures.labels(photos)
    images = []
    for p in photos[:N_PHOTOS]:
        with Image.open(p) as im:
            images.append(mlx_vision.sized(im, mlx_vision.PHOTO_SIDE))
    if crop is not None:
        images.insert(1, mlx_vision.sized(crop, mlx_vision.LABEL_SIDE))
    user = f"Texte lu sur les photos : {ocr[:300]}" if ocr else "Aucun texte lu sur les photos."
    reply, timing = ask_json(SYSTEM, user, images, Sheet.model_json_schema())
    try:
        return Sheet.model_validate(reply or {}), timing
    except Exception:
        return None, timing


@dataclass
class Price:
    basis: str  # "model" or "brand"
    found: int
    p25: float
    p50: float
    p75: float


def same_brand(seen: str, declared: str) -> bool:
    """Same brand up to case, accents and punctuation ("ARCTERYX" = "Arc'teryx"), or one containing the other."""
    a, b = (re.sub(r"[^a-z0-9]", "", normalize(x)) for x in (seen, declared))
    return bool(a and b) and (a in b or b in a)


SIZE_WORDS = {"EXTRA SMALL": "XS", "SMALL": "S", "MEDIUM": "M", "LARGE": "L", "EXTRA LARGE": "XL", "X-LARGE": "XL"}


def size_code(seen: str) -> str:
    """The label's size as Vinted writes it: "Medium" → "M", "X-Large" → "XL"; other values as read."""
    s = " ".join(seen.upper().split())
    return SIZE_WORDS.get(s, s)


Catalogue = list[tuple[int, float, str, str, float]]  # id, first seen, brand, title (normalized), asking price €


def catalogue(conn: sqlite3.Connection) -> Catalogue:
    """Every listing with its asking price at first sighting, within PRICE_RANGE."""
    lo, hi = PRICE_RANGE
    rows = conn.execute(
        """SELECT l.id, l.first_seen_at, l.brand, l.title, s.price_cents, MIN(s.seen_at) FROM listings l
           JOIN sightings s ON s.source = l.source AND s.listing_id = l.id
           WHERE l.source = 'vinted' GROUP BY l.id"""
    ).fetchall()
    return [
        (i, t, normalize(b or ""), normalize(title), c / 100) for i, t, b, title, c, _ in rows if lo <= c / 100 <= hi
    ]


def comparables(
    cat: Catalogue, brand: str, model: str, before: float | None = None, exclude: int | None = None
) -> Price | None:
    """Asking prices of past listings of the brand, narrowed to the model when MIN_FOUND match."""
    found = [
        (title, price)
        for i, t, b, title, price in cat
        if i != exclude and (before is None or t < before) and same_brand(brand, b)
    ]
    if not found:
        return None
    basis = "brand"
    words = [w for w in normalize(model).split() if w not in normalize(brand).split()]
    if words:
        pattern = re.compile("".join(rf"(?=.*\b{re.escape(w)}\b)" for w in words))
        same = [f for f in found if pattern.match(f[0])]
        if len(same) >= MIN_FOUND:
            found, basis = same, "model"
    p25, p50, p75 = np.percentile([p for _, p in found], [25, 50, 75])
    return Price(basis, len(found), float(p25), float(p50), float(p75))


def curve(curves: dict[str, dict[str, float]], brand: str) -> tuple[str, dict[str, float]]:
    """The measured curve of the brand, or of all brands when the brand has too few tracked listings."""
    for key, c in curves.items():
        if key != "all" and same_brand(brand, key):
            return key, c
    return "all", curves["all"]


def sold_1d(c: dict[str, float], relative: float) -> float:
    """Share sold within a day at `relative` (e.g. -0.2 = 20% below the usual price)."""
    return 1 / (1 + math.exp(-(c["a"] + c["b"] * math.log1p(relative))))


def even_odds(c: dict[str, float]) -> float:
    """Relative price at which half sell within a day."""
    return math.expm1(-c["a"] / c["b"])


def condition(sheet: Sheet) -> str:
    """The Vinted condition the photos support: from the defects seen. "Neuf" is left to the seller."""
    kinds = {d.kind for d in sheet.defects}
    return "Satisfaisant" if kinds & SERIOUS else "Bon état" if kinds else "Très bon état"


def advise(sheet: Sheet, cat: Catalogue, curves: dict[str, dict[str, float]]) -> dict:
    """What the seller gets: the filled-in listing, the usual price from comparables, the chance of selling
    within a day at a few asking prices (brand curve) and the price at even odds. No price when the brand has no
    past listing."""
    price = comparables(cat, sheet.brand, sheet.model)
    out: dict = {
        "listing": sheet.model_dump() | {"size": size_code(sheet.size), "condition": condition(sheet)},
        "price": None,
        "offers": [],
    }
    if price is None:
        return out
    key, c = curve(curves, sheet.brand)
    out["price"] = vars(price)
    out["curve"] = {"brand": key, "n": c["n"]}
    out["offers"] = [{"ask": round(price.p50 * (1 + r)), "sold_1d": round(sold_1d(c, r), 2)} for r in OFFERS]
    out["even_odds_ask"] = round(price.p50 * (1 + even_odds(c)))
    return out


def text(a: dict) -> str:
    """The advice as terminal text, in French like the listing it fills in."""
    s = a["listing"]
    lines = [
        f"Titre : {s['title']}",
        f"Marque : {s['brand'] or '?'} · modèle : {s['model'] or '?'} · taille : {s['size'] or '?'} · {s['condition']}"
        + (" (étiquette de magasin visible : neuf avec étiquette ?)" if s["store_tag"] else ""),
        "Défauts : " + ("; ".join(f"{d['kind']} ({d['where'] or '?'})" for d in s["defects"]) or "aucun vu"),
    ]
    if a["price"] is None:
        return "\n".join(lines + ["Prix : aucune annonce passée de cette marque."])
    p = a["price"]
    on = "du même modèle" if p["basis"] == "model" else "de la marque (modèle non retrouvé)"
    lines.append(
        f"Prix habituel : {p['p50']:.0f} € (la moitié entre {p['p25']:.0f} et {p['p75']:.0f} €), "
        f"sur {p['found']} annonces {on}"
    )
    lines.append(f"Vendue en un jour (courbe mesurée, {a['curve']['brand']}, {a['curve']['n']} annonces suivies) :")
    lines += [f"  {o['ask']:>5} €  {o['sold_1d']:.0%}" for o in a["offers"]]
    lines.append(f"Une chance sur deux en un jour : {a['even_odds_ask']} €")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Pre-fill a listing from photos and price it.")
    ap.add_argument("photos", type=Path, nargs="+")
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--curves", type=Path, default=None, help="default: <data>/eval/speed_matrix.json")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args(argv)
    curves = json.loads((args.curves or Paths(args.db).eval / "speed_matrix.json").read_text())["brands_1d"]
    sheet, timing = read(args.photos)
    if sheet is None:
        raise SystemExit(f"unreadable answer from the model ({timing})")
    a = advise(sheet, catalogue(sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)), curves)
    print(json.dumps(a, ensure_ascii=False, indent=1) if args.json else text(a))
