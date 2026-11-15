"""Stage 4: price verification. The rule (`by_model`) runs at scoring, on every listing near the
threshold, before the shortlist; the explanation is written in code for the candidates the sheet leaves as "deal".

A deal is a listing well below the price expected by the price model (stage 3). The gap may come
from misleading comparables: visual neighbours mix the models of a brand (a Kyanite fleece compared
with Gamma jackets twice as expensive).

The rule sets the figure, the code explains it:
- if the listing's model is known, the code searches past listings of the same brand whose title
  contains it (which the price model cannot do); from MIN_FOUND listings, their median
  replaces that of the visual neighbours and the pass's model (`model.Pricer`) recomputes the expected price;
  the listing is no longer a deal if its score falls below the threshold;
- the explanation shown on the review page is written in code from the same pieces (gap to the expected
  price, what pushes it up or down according to the SHAP contributions, visual neighbours, listings of the same
  model, verdict). It contains nothing but computed figures.

Prices drawn from other listings are not removed: the model never learned without them (a missing
value sends it outside what it knows), so they are replaced with better ones.

Why the LLM does not decide: the rule alone ranks sales within a day about as well as variants where Qwen
picks the comparable neighbours, validates the search and corrects misread variables (the difference is
within the noise); an agent choosing its own tools always chained the same calls, almost never ran the
search and once killed a real deal ("never worn" read as "new without tags").
"""

from __future__ import annotations

from typing import Any

import numpy as np

from flair.pricing import model as M
from flair.pricing.by_model import by_model, corrected, search, show
from flair.pricing.policy import DEAL_MIN

# Variables read from the listing, shown to Qwen: display name → price model column.
FIELDS = {
    "modèle": "model_line",
    "type": "garment_type",
    "matière": "material",
    "époque": "era",
    "fabrication": "made_in",
    "doublure": "lining",
    "capuche": "hooded",
    "vintage": "vintage",
    "retouchée": "reworked",
    "collaboration": "collab",
}
SHOWN = 8
LABELS = {
    "knn_price": "voisins visuels (médiane)",
    "knn_w": "voisins visuels (pondérés)",
    "knn_sim": "ressemblance des voisins",
    "text_price": "prix suggéré par le titre",
    "image_price": "prix suggéré par l'image",
    "n_photos": "nombre de photos",
    "desc_len": "longueur de la description",
    "is_pro": "vendeur pro",
    "has_defect": "défaut avoué",
    "wear": "usure vue sur les photos",
    "size": "taille",
    "group": "marque (groupe)",
    "brand": "marque",
    "condition": "état",
} | {v: k for k, v in FIELDS.items()}


def chercher_annonces(query: str, listing: dict[str, Any], pricer: M.Pricer) -> str:
    found = search(query, listing, pricer)
    if not found:
        return f"aucune annonce passée de {listing.get('brand') or 'cette marque'} dont le titre contient « {query} »"
    p25, p50, p75 = np.percentile([c[3] for c in found], [25, 50, 75])
    lines = [
        f"{len(found)} annonces passées dont le titre contient « {query} » : médiane {p50:.0f} € "
        f"(la moitié entre {p25:.0f} et {p75:.0f} €). Les plus récentes :"
    ]
    lines += [f"- {c[1].strip()} ({show('condition', c[2])}) : {c[3]:.0f} €" for c in found[-SHOWN:]]
    return "\n".join(lines)


def check(listing: dict[str, Any], pricer: M.Pricer) -> dict[str, Any]:
    """The verification, without LLM: the rule, whether the listing is still a deal, and the explanation written in code."""
    rule = by_model(listing, pricer)
    checked = {
        "corrections": rule["corrections"],
        "search": {"query": rule["query"], "found": rule["found"], "applied": bool(rule["corrections"])},
        "before": rule["before"],
        "after": rule["after"],
        "still_deal": rule["after"]["deal_score"] >= DEAL_MIN,
    }
    return checked | {"explanation": explain(listing, pricer, checked)}


STRONG = 0.05  # in log: a factor that moves the expected price by less than 5% is not cited
SHOWN_FACTORS = 2
NEIGHBOURS = ("knn_price", "knn_w", "knn_sim")  # stated separately, with the neighbours' range
PHRASES = {
    "model_line": "le modèle ({v})",
    "garment_type": "le type ({v})",
    "material": "la matière ({v})",
    "era": "l'époque ({v})",
    "made_in": "la fabrication ({v})",
    "lining": "la doublure ({v})",
    "condition": "l'état ({v})",
    "size": "la taille ({v})",
    "brand": "la marque",
    "group": "la marque",
    "n_photos": "le nombre de photos ({v})",
    "desc_len": "la longueur de la description",
    "has_defect": "le défaut avoué",
    "wear": "l'usure vue sur les photos",
    "is_pro": "le vendeur pro",
}


def euros(x: float) -> str:
    return f"{x:.0f} €"


def factor(col: str, value: Any) -> str:
    return PHRASES.get(col, f"{LABELS.get(col, col)} ({{v}})").format(v=show(col, value).replace("_", " "))


def explain(listing: dict[str, Any], pricer: M.Pricer, checked: dict[str, Any]) -> str:
    """The price explanation in a few plain sentences, from the computed figures alone (nothing invented):
    the gap, the neighbours in photo, what the title and the photo suggest, the other weighing factors, the
    listings of the same model, the verdict."""
    price, after = listing["price"], checked["after"]
    seen = pricer.rows[listing["listing_id"]]
    row = corrected(seen, checked["corrections"], pricer, listing)  # the search by model replaces the neighbours
    out = [
        f"Demandée {euros(price)} pour un prix attendu de {euros(after['p50'])} : {100 * (1 - price / after['p50']):.0f} % "
        "moins chère."
        + (
            f" Même le bas de la fourchette ({euros(after['low'])}) est au-dessus."
            if price < after["low"]
            else f" Bas de la fourchette : {euros(after['low'])}."
        )
    ]
    if ns := listing.get("neighbours"):
        prices = [n["price"] for n in ns]
        out.append(
            f"Les {len(prices)} vestes les plus proches en photo valent entre {euros(min(prices))} et "
            f"{euros(max(prices))} (vers {euros(np.exp(seen['knn_w']))})."
        )
    hints = [
        f"le titre {euros(np.exp(row['text_price']))}" if row.get("text_price") is not None else None,
        f"la photo {euros(np.exp(row['image_price']))}" if row.get("image_price") is not None else None,
    ]
    if hints := [h for h in hints if h]:
        out.append(f"Prix que suggèrent {' et '.join(hints)}.")
    contrib = pricer.models[0.5].predict(pricer.enc([row]), pred_contrib=True)[0][:-1]
    others = sorted(
        (
            (abs(c), col)
            for col, c in zip(pricer.enc.names, contrib)
            if abs(c) >= STRONG and col not in NEIGHBOURS + ("text_price", "image_price")
        ),
        reverse=True,
    )
    if phrases := list(dict.fromkeys(factor(col, row[col]) for _, col in others))[:SHOWN_FACTORS]:
        out.append(f"Pèsent aussi : {', '.join(phrases)}.")
    q = checked["search"]
    if q["applied"]:
        found = [c[3] for c in search(q["query"], listing, pricer)]
        p25, p50, p75 = np.percentile(found, [25, 50, 75])
        out.append(
            f"Les {len(found)} annonces passées du modèle « {q['query']} » sont à {euros(p50)} en médiane (la moitié "
            f"entre {euros(p25)} et {euros(p75)}) : le prix attendu s'appuie sur elles plutôt que sur les photos."
        )
    elif q["query"]:
        n = q["found"]
        out.append(
            f"Modèle « {q['query']} » reconnu, mais {n} annonce{'s' * (n > 1)} passée{'s' * (n > 1)} seulement : "
            "pas assez pour corriger le prix attendu."
        )
    out.append(
        "Verdict : toujours une affaire."
        if checked["still_deal"]
        else "Verdict : le prix bas s'explique, ce n'est plus une affaire."
    )
    return " ".join(out)
