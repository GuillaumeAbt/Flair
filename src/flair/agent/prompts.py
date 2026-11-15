"""What the model is told: instructions, the listing as text, hints from the earlier stages, and the summary
written in code from its answer. The instructions are in French, the language of the listings it reads."""

from __future__ import annotations

import json
from typing import Any

from flair.agent.checks import Checks
from flair.agent.decide import NO_BRAND
from flair.extract.rules import defect_mentions
from flair.schema import DEFECT_RULE, Defect
from flair.text import normalize

DESC_CHARS = 1500
OCR_CHARS = 300
DEFECT_FR = {
    Defect.HOLE: "trou",
    Defect.STAIN: "tache",
    Defect.TEAR: "déchirure",
    Defect.WEAR: "usure",
    Defect.FADING: "décoloration",
    Defect.NEEDS_REWAX: "cire à refaire",
    Defect.BROKEN_ZIP: "fermeture cassée",
    Defect.MISSING_BUTTON: "bouton manquant",
    Defect.OTHER: "défaut",
}

SYSTEM = f"""Tu inspectes une annonce Vinted de veste d'occasion, repérée parce que son prix est bas par rapport
à des vestes semblables. Le prix est déjà jugé ailleurs : ton rôle est de vérifier que l'annonce est bien ce
qu'elle prétend être. On te donne le texte de l'annonce, l'état déclaré par le vendeur, des vestes proches
(titre, état, prix) et les photos. Juge uniquement sur ce que tu vois et lis ; n'invente rien. Des indices
automatiques (règles sur le texte, texte lu sur les étiquettes) peuvent être donnés : vérifie-les, ils peuvent
se tromper.

Vérifie :
- que c'est bien une veste ou un manteau à manches (pas un gilet sans manches, une doublure seule, une chemise,
  un accessoire, un lot) ;
- la marque que tu lis sur l'étiquette ou un logo, recopiée telle quelle, même si elle diffère de la marque
  déclarée ; vide si aucune n'est lisible ;
- que c'est bien la marque annoncée. Hors marque seulement sur un indice concret : « style Carhartt »,
  « type Barbour », autre marque visible sur l'étiquette, contrefaçon évidente. Sans indice, c'est la marque annoncée ;
- si c'est une coupe femme (simple information : homme, femme ou unisexe ne pose pas problème) ;
- les défauts, selon cette règle : {DEFECT_RULE}
  Pour chacun : sa catégorie, l'endroit (vide s'il n'est pas dit ni visible), la source (« texte » s'il est
  avoué par le vendeur, même invisible sur les photos ; « photo » si tu le vois) et la preuve (citation exacte
  du texte, ou ce que tu vois). Sur les photos, ne relève que ce que tu distingues réellement. « Neuf avec
  étiquette » ou « presque aucune trace » ne sont pas des défauts ; mais un défaut avoué compte, même dans une
  annonce qui se dit en très bon état. Une retouche se note dans « retouchée », pas dans les défauts. Liste vide
  s'il n'y a rien ;
- si la veste est retouchée ;
- si l'état déclaré est cohérent : incohérent seulement si un défaut relevé le contredit (un « Très bon état »
  avec un trou ne l'est pas).

Explication : deux phrases courtes, en français : ce que tu as vérifié, et ce qui pose problème s'il y a lieu.
"""


AVOWED = f"""Tu lis le titre et la description d'une annonce Vinted de veste d'occasion. Ta seule tâche : relever
les défauts que le vendeur avoue, dans n'importe quelle langue (français, italien, allemand, espagnol, anglais…),
même glissés au milieu d'un texte élogieux (« ottime condizioni, da far ricerare », « très bon état (défaut visible
sur photo) »). Règle : {DEFECT_RULE}
Pour chaque défaut avoué : sa catégorie, l'endroit (vide s'il n'est pas dit) et la citation exacte, copiée mot pour
mot du texte. N'invente rien : sans aveu dans le texte, liste vide."""


def hints(listing: dict[str, Any], ocr: str) -> list[str]:
    """Hints from stage 1: avowed defects spotted by the lexicon, label text."""
    out = []
    text = normalize(f"{listing.get('title') or ''} . {listing.get('description') or ''}")
    if mentions := defect_mentions(text, context=20):
        out.append(
            "défauts avoués dans le texte : " + " ; ".join(f"{DEFECT_FR[d]} (« {snip} »)" for d, snip in mentions[:4])
        )
    if ocr:
        out.append(f"texte lu sur les photos : {ocr[:OCR_CHARS]}")
    return out


def prompt(listing: dict[str, Any], tips: list[str] | None = None, prices: bool = True) -> str:
    """`prices=False`: no price and no neighbouring jackets. The price is judged by the price model, so under MLX the
    inspection leaves it out, which keeps the prompt short."""
    lines = [
        f"Annonce : {listing['title']}",
        f"Marque déclarée : {listing.get('brand') or '?'} · état déclaré : {listing.get('condition') or '?'}"
        f" · taille : {listing.get('size') or '?'}",
    ]
    if prices:
        lines.append(f"Prix : {listing['price']:.0f} €")
    if prices and listing.get("p50"):
        lines[-1] += (
            f" ; prix habituel pour une veste semblable : {listing['p50']:.0f} €"
            f" (bas de fourchette {listing['low']:.0f} €)"
        )
    if prices and listing.get("neighbours"):
        lines.append("Vestes visuellement proches de la même marque :")
        lines += [
            f"- {n.get('title') or '?'} ({n.get('condition') or '?'}) : {n['price']:.0f} €"
            for n in listing["neighbours"]
        ]
    lines.append(f"Description : {(listing.get('description') or '(vide)')[:DESC_CHARS]}")
    if tips:
        lines.append("Indices automatiques (à vérifier, ils peuvent se tromper) :")
        lines += [f"- {t}" for t in tips]
    return "\n".join(lines)


def summary(c: Checks) -> str:
    """The explanation is written in code from the facts: under MLX the model does not write it."""
    brand = c.brand_seen.strip()
    parts = [f"Marque lue : {brand}." if normalize(brand).strip(" .«»\"'") not in NO_BRAND else "Marque illisible."]
    if not c.jacket_with_sleeves:
        parts.append("Pas une veste à manches.")
    if c.off_brand:
        parts.append("Pas de la marque annoncée.")
    parts.append(
        "Défauts : "
        + " ; ".join(f"{DEFECT_FR[d.kind]}{f' ({d.where})' if d.where else ''}, « {d.evidence} »" for d in c.defects)
        + "."
        if c.defects
        else "Aucun défaut relevé."
    )
    if c.reworked:
        parts.append("Retouchée.")
    return " ".join(parts)


def _schema_without_explanation() -> dict[str, Any]:
    """The sheet schema for MLX: no explanation, and short texts. Guided, the model once wrote a whole
    paragraph in the brand field, up to the token limit."""
    s = Checks.model_json_schema()
    del s["properties"]["explanation"]
    s["required"].remove("explanation")
    s["properties"]["brand_seen"]["maxLength"] = 60
    s["$defs"]["Found"]["properties"]["where"]["maxLength"] = 60
    s["$defs"]["Found"]["properties"]["evidence"]["maxLength"] = 200
    return s


def json_rule(schema: dict[str, Any], note: str = "sans autre champ") -> str:
    """Under MLX there is no constrained output: the full schema, field definitions included, goes in the instructions
    (cached, so free). With only the list of keys, MLX would reject real brands."""
    return f"\nRéponds uniquement par un objet JSON conforme à ce schéma, {note} :\n" + json.dumps(
        schema, ensure_ascii=False
    )


MLX_RULE = json_rule(_schema_without_explanation(), "sans autre champ ni explication")
