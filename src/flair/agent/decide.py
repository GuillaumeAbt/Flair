"""The verdict, computed in code from the model's facts: the model reads, the code decides.

No LLM call here: every rule can be read and tested on its own.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Literal

from flair.agent.checks import Checks, Found
from flair.extract import lexicon as lx
from flair.extract.rules import _first, brand_key, imitates
from flair.schema import DIFFUSE_DEFECTS
from flair.text import normalize


def quoted(evidence: str, text: str) -> bool:
    e = normalize(evidence).strip(" «»\"'.…")
    return len(e) >= 3 and e in normalize(text)


def merge(seen: list[Found], read: list[Found]) -> list[Found]:
    """Defects from the inspection, plus those from the text reading that it has not already cited."""
    cited = [normalize(d.evidence) for d in seen if d.source == "texte"]
    return seen + [d for d in read if not any(normalize(d.evidence) in c or c in normalize(d.evidence) for c in cited)]


def counted(defects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The `schema.DEFECT_RULE` rule applied in code: wear and fading without a location do not count."""
    return [d for d in defects if d["kind"] not in DIFFUSE_DEFECTS or d["where"].strip()]


def defect_alert(v: dict[str, Any]) -> bool:
    """Defect alert of an answer (archived outputs included, which hold lists of phrases)."""
    if "defects" in v:
        found = bool(counted(v["defects"]))
    else:
        found = any(v.get(k) for k in ("stated_defects", "seen_defects", "visible_defects"))
    return found or not v["condition_matches"]


NO_BRAND = {
    "",
    "vide",
    "aucune",
    "aucun",
    "illisible",
    "inconnue",
    "inconnu",
    "none",
    "n/a",
    "unknown",
}  # the model writes "vide" ("empty")
BRAND_CLOSE = 0.75  # a real brand misread ("sandio PARIS", "ARC TERYK") scores ≥ 0.83; a different brand ≤ 0.48


# Brands of fabric, insulation or zip, read on a composition label: not the garment's brand
# (e.g. "Luxury Fabric MOON" on a Barbour, "Thermore" on a Barracuta).
COMPONENTS = (
    "moon",
    "thermore",
    "primaloft",
    "thinsulate",
    "polartec",
    "gore-tex",
    "goretex",
    "sympatex",
    "cordura",
    "ykk",
    "riri",
    "lampo",
    "dupont",
    "teflon",
    "coolmax",
    "loro piana",
    "vitale barberis",
    "halley stevensons",
)


def _letters(x: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", normalize(x or ""))


def read_brand(seen: str | None) -> bool:
    """A brand was read: neither empty ("vide", "illisible") nor only a component's."""
    n = normalize(seen or "").strip(" .«»\"'")
    return n not in NO_BRAND and not any(re.search(rf"\b{re.escape(c)}\b", n) for c in COMPONENTS)


def same_brand(seen: str | None, declared: str | None) -> bool:
    """The brand read is the declared brand, within one or two letters ("ARC TERYK", "ARTAN Barbour"); or
    only a component's ("Thermore"): the model, which then rules "off brand" on the fabric label,
    saw nothing that contradicts the declared brand."""
    n = normalize(seen or "")
    if any(re.search(rf"\b{re.escape(c)}\b", n) for c in COMPONENTS):
        return True
    s, d = _letters(seen), _letters(declared)
    if not read_brand(seen) or not s or not d:
        return False
    if s in d or d in s:
        return True
    return (
        max(SequenceMatcher(None, s[i : i + len(d)], d).ratio() for i in range(max(1, len(s) - len(d) + 1)))
        >= BRAND_CLOSE
    )


def other_brand(seen: str | None, declared: str | None) -> bool:
    """The brand read is not the declared brand ("Carhartt" and "Carhartt WIP" are the same), within one or two
    letters: the label is often misread."""
    if not read_brand(seen) or "|" in (seen or ""):  # copied OCR fragments ("MA | R. ESTAN"), not a brand read
        return False
    key = brand_key(declared)
    if key and _first(
        lx.MODEL_LINES[key], normalize(seen or "")
    ):  # a model of the brand ("Liddesdale") is not another brand
        return False
    s, d = (re.sub(r"[^a-z0-9]", "", normalize(x or "")) for x in (seen, declared))
    if not s or not d or s in d or d in s:
        return False
    close = max(SequenceMatcher(None, s[i : i + len(d)], d).ratio() for i in range(max(1, len(s) - len(d) + 1)))
    return close < BRAND_CLOSE and (brand_key(seen) is None or brand_key(seen) != brand_key(declared))


def decide(
    c: Checks, imitation: bool = False, mismatch: bool = False, same: bool = False
) -> Literal["affaire", "douteuse", "a_ecarter"]:
    """Verdict in code: the candidate already has a low price (stage 3); the agent says whether it is what it claims to be.
    `imitation`: the title says "style" of the brand (`rules.imitates`), which the model often misses;
    `mismatch`: the brand read differs from the declared brand (`other_brand`); `same`: it is the declared brand
    (`same_brand`), and the model's "off brand", which then contradicts itself, does not count."""
    if (c.off_brand and not same) or imitation or mismatch or not c.jacket_with_sleeves:
        return "a_ecarter"
    if defect_alert(c.model_dump()) or c.reworked:
        return "douteuse"
    return "affaire"


def without_photos(listing: dict[str, Any], read: list[Found]) -> dict[str, Any] | None:
    """Verdict without looking at the photos when the text is enough: an imitation ("style Barbour") is rejected,
    an avowed defect makes the listing doubtful whatever the photos show. A listing with an avowed defect that
    vision would have rejected for its brand stays flagged, as doubtful."""
    imitation = imitates(listing["title"], listing.get("brand"))
    defects = counted([d.model_dump(mode="json") for d in read])
    if not imitation and not defects:
        return None
    why = "le titre imite la marque" if imitation else "défaut avoué dans l'annonce"
    c = Checks(
        brand_seen="",
        jacket_with_sleeves=True,
        off_brand=False,
        womens=False,
        defects=read,
        reworked=False,
        condition_matches=True,
        explanation=f"Photos non regardées : {why}.",
    )
    return c.model_dump() | {
        "imitation": imitation,
        "brand_mismatch": False,
        "verdict": decide(c, imitation),
        "photos_seen": False,
        "hints": [],
    }
