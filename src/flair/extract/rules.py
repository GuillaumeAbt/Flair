"""Stage 1: rule-based extraction on the listing text and the OCR text.

Precision first: a field with no match stays `None`, never guessed.
Search order: source attribute (material) > title > description >
text read on the photos; the recorded source says where the value was found.
"""

import re
from dataclasses import dataclass
from functools import cache
from typing import Any

from flair.extract import lexicon as lx
from flair.schema import (
    DIFFUSE_DEFECTS,
    VINTAGE_ERAS,
    Defect,
    Era,
    Extraction,
    GarmentType,
    JacketAttributes,
    Material,
    Source,
)
from flair.text import normalize

NEGATION_WINDOW = 45  # characters before a defect, within the same clause
PLACE_WINDOW = 60  # characters around a wear or fading to find the place
MEASURE_WINDOW = 30  # characters between keyword and number


@dataclass(frozen=True, slots=True)
class ListingText:
    listing_id: int
    brand: str | None
    title: str
    description: str = ""
    material_attr: str | None = None  # source material attribute ("Coton, Polyester")
    ocr: str = ""  # text read on the photos, concatenated


@cache
def _rx(patterns: tuple[str, ...]) -> re.Pattern[str]:
    # "_" in a pattern: an optional space or hyphen ("t_shirt" matches "t shirt", "t-shirt", "tshirt").
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(p.replace("_", r"[\s\-]?") for p in patterns) + ")")


def _first(table: dict[Any, tuple[str, ...]], text: str) -> Any:
    """First key (dictionary order) with a pattern found in the text."""
    for key, patterns in table.items():
        if _rx(patterns).search(text):
            return key
    return None


def _mask(text: str) -> str:
    return _rx(lx.MASKS).sub(" ", text)


def _untag(text: str) -> str:
    return re.sub(r"#\S+", " ", text)


def _year_era(text: str) -> Era | None:
    m = re.search(lx.YEAR, text)
    return Era(f"{m.group(1)[:3]}0s") if m else None


def brand_key(brand: str | None) -> str | None:
    if not brand:
        return None
    b = normalize(brand)
    return next((k for k in lx.MODEL_LINES if k in b), None)


def material_from_attr(attr: str | None):
    if not attr:
        return None
    parts = {p.strip() for p in attr.split(",")}
    return next((m for name, m in lx.VINTED_MATERIAL_PRIORITY if name in parts), None)


def _placed(defect: Defect, text: str, m: re.Match[str]) -> bool:
    """A diffuse defect (wear, fading) must be attached to a place in its clause."""
    if defect not in DIFFUSE_DEFECTS or _rx(lx.DEFECT_IMPLY_PLACE).match(text, m.start()):
        return True
    # The comma also bounds the place: "traces d'usure, taille M, poches pratiques" is not located.
    before = re.split(lx.CLAUSE_BREAK + "|,", text[: m.start()])[-1][-PLACE_WINDOW:]
    after = re.split(lx.CLAUSE_BREAK + "|,", text[m.end() :])[0][:PLACE_WINDOW]
    return bool(_rx(lx.DEFECT_PLACES).search(before) or _rx(lx.DEFECT_PLACES).search(after))


def defect_mentions(text: str, context: int = 0) -> list[tuple[Defect, str]]:
    """Avowed defects in a normalized text, with the passage (± `context` characters) that triggers them."""
    found: list[tuple[Defect, str]] = []
    negation = re.compile(_rx(lx.DEFECT_NEGATIONS).pattern + r"(?![a-z])")
    hedge = _rx(lx.DEFECT_HEDGES)
    for defect, patterns in lx.DEFECTS.items():
        for m in _rx(patterns).finditer(text):
            clause = re.split(lx.CLAUSE_BREAK, text[: m.start()])[-1]
            if not (
                negation.search(clause[-NEGATION_WINDOW:])
                or hedge.search(clause)
                or re.match(lx.DEFECT_NONE_AFTER, text[m.end() :])
                or not _placed(defect, text, m)
            ):
                # Passage widened to whole words.
                start = text.rfind(" ", 0, max(m.start() - context, 0)) + 1 if m.start() > context else 0
                end = text.find(" ", m.end() + context)
                found.append((defect, text[start : end if end != -1 else len(text)].strip()))
    return found


def _defects(text: str) -> tuple[Defect, ...] | None:
    found = {d for d, _ in defect_mentions(text)}
    if found:
        # a generic "defect" in addition to a specific defect: redundant.
        if len(found) > 1:
            found.discard(Defect.OTHER)
        return tuple(found)
    return () if _rx(lx.NO_DEFECT).search(text) else None


_NUMBER = r"(\d{2,3}(?:[.,]\d)?)\s?(?:cm)?"


def _pit_to_pit(text: str) -> float | None:
    for keywords, factor in ((lx.CHEST_KEYWORDS, 0.5), (lx.PIT_KEYWORDS, 1.0)):
        kw = _rx(keywords).pattern
        gap = rf"[^0-9]{{0,{MEASURE_WINDOW}}}?"
        for rx in (re.compile(kw + gap + _NUMBER), re.compile(_NUMBER + gap + kw)):
            for m in rx.finditer(text):
                value = float(m.group(1).replace(",", ".")) * factor
                if 40 <= value <= 80:
                    return value
    return None


def _hooded(text: str) -> bool | None:
    if _rx(lx.NOT_HOODED).search(text):
        return False
    return True if _rx(lx.HOODED).search(text) else None


def _collab(text: str, key: str | None) -> str | None:
    leads = [r"collab(?:oration)?(?:\s(?:avec|with|con|mit))?\s+"]
    if key:  # "barbour x noah", "barbour international x noah"
        leads.insert(0, re.escape(key) + r"(?:\s[a-z]+)?\s+x\s+")
    for m in re.finditer("(?:" + "|".join(leads) + r")([a-z0-9][a-z0-9&'.\-]*)", text):
        partner = m.group(1).strip(".-'")
        if partner and partner not in lx.COLLAB_STOP:
            return partner
    return None


def imitates(title: str, brand: str | None) -> bool:
    """The title imitates the declared brand ("Giacca stile Barbour" filed as Barbour); "Belstaff (tipo Barbour)" does not."""
    key = brand_key(brand)
    if key is None:
        return False
    after = re.compile(_rx(lx.IMITATION).pattern + r"\s+(\S+(?: \S+)?)")
    return any(brand_key(m.group(1)) == key for m in after.finditer(normalize(title)))


def sleeveless(title: str) -> bool:
    """The title announces a sleeveless vest (out of scope)."""
    return bool(_rx(lx.GARMENT_TYPES[GarmentType.GILET]).search(_mask(normalize(title))))


def extract(item: ListingText) -> Extraction:
    """Jacket attributes read by rules from the title, the description, the site's material field and the OCR
    of the labels. For each field the first source that gives a value wins and is recorded; a few conventions of the
    annotation guide follow (a waxed jacket is a field jacket, a jacket to re-wax is waxed cotton)."""
    title, desc, ocr = normalize(item.title), normalize(item.description), normalize(item.ocr)
    brand = normalize(item.brand or "")
    key = brand_key(item.brand)
    values: dict[str, Any] = {}
    sources: dict[str, Source] = {}

    def put(field: str, value: Any, source: Source) -> None:
        if value is not None and field not in values:
            values[field] = value
            sources[field] = source

    def search(field: str, finder, texts: tuple[tuple[str, Source], ...]) -> None:
        for text, source in texts:
            if text:
                put(field, finder(text), source)

    text_ocr = ((title, Source.TEXT), (desc, Source.TEXT), (ocr, Source.OCR))
    masked = tuple((_mask(t), s) for t, s in text_ocr)
    if key:
        search("model_line", lambda t: _first(lx.MODEL_LINES[key], t), masked)
    specific = {g: p for g, p in lx.GARMENT_TYPES.items() if g not in lx.GENERIC_GARMENTS}
    generic = {g: p for g, p in lx.GARMENT_TYPES.items() if g in lx.GENERIC_GARMENTS}
    # No OCR for the type: labels describe details ("lined hood").
    search("garment_type", lambda t: _first(specific, t), masked[:2])
    if key and "model_line" in values:
        put("garment_type", lx.MODEL_GARMENT.get(key, {}).get(values["model_line"]), sources["model_line"])
    search("garment_type", lambda t: _first(generic, t), masked[:2])

    declared = material_from_attr(item.material_attr)
    in_text = next((m for t, s in masked if t and (m := _first(lx.MATERIALS, t))), None)
    if declared and in_text in lx.MATERIAL_REFINES.get(declared, ()):
        search("material", lambda t: _first(lx.MATERIALS, t), masked)
    put("material", declared, Source.VINTED)
    search("material", lambda t: _first(lx.MATERIALS, t), masked)
    # Annotation convention: a waxed jacket is a field jacket.
    if values.get("material") is Material.WAXED_COTTON and values.get("garment_type") in (None, GarmentType.JACKET):
        values["garment_type"], sources["garment_type"] = GarmentType.FIELD_JACKET, sources["material"]
    # Hashtags excluded for the era: "#vintage" is search-engine optimization, not information.
    untagged = tuple((_untag(t), s) for t, s in text_ocr[:2])
    search("era", lambda t: _first(lx.ERAS, t) or _year_era(t), untagged)
    search("made_in", lambda t: _first(lx.MADE_IN, t), text_ocr)
    search("lining", lambda t: _first(lx.LININGS, t), text_ocr[:2])
    search("hooded", _hooded, text_ocr[:2])
    search("collab", lambda t: _collab(t, key), ((f"{brand} {title}", Source.TEXT), (desc, Source.TEXT)))
    search(
        "reworked",
        lambda t: True if _rx(lx.REWORKED).search(t) else None,
        ((f"{brand} {title}", Source.TEXT), (desc, Source.TEXT)),
    )
    search("vintage", lambda t: True if _rx(lx.VINTAGE).search(t) else None, untagged)
    if "vintage" not in values and values.get("era") in VINTAGE_ERAS:
        put("vintage", True, sources["era"])
    search("defects", _defects, ((_untag(f"{title} . {desc}"), Source.TEXT),))
    # A jacket to be re-waxed is waxed cotton, whatever the Vinted attribute says (often "Coton",
    # or "Velours côtelé" because of the collar).
    if Defect.NEEDS_REWAX in values.get("defects", ()) and values.get("material") is not Material.WAXED_COTTON:
        values["material"], sources["material"] = Material.WAXED_COTTON, Source.TEXT
        if values.get("garment_type") in (None, GarmentType.JACKET):
            values["garment_type"], sources["garment_type"] = GarmentType.FIELD_JACKET, Source.TEXT
    search("seller_motivation", lambda t: _first(lx.MOTIVATION, t), ((f"{title} . {desc}", Source.TEXT),))
    search("pit_to_pit_cm", _pit_to_pit, ((f"{title} . {desc}", Source.TEXT),))

    return Extraction(listing_id=item.listing_id, attributes=JacketAttributes(**values), sources=sources)
