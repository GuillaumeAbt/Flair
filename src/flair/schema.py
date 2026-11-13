"""Schema of a jacket: the contract shared by extraction, annotation, eval and API.

Contains only what the sheet does not already give in a structured way: brand,
declared condition, colour, size and price stay in `Listing` / the source's
attributes. `None` always means "no information", never "no".
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "v1"


class GarmentType(StrEnum):
    JACKET = "jacket"  # short jacket with no more specific type
    COAT = "coat"  # long coat with no more specific type
    BOMBER = "bomber"
    PARKA = "parka"
    FIELD_JACKET = "field_jacket"
    HARRINGTON = "harrington"
    QUILTED = "quilted"
    PUFFER = "puffer"
    FLEECE = "fleece"
    HARDSHELL = "hardshell"
    SOFTSHELL = "softshell"
    WINDBREAKER = "windbreaker"
    GILET = "gilet"
    OVERSHIRT = "overshirt"
    CHORE = "chore"
    TRENCH = "trench"
    PEACOAT = "peacoat"
    BIKER = "biker"
    DENIM_JACKET = "denim_jacket"
    VARSITY = "varsity"


class Material(StrEnum):
    """Main material (the outer; down wins over the shell)."""

    WAXED_COTTON = "waxed_cotton"
    COTTON_CANVAS = "cotton_canvas"
    COTTON = "cotton"
    DENIM = "denim"
    CORDUROY = "corduroy"
    WOOL = "wool"
    LEATHER = "leather"
    SUEDE = "suede"
    DOWN = "down"
    FLEECE = "fleece"
    TECHNICAL_SHELL = "technical_shell"  # waterproof-breathable membrane (Gore-Tex…)
    SYNTHETIC = "synthetic"


class Era(StrEnum):
    """Decade of manufacture."""

    S1960 = "1960s"
    S1970 = "1970s"
    S1980 = "1980s"
    S1990 = "1990s"
    S2000 = "2000s"
    S2010 = "2010s"
    S2020 = "2020s"


VINTAGE_ERAS = frozenset({Era.S1960, Era.S1970, Era.S1980, Era.S1990})


class MadeIn(StrEnum):
    UK = "uk"
    USA = "usa"
    ITALY = "italy"
    OTHER_EUROPE = "other_europe"
    ASIA = "asia"
    OTHER = "other"


class Lining(StrEnum):
    PILE = "pile"  # fleece, warm pile, synthetic sherpa
    QUILTED = "quilted"  # quilted, thermal
    BLANKET = "blanket"  # blanket (Carhartt Detroit)
    SHEARLING = "shearling"  # shearling: real turned sheepskin only
    UNLINED = "unlined"


class Defect(StrEnum):
    HOLE = "hole"
    STAIN = "stain"
    TEAR = "tear"  # snag, tear, undone seam
    WEAR = "wear"  # wear or rubbing attached to a place: worn collar, frayed cuffs
    FADING = "fading"  # fading attached to a place: collar, logo
    NEEDS_REWAX = "needs_rewax"
    BROKEN_ZIP = "broken_zip"
    MISSING_BUTTON = "missing_button"
    OTHER = "other"  # abrasion, missing part, avowed "defect" without detail


# Wear and fading are diffuse: they count only when attached to a place.
DIFFUSE_DEFECTS = frozenset({Defect.WEAR, Defect.FADING})

# Single definition, reused as is by the annotation guide and the agent's prompt.
DEFECT_RULE = (
    "Un défaut se nomme et se localise. Un dommage précis compte, avoué par le vendeur ou vu sur une photo, même "
    "sans endroit : trou, tache, accroc ou déchirure, couture défaite, abrasion, fermeture ou pression cassée, "
    "bouton ou pièce manquante, cire à refaire, « défaut » avoué. L'usure, les frottements et la décoloration ne "
    "comptent que rattachés à un endroit (col élimé, poignets effilochés, coudes usés, logo décoloré). Une mention "
    "générale n'est pas un défaut (patine, « traces d'usure », « usure naturelle », « légèrement frotté », "
    "« faded ») : l'état déclaré et le score d'usure la couvrent. La patine n'en est jamais un, même localisée : c'est "
    "la matière (cuir, coton ciré) qui vieillit, pas un dommage. Une retouche (manches raccourcies, « cuffs "
    "modified ») n'est pas un défaut : elle se note « retouchée » (reworked)."
)


class Motivation(StrEnum):
    URGENT = "urgent"
    NEGOTIABLE = "negotiable"
    FIRM = "firm"


class Source(StrEnum):
    VINTED = "vinted"  # attribute of the sheet
    TEXT = "text"  # rules on title + description
    OCR = "ocr"  # rules on the text read on the photos
    VISION = "vision"  # head trained on image embeddings
    HUMAN = "human"  # annotation


class JacketAttributes(BaseModel):
    """Values only: the extraction output as well as the annotation's ground truth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    garment_type: GarmentType | None = None
    # Canonical key of the brand's dictionary (flair.extract.lexicon.MODEL_LINES).
    model_line: str | None = Field(default=None, pattern=r"^[a-z0-9_]+$")
    material: Material | None = None
    vintage: bool | None = None
    era: Era | None = None
    made_in: MadeIn | None = None
    reworked: bool | None = None
    lining: Lining | None = None
    hooded: bool | None = None
    # Partner of a collaboration ("Barbour x Noah" → "noah").
    collab: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9 &'.-]*$", max_length=30)
    pit_to_pit_cm: float | None = Field(default=None, ge=40, le=80)
    # None: no information; (): the seller claims "no defects".
    defects: tuple[Defect, ...] | None = None
    seller_motivation: Motivation | None = None

    @field_validator("defects")
    @classmethod
    def _sorted_unique(cls, v: tuple[Defect, ...] | None) -> tuple[Defect, ...] | None:
        return None if v is None else tuple(sorted(set(v)))

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        if self.vintage is False and self.era in VINTAGE_ERAS:
            raise ValueError(f"era={self.era} incompatible avec vintage=False")
        if Defect.NEEDS_REWAX in (self.defects or ()) and self.material not in (None, Material.WAXED_COTTON):
            raise ValueError("needs_rewax réservé au coton ciré")
        return self

    def filled(self) -> set[str]:
        return {k for k, v in self if v is not None}


class Extraction(BaseModel):
    """Extraction result for a listing, with the provenance of each field."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["v1"] = SCHEMA_VERSION
    listing_id: int
    attributes: JacketAttributes
    sources: dict[str, Source]
    # Probability from the classification head, `vision` fields only.
    confidence: dict[str, float] = {}

    @model_validator(mode="after")
    def _provenance(self) -> Self:
        filled = self.attributes.filled()
        if set(self.sources) != filled:
            raise ValueError(f"sources {sorted(self.sources)} ≠ champs renseignés {sorted(filled)}")
        vision = {k for k, s in self.sources.items() if s is Source.VISION}
        if set(self.confidence) != vision:
            raise ValueError("confidence attendue exactement pour les champs vision")
        return self
