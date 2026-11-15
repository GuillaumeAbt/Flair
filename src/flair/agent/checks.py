"""What the vision model answers: facts about a listing, never a verdict."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from flair.schema import Defect


class Found(BaseModel):
    kind: Defect = Field(description="hole = trou ; stain = tache ; tear = accroc, déchirure, couture défaite ; "
                                     "wear = usure ou frottement ; fading = décoloration ; needs_rewax = cire à refaire ; "
                                     "broken_zip = fermeture ou pression cassée ; missing_button = bouton manquant ; "
                                     "other = abrasion, pièce manquante, « défaut » avoué sans précision")
    where: str = Field(description="endroit sur la veste (col, manche gauche, doublure…) ; vide s'il n'est pas connu")
    source: Literal["texte", "photo"]
    evidence: str = Field(description="citation exacte du texte, ou ce que tu vois sur la photo")


class Checks(BaseModel):
    """What the model answers: facts, no verdict."""
    # Before the booleans: otherwise the model rules on `off_brand`, then names the other brand in the explanation
    # (e.g. Pull & Bear, Benchmark, Wellington of Bilmore).
    brand_seen: str = Field(description="marque lue sur l'étiquette ou un logo, telle quelle ; vide si illisible")
    jacket_with_sleeves: bool
    off_brand: bool = Field(description="pas de la marque annoncée : « style », « type », contrefaçon visible")
    womens: bool = Field(description="coupe femme (information seulement)")
    defects: list[Found]
    reworked: bool = Field(description="retouchée : manches raccourcies, poignets modifiés, customisée")
    condition_matches: bool = Field(description="l'état déclaré est cohérent avec les défauts relevés")
    explanation: str


class Avowed(BaseModel):
    defects: list[Found]
