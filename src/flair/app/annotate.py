"""Blind annotation tool for a sample (eval ground truth).

No pre-filling by rules or a model: the annotator starts from an
empty form, with the text, the sheet's attributes and all the photos.
Each record is validated by `JacketAttributes` then written to a
jsonl (one line per listing, in sample order); work resumes where
it stopped.

    uv run flair eval annotate --sample data/eval/eval_v1.jsonl
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from flair.config import Paths
from flair.extract import lexicon
from flair.extract.rules import brand_key
from flair.schema import (
    DEFECT_RULE,
    SCHEMA_VERSION,
    Defect,
    Era,
    GarmentType,
    JacketAttributes,
    Lining,
    MadeIn,
    Material,
    Motivation,
)

LABELS: dict[str, dict[str, str]] = {
    "garment_type": {
        "jacket": "Veste (sans type précis)",
        "coat": "Manteau (sans type précis)",
        "bomber": "Bomber",
        "parka": "Parka",
        "field_jacket": "Field jacket",
        "harrington": "Harrington",
        "quilted": "Matelassée",
        "puffer": "Doudoune",
        "fleece": "Polaire",
        "hardshell": "Hardshell",
        "softshell": "Softshell",
        "windbreaker": "Coupe-vent / anorak",
        "gilet": "Gilet sans manches",
        "overshirt": "Surchemise",
        "chore": "Chore / veste de travail",
        "trench": "Trench",
        "peacoat": "Caban",
        "biker": "Biker / moto",
        "denim_jacket": "Veste en jean",
        "varsity": "Varsity / teddy",
    },
    "material": {
        "waxed_cotton": "Coton ciré",
        "cotton_canvas": "Toile de coton (canvas, duck)",
        "cotton": "Coton",
        "denim": "Denim",
        "corduroy": "Velours côtelé",
        "wool": "Laine",
        "leather": "Cuir",
        "suede": "Daim",
        "down": "Duvet",
        "fleece": "Polaire",
        "technical_shell": "Membrane technique (Gore-Tex…)",
        "synthetic": "Synthétique (polyester, nylon)",
    },
    "era": {e.value: e.value for e in Era},
    "made_in": {
        "uk": "Royaume-Uni",
        "usa": "États-Unis",
        "italy": "Italie",
        "other_europe": "Autre Europe",
        "asia": "Asie",
        "other": "Autre",
    },
    "lining": {
        "pile": "Polaire / sherpa (synthétique)",
        "quilted": "Matelassée / thermique",
        "blanket": "Couverture",
        "shearling": "Peau lainée (vrai mouton)",
        "unlined": "Non doublée",
    },
    "defects": {
        "hole": "Trou",
        "stain": "Tache",
        "tear": "Déchirure / accroc",
        "wear": "Usure marquée",
        "fading": "Décoloration",
        "needs_rewax": "À recirer",
        "broken_zip": "Fermeture cassée",
        "missing_button": "Bouton manquant",
        "other": "Autre défaut",
    },
    "seller_motivation": {"urgent": "Urgent", "negotiable": "Négociable", "firm": "Prix ferme"},
}
ENUMS = {
    "garment_type": GarmentType,
    "material": Material,
    "era": Era,
    "made_in": MadeIn,
    "lining": Lining,
    "defects": Defect,
    "seller_motivation": Motivation,
}
assert all(set(LABELS[k]) == {e.value for e in enum} for k, enum in ENUMS.items()), "missing labels"


class Annotation(BaseModel):
    attributes: JacketAttributes
    excluded: bool = False  # off-topic listing (not a jacket, lot, photo of another item)
    notes: str = ""
    seconds: float | None = None


class Store:
    """Annotations rewritten entirely at each save.

    The file is re-read before each write: a correction made on the side
    (conventions applied by script) is not overwritten by the in-memory state.
    """

    def __init__(self, sample: Path, out: Path):
        self.items = [json.loads(line) for line in sample.read_text().split("\n") if line.strip()]
        self.order = [it["listing_id"] for it in self.items]
        self.out = out
        self.done: dict[int, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        if self.out.exists():
            self.done = {
                (rec := json.loads(line))["listing_id"]: rec
                for line in self.out.read_text().split("\n")
                if line.strip()
            }

    def save(self, listing_id: int, ann: Annotation) -> dict[str, Any]:
        """Records one annotation, after reading the file again, and rewrites it in the sample's order through a
        temporary file, so a crash never leaves it half written."""
        if listing_id not in self.order:
            raise KeyError(listing_id)
        rec = {
            "listing_id": listing_id,
            "schema_version": SCHEMA_VERSION,
            "annotated_at": int(time.time()),
            **json.loads(ann.model_dump_json()),
        }
        self.reload()
        self.done[listing_id] = rec
        tmp = self.out.with_suffix(".tmp")
        tmp.write_text(
            "".join(json.dumps(self.done[i], ensure_ascii=False) + "\n" for i in self.order if i in self.done)
        )
        tmp.replace(self.out)
        return rec


def create_app(sample: Path, out: Path, images_dir: Path) -> FastAPI:
    store = Store(sample, out)
    app = FastAPI(title="Annotation")
    app.mount("/images", StaticFiles(directory=images_dir), name="images")

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return (Path(__file__).parent / "static" / "annotate.html").read_text()

    @app.get("/api/schema")
    def schema() -> dict[str, Any]:
        return {"labels": LABELS, "version": SCHEMA_VERSION, "defect_rule": DEFECT_RULE}

    @app.get("/api/items")
    def items() -> list[dict[str, Any]]:
        """Every listing of the sample as the annotation page shows it: its fields, the known model lines of its
        brand, and its annotation if there is one."""
        store.reload()
        out = []
        for it in store.items:
            key = brand_key(it.get("brand"))
            out.append(
                {
                    **{
                        k: it.get(k)
                        for k in (
                            "listing_id",
                            "niche",
                            "brand",
                            "condition",
                            "size",
                            "title",
                            "description",
                            "price_cents",
                            "url",
                            "photos",
                        )
                    },
                    "attributes": {k: v for k, v in (it.get("attributes") or {}).items() if k != "upload_date"},
                    "models": list(lexicon.MODEL_LINES.get(key, {})) if key else [],
                    "annotation": store.done.get(it["listing_id"]),
                }
            )
        return out

    @app.post("/api/annotations/{listing_id}")
    def save(listing_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            ann = Annotation.model_validate(payload)
        except ValidationError as e:
            raise HTTPException(422, [f"{'.'.join(map(str, err['loc']))} : {err['msg']}" for err in e.errors()])
        try:
            return store.save(listing_id, ann)
        except KeyError:
            raise HTTPException(404, f"annonce {listing_id} absente de l'échantillon")

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: <sample>.annotations.jsonl")
    ap.add_argument("--images", type=Path, default=Paths.default().images)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    out = args.out or args.sample.with_suffix(".annotations.jsonl")
    uvicorn.run(create_app(args.sample, out, args.images), host="127.0.0.1", port=args.port)
