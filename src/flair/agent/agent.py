"""Stage 4, link 2: candidate inspection agent, with human review.

LangGraph graph with three nodes, one thread per listing, saved in SQLite (the
review may arrive hours later):
- `inspect`: a local multimodal LLM (Qwen3-VL 8B under MLX; Ollama as fallback) reads title, description, declared
  condition, photos (cover, label cropped by OCR) and the visual neighbours; it answers factual questions
  (brand, sleeves, defects, consistent condition, two sentences of explanation). A
  second, text-only call picks out the avowed defects (`avowed`): during
  inspection, text drowned among photos is read poorly. The
  verdict (deal / doubtful / reject) is computed in code from these
  facts. Text calls run first for the whole shortlist (instruction
  cache); an avowed defect or an imitation in the title decides without photos. If the sheet leaves
  "deal", the price is re-checked and explained in code (`agent_price.py`): the search by model, already
  applied at scoring, and where the gap comes from;
- `review`: interrupt, waiting for the decision taken on the review page;
- `record`: stores the review together with the agent's verdict (a growing eval set).

Local model, no paid LLM: Qwen3-VL 8B reads the images under MLX (`mlx_vision`), with Ollama as fallback when an
MLX answer is unreadable. The prompt receives hints from the earlier stages: avowed defects spotted by the lexicon,
label text read by OCR. Question-by-question eval: `agent_eval.py`.

    uv run python -m flair.agent.agent --db data/vinted.sqlite                 # inspect the shortlist
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sqlite3
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from flair import decisions
from flair.config import Paths
from flair.extract import lexicon as lx
from flair.extract.rules import _first, brand_key, defect_mentions, imitates
from flair.ingest.store import listing_info
from flair.schema import DEFECT_RULE, DIFFUSE_DEFECTS, Defect
from flair.text import normalize

MODEL = "qwen3-vl:8b-instruct"
ENGINE = "mlx"  # photo inspection goes through MLX (`mlx_vision`); Ollama is the fallback
OLLAMA = "http://127.0.0.1:11434/api/chat"
N_PHOTOS = 3  # ~400 tokens each; more photos find no additional defects (the model misses what is right in front of it)
IMAGE_SIDE = 800  # px: stored photos are ≤ 800 px, so they are sent as is; Ollama resizes them (~1,050 tokens each)
DESC_CHARS = 1500
TIMEOUT_S = 600
NUM_CTX = 8192  # the same window for both calls, so that Ollama keeps its context and the instructions in cache
MAX_OUTPUT = 1024  # tokens; a sheet takes ~110 (242 at most), the cap stops runaway answers
OCR_CHARS = 300
OCR_PHOTOS = 12  # the label (brand) is often beyond the photos sent to the model; local OCR is cheap
DEFECT_FR = {Defect.HOLE: "trou", Defect.STAIN: "tache", Defect.TEAR: "déchirure", Defect.WEAR: "usure",
             Defect.FADING: "décoloration", Defect.NEEDS_REWAX: "cire à refaire", Defect.BROKEN_ZIP: "fermeture cassée",
             Defect.MISSING_BUTTON: "bouton manquant", Defect.OTHER: "défaut"}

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


AVOWED = f"""Tu lis le titre et la description d'une annonce Vinted de veste d'occasion. Ta seule tâche : relever
les défauts que le vendeur avoue, dans n'importe quelle langue (français, italien, allemand, espagnol, anglais…),
même glissés au milieu d'un texte élogieux (« ottime condizioni, da far ricerare », « très bon état (défaut visible
sur photo) »). Règle : {DEFECT_RULE}
Pour chaque défaut avoué : sa catégorie, l'endroit (vide s'il n'est pas dit) et la citation exacte, copiée mot pour
mot du texte. N'invente rien : sans aveu dans le texte, liste vide."""


class Avowed(BaseModel):
    defects: list[Found]


def quoted(evidence: str, text: str) -> bool:
    e = normalize(evidence).strip(" «»\"'.…")
    return len(e) >= 3 and e in normalize(text)


def avowed(listing: dict[str, Any], model: str = MODEL, engine: Literal["ollama", "mlx"] = "ollama") -> list[Found]:
    """Avowed defects, from a text-only call: during inspection, drowned among photos, the text is read poorly.
    Kept only if the quote is found in the listing."""
    text = f"{listing['title']}\n{listing.get('description') or ''}"
    user = "\n".join([f"Annonce : {listing['title']}", f"État déclaré : {listing.get('condition') or '?'}",
                      f"Description : {(listing.get('description') or '(vide)')[:DESC_CHARS]}"])
    payload = {"model": model, "stream": False, "format": Avowed.model_json_schema(),
               "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": MAX_OUTPUT},
               "messages": [{"role": "system", "content": AVOWED}, {"role": "user", "content": user}]}
    found = None
    if engine == "mlx":
        try:
            # The schema stays out of the instructions: placed there, it makes the model miss avowed defects that Ollama reads
            # ; the grammar alone enforces the structure.
            found = Avowed.model_validate(ask_json(AVOWED, user, schema=Avowed.model_json_schema())[0]).defects
        except Exception:
            pass
    if found is None:
        r = httpx.post(OLLAMA, json=payload, timeout=TIMEOUT_S)
        r.raise_for_status()
        found = Avowed.model_validate_json(r.json()["message"]["content"]).defects
    return [d.model_copy(update={"source": "texte"}) for d in found if quoted(d.evidence, text)]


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


NO_BRAND = {"", "vide", "aucune", "aucun", "illisible", "inconnue", "inconnu", "none", "n/a", "unknown"}  # the model writes "vide" ("empty")
BRAND_CLOSE = 0.75  # a real brand misread ("sandio PARIS", "ARC TERYK") scores ≥ 0.83; a different brand ≤ 0.48


# Brands of fabric, insulation or zip, read on a composition label: not the garment's brand
# (e.g. "Luxury Fabric MOON" on a Barbour, "Thermore" on a Barracuta).
COMPONENTS = ("moon", "thermore", "primaloft", "thinsulate", "polartec", "gore-tex", "goretex", "sympatex", "cordura",
              "ykk", "riri", "lampo", "dupont", "teflon", "coolmax", "loro piana", "vitale barberis", "halley stevensons")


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
    return max(SequenceMatcher(None, s[i:i + len(d)], d).ratio() for i in range(max(1, len(s) - len(d) + 1))) >= BRAND_CLOSE


def other_brand(seen: str | None, declared: str | None) -> bool:
    """The brand read is not the declared brand ("Carhartt" and "Carhartt WIP" are the same), within one or two
    letters: the label is often misread."""
    if not read_brand(seen) or "|" in (seen or ""):  # copied OCR fragments ("MA | R. ESTAN"), not a brand read
        return False
    key = brand_key(declared)
    if key and _first(lx.MODEL_LINES[key], normalize(seen or "")):  # a model of the brand ("Liddesdale") is not another brand
        return False
    s, d = (re.sub(r"[^a-z0-9]", "", normalize(x or "")) for x in (seen, declared))
    if not s or not d or s in d or d in s:
        return False
    close = max(SequenceMatcher(None, s[i:i + len(d)], d).ratio() for i in range(max(1, len(s) - len(d) + 1)))
    return close < BRAND_CLOSE and (brand_key(seen) is None or brand_key(seen) != brand_key(declared))


def decide(c: Checks, imitation: bool = False, mismatch: bool = False, same: bool = False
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


def encode(path: Path) -> str:
    """Photo (AVIF) → reduced base64 JPEG, for the model."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=85)
    return base64.b64encode(out.getvalue()).decode()


def labels(photos: list[Path]) -> tuple[str, Image.Image | None]:
    """Text read on the photos (labels: brand, "Made in", model code) and the cropped label: the text
    area of the photo where OCR reads the most letters. Empty outside macOS."""
    try:
        from flair.extract.ocr import label_crop, read_boxes
    except ImportError:
        return "", None
    seen: list[str] = []
    best: tuple[int, Path | None, list] = (0, None, [])
    for p in photos[:OCR_PHOTOS]:
        try:
            boxes = read_boxes(p)
        except Exception:
            continue
        t = " ".join(w for text, _ in boxes for w in text.split() if any(c.isalpha() for c in w))  # not digit sequences
        if t and t not in seen:
            seen.append(t)
        words = [(text, b) for text, b in boxes if sum(c.isalpha() for c in text) >= 3]  # a label, not a tape measure
        if (n := sum(sum(c.isalpha() for c in text) for text, _ in words)) > best[0]:
            best = (n, p, words)
    crop = None
    if best[1] is not None:
        try:
            crop = label_crop(best[1], best[2])
        except Exception:
            pass
    return " | ".join(seen), crop


def ocr_text(photos: list[Path]) -> str:
    return labels(photos)[0]


def hints(listing: dict[str, Any], ocr: str) -> list[str]:
    """Hints from stage 1: avowed defects spotted by the lexicon, label text."""
    out = []
    text = normalize(f"{listing.get('title') or ''} . {listing.get('description') or ''}")
    if mentions := defect_mentions(text, context=20):
        out.append("défauts avoués dans le texte : "
                   + " ; ".join(f"{DEFECT_FR[d]} (« {snip} »)" for d, snip in mentions[:4]))
    if ocr:
        out.append(f"texte lu sur les photos : {ocr[:OCR_CHARS]}")
    return out


def prompt(listing: dict[str, Any], tips: list[str] | None = None, prices: bool = True) -> str:
    """`prices=False`: no price and no neighbouring jackets. The price is judged by the price model, so under MLX the
    inspection leaves it out, which keeps the prompt short."""
    lines = [f"Annonce : {listing['title']}",
             f"Marque déclarée : {listing.get('brand') or '?'} · état déclaré : {listing.get('condition') or '?'}"
             f" · taille : {listing.get('size') or '?'}"]
    if prices:
        lines.append(f"Prix : {listing['price']:.0f} €")
    if prices and listing.get("p50"):
        lines[-1] += (f" ; prix habituel pour une veste semblable : {listing['p50']:.0f} €"
                      f" (bas de fourchette {listing['low']:.0f} €)")
    if prices and listing.get("neighbours"):
        lines.append("Vestes visuellement proches de la même marque :")
        lines += [f"- {n.get('title') or '?'} ({n.get('condition') or '?'}) : {n['price']:.0f} €"
                  for n in listing["neighbours"]]
    lines.append(f"Description : {(listing.get('description') or '(vide)')[:DESC_CHARS]}")
    if tips:
        lines.append("Indices automatiques (à vérifier, ils peuvent se tromper) :")
        lines += [f"- {t}" for t in tips]
    return "\n".join(lines)


def without_photos(listing: dict[str, Any], read: list[Found]) -> dict[str, Any] | None:
    """Verdict without looking at the photos when the text is enough: an imitation ("style Barbour") is rejected,
    an avowed defect makes the listing doubtful whatever the photos show. A listing with an avowed defect that
    vision would have rejected for its brand stays flagged, as doubtful."""
    imitation = imitates(listing["title"], listing.get("brand"))
    defects = counted([d.model_dump(mode="json") for d in read])
    if not imitation and not defects:
        return None
    why = "le titre imite la marque" if imitation else "défaut avoué dans l'annonce"
    c = Checks(brand_seen="", jacket_with_sleeves=True, off_brand=False, womens=False, defects=read, reworked=False,
               condition_matches=True, explanation=f"Photos non regardées : {why}.")
    return c.model_dump() | {"imitation": imitation, "brand_mismatch": False, "verdict": decide(c, imitation),
                             "photos_seen": False, "hints": []}


def summary(c: Checks) -> str:
    """The explanation is written in code from the facts: under MLX the model does not write it."""
    brand = c.brand_seen.strip()
    parts = [f"Marque lue : {brand}." if normalize(brand).strip(" .«»\"'") not in NO_BRAND else "Marque illisible."]
    if not c.jacket_with_sleeves:
        parts.append("Pas une veste à manches.")
    if c.off_brand:
        parts.append("Pas de la marque annoncée.")
    parts.append("Défauts : " + " ; ".join(f"{DEFECT_FR[d.kind]}{f' ({d.where})' if d.where else ''}, « {d.evidence} »"
                                            for d in c.defects) + "." if c.defects else "Aucun défaut relevé.")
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
    return f"\nRéponds uniquement par un objet JSON conforme à ce schéma, {note} :\n" + json.dumps(schema, ensure_ascii=False)


MLX_RULE = json_rule(_schema_without_explanation(), "sans autre champ ni explication")
_inspectors: dict[str, Any] = {}


def ask_json(system: str, user: str, images: list[Image.Image] | None = None, schema: dict[str, Any] | None = None
             ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """An MLX call (`mlx_vision`): a single model loaded, the instructions of each call type kept in cache,
    the answer guided by `schema`. The JSON answer once read, or None if it is unreadable (the call then falls back to Ollama)."""
    from flair.agent import mlx_vision

    if system not in _inspectors:
        _inspectors[system] = mlx_vision.Inspector(system, schema)
    text, timing = _inspectors[system](user, images or [])
    try:
        return json.loads(re.search(r"\{.*\}", text, re.S).group(0)), timing
    except Exception:
        return None, timing


def ask_mlx(listing: dict[str, Any], tips: list[str], photos: list[Path], crop: Image.Image | None
            ) -> tuple[Checks | None, dict[str, Any]]:
    """Inspection through MLX (`mlx_vision`): cover and one other photo, reduced, with the cropped label legible.
    No output constrained to the schema: an unreadable answer returns None (the call then falls back to Ollama)."""
    from flair.agent import mlx_vision

    shown = []
    for p in photos[:N_PHOTOS - (crop is not None)]:
        with Image.open(p) as im:
            shown.append(mlx_vision.sized(im, mlx_vision.PHOTO_SIDE))
    images = shown[:1] + ([mlx_vision.sized(crop, mlx_vision.LABEL_SIDE)] if crop is not None else []) + shown[1:]
    reply, timing = ask_json(SYSTEM + MLX_RULE, prompt(listing, tips, prices=False), images, _schema_without_explanation())
    try:
        c = Checks.model_validate((reply or {}) | {"explanation": ""})
    except Exception:
        return None, timing
    return c, timing | {"engine": "mlx"}


def ask(listing: dict[str, Any], photos: list[Path], model: str = MODEL, with_hints: bool = True,
        read: list[Found] | None = None, engine: Literal["ollama", "mlx"] = "ollama") -> dict[str, Any]:
    """A call to the local model; verdict added in code. `read`: avowed defects already picked out (`avowed`), otherwise
    picked out here. `engine`: Ollama (output constrained to the Checks schema) or MLX (`ask_mlx`)."""
    ocr, crop = labels(photos) if with_hints or engine == "mlx" else ("", None)
    tips = hints(listing, ocr) if with_hints else []
    c = None
    if engine == "mlx":
        c, timing = ask_mlx(listing, tips, photos, crop)
    if c is None:
        payload = {"model": model, "stream": False, "format": Checks.model_json_schema(),
                   "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": MAX_OUTPUT},
                   "messages": [{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": prompt(listing, tips),
                                 "images": [encode(p) for p in photos[:N_PHOTOS]]}]}
        r = httpx.post(OLLAMA, json=payload, timeout=TIMEOUT_S)
        r.raise_for_status()
        out = r.json()
        c = Checks.model_validate_json(out["message"]["content"])
        # Where the time goes: reading the prompt (text + images) versus writing the answer.
        timing = {"prompt_tokens": out.get("prompt_eval_count"), "prompt_s": round(out.get("prompt_eval_duration", 0) / 1e9, 1),
                  "output_tokens": out.get("eval_count"), "output_s": round(out.get("eval_duration", 0) / 1e9, 1),
                  "load_s": round(out.get("load_duration", 0) / 1e9, 1), "engine": "ollama"}
    c.defects = merge(c.defects, avowed(listing, model) if read is None else read)
    if timing["engine"] == "mlx":
        c.explanation = summary(c)
    imitation = imitates(listing["title"], listing.get("brand"))
    mismatch = other_brand(c.brand_seen, listing.get("brand"))
    same = same_brand(c.brand_seen, listing.get("brand"))
    # Whether a brand was read: without one, a "deal" verdict is much less reliable;
    # the verdict stays, the sheet flags it so that it is checked first.
    return c.model_dump() | {"imitation": imitation, "brand_mismatch": mismatch, "brand_read": read_brand(c.brand_seen),
                             "verdict": decide(c, imitation, mismatch, same),
                             "hints": tips, "timing": timing}


# --- Graph ---------------------------------------------------------------------------------------

class State(TypedDict):
    listing_id: int
    listing: dict[str, Any]
    photos: list[str]  # absolute paths
    verdict: NotRequired[dict[str, Any] | None]
    review: NotRequired[dict[str, Any]]


def checkpoints(agent_db: Path):
    from langgraph.checkpoint.sqlite import SqliteSaver

    return SqliteSaver(sqlite3.connect(agent_db.with_name(agent_db.stem + "_checkpoints.sqlite"),
                                       check_same_thread=False))


def load_pricer(agent_db: Path):
    """Price model of the last scoring pass (`config.Paths.pricer`, next to the databases), if it exists."""
    import pickle


    path = Paths.in_dir(agent_db.parent).pricer
    return pickle.loads(path.read_bytes()) if path.exists() else None


def build(agent_db: Path, model: str = MODEL, loop: bool = False, pricer: Any = None, engine: str = ENGINE):
    """`pricer`: the pass's price model; if given, the price agent re-checks the candidates still marked "deal".
    `engine`: inspection engine (text calls stay on Ollama)."""
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    from flair.agent.mlx_vision import MODEL as mlx_model

    run = ask
    if loop:
        from flair.agent.agent_loop import investigate as run

    def inspect(state: State) -> dict[str, Any]:
        conn = decisions.connect(agent_db)
        t0 = time.monotonic()
        try:
            read = state["listing"].get("avowed")  # picked out in advance by inspect_shortlist (Ollama cache)
            extra = {"read": [Found(**d) for d in read]} if read is not None and run is ask else {}
            quick = without_photos(state["listing"], extra["read"]) if extra else None
            if run is ask:
                extra["engine"] = engine
            v = quick or run(state["listing"], [Path(p) for p in state["photos"]], model, **extra)
            if pricer is not None and v["verdict"] == "affaire" and state["listing_id"] in pricer.rows:
                from flair.agent.agent_price import check as check_price

                v["price_check"] = check_price(state["listing"], pricer)  # rule and explanation, in code
                if not v["price_check"]["still_deal"]:  # the price gap is explained: not a deal
                    v["verdict"] = "a_ecarter"
            used = mlx_model if (v.get("timing") or {}).get("engine") == "mlx" else model
            decisions.save_verdict(conn, state["listing_id"], used, v, time.monotonic() - t0)
            return {"verdict": v}
        except Exception as e:  # the thread continues: human review stays possible without an agent opinion
            decisions.save_verdict(conn, state["listing_id"], model, None, time.monotonic() - t0, repr(e)[:300])
            return {"verdict": None}

    def review(state: State) -> dict[str, Any]:
        return {"review": interrupt({"listing_id": state["listing_id"], "verdict": state.get("verdict")})}

    def record(state: State) -> dict[str, Any]:
        r = state.get("review") or {}
        decisions.save_review(decisions.connect(agent_db), state["listing_id"], r["decision"],
                                r.get("reason"), r.get("note"))
        return {}

    g = StateGraph(State)
    g.add_node("inspect", inspect)
    g.add_node("review", review)
    g.add_node("record", record)
    g.add_edge(START, "inspect")
    g.add_edge("inspect", "review")
    g.add_edge("review", "record")
    g.add_edge("record", END)
    return g.compile(checkpointer=checkpoints(agent_db))


def thread(listing_id: int) -> dict[str, Any]:
    return {"configurable": {"thread_id": str(listing_id)}}


def resume_with_review(agent_db: Path, listing_id: int, decision: str, reason: str | None = None,
                       note: str | None = None) -> None:
    """Human review: resumes the agent's thread if it is waiting, otherwise records directly."""
    from langgraph.types import Command

    graph = build(agent_db)
    if graph.get_state(thread(listing_id)).next == ("review",):
        graph.invoke(Command(resume={"decision": decision, "reason": reason, "note": note}), thread(listing_id))
    else:
        decisions.save_review(decisions.connect(agent_db), listing_id, decision, reason, note)


def inspect_shortlist(db: Path, agent_db: Path, images_dir: Path, model: str = MODEL, limit: int | None = None,
                      loop: bool = False, engine: str = ENGINE) -> None:

    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    store = decisions.connect(agent_db)
    pricer = load_pricer(agent_db)
    graph = build(agent_db, model, loop, pricer, engine)
    todo = [r for r in decisions.shortlist(store) if r["agent"] is None and r["state"] not in ("sold", "reserved", "gone")
            and not graph.get_state(thread(r["listing_id"])).values][:limit]
    neighbours = {r["listing_id"]: json.loads(r["neighbours"]) for r in todo}
    info = listing_info(conn, [r["listing_id"] for r in todo] + [n["listing_id"] for ns in neighbours.values() for n in ns])
    print(f"{len(todo)} candidates à inspecter avec {model} ({engine} pour les photos)")
    listings = {}
    for r in todo:
        lid = r["listing_id"]
        listings[lid] = dict(r) | info.get(lid, {}) | {"neighbours": [
            n | {k: info.get(n["listing_id"], {}).get(k) for k in ("title", "condition")} for n in neighbours[lid]]}
        listings[lid].pop("agent", None)
    # All text calls first, then all inspections: each series finds its instructions in
    # Ollama's cache. A failure here sends the text call back to the inspection.
    t0 = time.monotonic()
    for lid, listing in listings.items():
        try:
            listing["avowed"] = [d.model_dump(mode="json") for d in avowed(listing, model, engine)]
        except Exception:
            pass
    print(f"  défauts avoués lus en {time.monotonic() - t0:.0f} s")
    for k, r in enumerate(todo, 1):
        lid = r["listing_id"]
        listing = listings[lid]
        t0 = time.monotonic()
        state = graph.invoke({"listing_id": lid, "listing": listing,
                              "photos": [str(images_dir / p) for p in info.get(lid, {}).get("photos", [])]},
                             thread(lid))
        v = state.get("verdict")
        print(f"  [{k}/{len(todo)}] {time.monotonic() - t0:4.0f} s  {(v or {}).get('verdict', 'erreur'):<10} "
              f"{r['price']:>5.0f} € / {r['p50']:>4.0f} €  {listing.get('title', '')[:55]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--agent-db", type=Path, default=None, help="défaut : <db>/../agent.sqlite")
    ap.add_argument("--images", type=Path, default=None, help="défaut : <db>/../images")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--loop", action="store_true", help="agent à outils (agent_loop) au lieu de l'appel unique")
    ap.add_argument("--engine", choices=("mlx", "ollama"), default=ENGINE, help="moteur de l'inspection des photos")
    args = ap.parse_args()
    images = args.images or Paths(args.db).images
    inspect_shortlist(args.db, args.agent_db or Paths(args.db).agent_db, images, args.model, args.limit, args.loop, args.engine)


if __name__ == "__main__":
    main()
