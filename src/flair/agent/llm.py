"""Calls to the local vision model: MLX first (`mlx_vision`), Ollama as fallback. The verdict is added in code."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import httpx
from PIL import Image

from flair.agent import pictures
from flair.agent.checks import Avowed, Checks, Found
from flair.agent.decide import decide, merge, other_brand, quoted, read_brand, same_brand
from flair.agent.prompts import (
    AVOWED,
    DESC_CHARS,
    MLX_RULE,
    SYSTEM,
    _schema_without_explanation,
    hints,
    prompt,
    summary,
)
from flair.extract.rules import imitates

MODEL = "qwen3-vl:8b-instruct"
ENGINE = "mlx"  # photo inspection goes through MLX (`mlx_vision`); Ollama is the fallback
OLLAMA = "http://127.0.0.1:11434/api/chat"
N_PHOTOS = 3  # ~400 tokens each; more photos find no additional defects (the model misses what is right in front of it)
TIMEOUT_S = 600
NUM_CTX = 8192  # the same window for both calls, so that Ollama keeps its context and the instructions in cache
MAX_OUTPUT = 1024  # tokens; a sheet takes ~110 (242 at most), the cap stops runaway answers
_inspectors: dict[str, Any] = {}


def avowed(listing: dict[str, Any], model: str = MODEL, engine: Literal["ollama", "mlx"] = "ollama") -> list[Found]:
    """Avowed defects, from a text-only call: during inspection, drowned among photos, the text is read poorly.
    Kept only if the quote is found in the listing."""
    text = f"{listing['title']}\n{listing.get('description') or ''}"
    user = "\n".join(
        [
            f"Annonce : {listing['title']}",
            f"État déclaré : {listing.get('condition') or '?'}",
            f"Description : {(listing.get('description') or '(vide)')[:DESC_CHARS]}",
        ]
    )
    payload = {
        "model": model,
        "stream": False,
        "format": Avowed.model_json_schema(),
        "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": MAX_OUTPUT},
        "messages": [{"role": "system", "content": AVOWED}, {"role": "user", "content": user}],
    }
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


def ask_json(
    system: str, user: str, images: list[Image.Image] | None = None, schema: dict[str, Any] | None = None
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


def ask_mlx(
    listing: dict[str, Any], tips: list[str], photos: list[Path], crop: Image.Image | None
) -> tuple[Checks | None, dict[str, Any]]:
    """Inspection through MLX (`mlx_vision`): cover and one other photo, reduced, with the cropped label legible.
    No output constrained to the schema: an unreadable answer returns None (the call then falls back to Ollama)."""
    from flair.agent import mlx_vision

    shown = []
    for p in photos[: N_PHOTOS - (crop is not None)]:
        with Image.open(p) as im:
            shown.append(mlx_vision.sized(im, mlx_vision.PHOTO_SIDE))
    images = shown[:1] + ([mlx_vision.sized(crop, mlx_vision.LABEL_SIDE)] if crop is not None else []) + shown[1:]
    reply, timing = ask_json(
        SYSTEM + MLX_RULE, prompt(listing, tips, prices=False), images, _schema_without_explanation()
    )
    try:
        c = Checks.model_validate((reply or {}) | {"explanation": ""})
    except Exception:
        return None, timing
    return c, timing | {"engine": "mlx"}


def ask(
    listing: dict[str, Any],
    photos: list[Path],
    model: str = MODEL,
    with_hints: bool = True,
    read: list[Found] | None = None,
    engine: Literal["ollama", "mlx"] = "ollama",
) -> dict[str, Any]:
    """A call to the local model; verdict added in code. `read`: avowed defects already picked out (`avowed`), otherwise
    picked out here. `engine`: Ollama (output constrained to the Checks schema) or MLX (`ask_mlx`)."""
    ocr, crop = pictures.labels(photos) if with_hints or engine == "mlx" else ("", None)
    tips = hints(listing, ocr) if with_hints else []
    c = None
    if engine == "mlx":
        c, timing = ask_mlx(listing, tips, photos, crop)
    if c is None:
        payload = {
            "model": model,
            "stream": False,
            "format": Checks.model_json_schema(),
            "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": MAX_OUTPUT},
            "messages": [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": prompt(listing, tips),
                    "images": [pictures.encode(p) for p in photos[:N_PHOTOS]],
                },
            ],
        }
        r = httpx.post(OLLAMA, json=payload, timeout=TIMEOUT_S)
        r.raise_for_status()
        out = r.json()
        c = Checks.model_validate_json(out["message"]["content"])
        # Where the time goes: reading the prompt (text + images) versus writing the answer.
        timing = {
            "prompt_tokens": out.get("prompt_eval_count"),
            "prompt_s": round(out.get("prompt_eval_duration", 0) / 1e9, 1),
            "output_tokens": out.get("eval_count"),
            "output_s": round(out.get("eval_duration", 0) / 1e9, 1),
            "load_s": round(out.get("load_duration", 0) / 1e9, 1),
            "engine": "ollama",
        }
    c.defects = merge(c.defects, avowed(listing, model) if read is None else read)
    if timing["engine"] == "mlx":
        c.explanation = summary(c)
    imitation = imitates(listing["title"], listing.get("brand"))
    mismatch = other_brand(c.brand_seen, listing.get("brand"))
    same = same_brand(c.brand_seen, listing.get("brand"))
    # Whether a brand was read: without one, a "deal" verdict is much less reliable;
    # the verdict stays, the sheet flags it so that it is checked first.
    return c.model_dump() | {
        "imitation": imitation,
        "brand_mismatch": mismatch,
        "brand_read": read_brand(c.brand_seen),
        "verdict": decide(c, imitation, mismatch, same),
        "hints": tips,
        "timing": timing,
    }
