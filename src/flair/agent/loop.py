"""Stage 4: the tool-using agent, which chooses what it looks at.

It starts from the listing text and a contact sheet (all photos as numbered thumbnails,
a single image). It then asks for what it wants to see up close: a whole photo or a
zoomed zone (Ollama scales every image down to ~1,050 tokens whatever its size: a quarter of a photo
costs as much as the whole photo, i.e. 4 times more detail). Label text arrives through
the hints (OCR of all photos, in code). It concludes when it knows enough, after at most `MAX_STEPS` tools, filling in
the same sheet as the single call (`Checks`); the verdict is still computed in code.

Why: the single call mostly misses defects visible only on a photo (details too small)
and labels beyond the 3rd photo; sending 8 photos by default finds nothing more and
makes the model invent defects. The tools are described without mentioning defects, so as not to push
the model to find some; a defect "seen" on a photo it did not open is discarded.

    uv run flair eval agent --set data/eval/agent_v1.jsonl --loop
"""

import base64
import io
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from pydantic import Field

from flair.agent import llm, pictures, prompts
from flair.agent.checks import Checks, Found
from flair.agent.decide import decide
from flair.extract.rules import imitates

MAX_STEPS = 6
NUM_CTX = 16384  # contact sheet + 6 images at ~1,050 tokens each, plus the text
SHEET_COLS, SHEET_CELL = 4, 260  # 12 photos max on the sheet: 1,040 × 780 px
# Fractions (left, top, right, bottom) of the photo; the quarters overlap so as not to cut a detail.
ZONES = {
    "entière": (0, 0, 1, 1),
    "haut gauche": (0, 0, 0.6, 0.6),
    "haut droite": (0.4, 0, 1, 0.6),
    "bas gauche": (0, 0.4, 0.6, 1),
    "bas droite": (0.4, 0.4, 1, 1),
    "centre": (0.2, 0.2, 0.8, 0.8),
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "voir_photo",
            "description": "Montre une photo de l'annonce, entière ou une zone agrandie pour lire un détail.",
            "parameters": {
                "type": "object",
                "required": ["n"],
                "properties": {
                    "n": {"type": "integer", "description": "numéro de la photo, à partir de 1"},
                    "zone": {
                        "type": "string",
                        "enum": list(ZONES),
                        "description": "partie à agrandir ; « entière » par défaut",
                    },
                },
            },
        },
    },
]

SYSTEM = (
    prompts.SYSTEM
    + """

Tu vois d'abord une planche contact : toutes les photos en vignettes, numérotées. `voir_photo` en
montre une en grand, entière ou une zone agrandie. Regarde de près ce qui t'est utile pour répondre,
pas forcément tout ; quand tu en sais assez, réponds sans outil. Pour un défaut vu sur une photo,
donne le numéro de cette photo : les vignettes seules sont trop petites pour l'affirmer."""
)


class SeenFound(Found):
    photo: int | None = Field(default=None, description="numéro de la photo où tu le vois (source photo)")


class LoopChecks(Checks):
    defects: list[SeenFound]


def crop(path: Path, zone: str) -> str:
    """Photo zone → base64 JPEG, not reduced (stored photos ≤ 800 px)."""
    left, top, right, bottom = ZONES[zone]
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        im = im.crop((round(left * w), round(top * h), round(right * w), round(bottom * h)))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=90)
    return base64.b64encode(out.getvalue()).decode()


def contact_sheet(photos: list[Path], cols: int = SHEET_COLS, cell: int = SHEET_CELL) -> str:
    """All photos as numbered thumbnails on one image: the overview costs a single image."""
    from PIL import ImageDraw

    rows = -(-len(photos) // cols)
    sheet = Image.new("RGB", (cols * cell, rows * cell), "white")
    draw = ImageDraw.Draw(sheet)
    for k, p in enumerate(photos):
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((cell, cell))
            x, y = (k % cols) * cell, (k // cols) * cell
            sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        draw.rectangle((x, y, x + 34, y + 30), fill="yellow")
        draw.text((x + 8, y + 4), str(k + 1), fill="black", font_size=22)
    out = io.BytesIO()
    sheet.save(out, "JPEG", quality=85)
    return base64.b64encode(out.getvalue()).decode()


def chat(
    messages: list[dict[str, Any]], model: str, tools: list | None = None, fmt: dict | None = None
) -> dict[str, Any]:
    """An Ollama call; Ollama keeps the already-read start of the conversation in cache."""
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": messages,
        "options": {"temperature": 0, "num_ctx": NUM_CTX},
    }
    if tools:
        payload["tools"] = tools
    if fmt:
        payload["format"] = fmt
    r = httpx.post(llm.OLLAMA, json=payload, timeout=llm.TIMEOUT_S)
    r.raise_for_status()
    return r.json()


def run_tool(name: str, args: dict[str, Any], photos: list[Path], viewed: set[int]) -> dict[str, Any]:
    """Answers a `voir_photo` call with the photo asked for, cropped to its zone; a photo number out of range
    or an unknown tool comes back as an error the model can read."""
    n = int(args.get("n") or 0)
    if not 1 <= n <= len(photos):
        return {"role": "tool", "tool_name": name, "content": f"erreur : il n'y a que {len(photos)} photos"}
    if name == "voir_photo":
        zone = str(args.get("zone") or "entière")
        zone = zone if zone in ZONES else "entière"
        viewed.add(n)
        return {
            "role": "tool",
            "tool_name": name,
            "content": f"photo {n}, {zone}",
            "images": [crop(photos[n - 1], zone)],
        }
    return {"role": "tool", "tool_name": name, "content": f"erreur : outil inconnu {name}"}


def investigate(
    listing: dict[str, Any], photos: list[Path], model: str = llm.MODEL, with_hints: bool = True
) -> dict[str, Any]:
    """Tools loop → final sheet; same output as `llm.ask`, plus the tool trace."""
    tips = prompts.hints(listing, pictures.ocr_text(photos)) if with_hints else []
    photos = photos[: SHEET_COLS * 3]
    first: dict[str, Any] = {
        "role": "user",
        "content": prompts.prompt(listing, tips)
        + f"\nL'annonce a {len(photos)} photo(s)"
        + (" ; voici la planche contact." if photos else "."),
    }
    if photos:
        first["images"] = [contact_sheet(photos)]
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, first]
    viewed: set[int] = set()  # photos viewed large; the contact sheet does not count
    trace: list[dict[str, Any]] = []
    spent = {"prompt_s": 0.0, "output_s": 0.0}

    def call(**kw: Any) -> dict[str, Any]:
        out = chat(messages, model, **kw)
        spent["prompt_s"] += out.get("prompt_eval_duration", 0) / 1e9
        spent["output_s"] += out.get("eval_duration", 0) / 1e9
        return out

    while len(trace) < MAX_STEPS:
        msg = call(tools=TOOLS)["message"]
        messages.append(msg)
        calls = (msg.get("tool_calls") or [])[: MAX_STEPS - len(trace)]
        if not calls:
            break
        for c in calls:
            t0 = time.monotonic()
            name, args = c["function"]["name"], c["function"].get("arguments") or {}
            messages.append(run_tool(name, args, photos, viewed))
            trace.append({"tool": name, "args": args, "seconds": round(time.monotonic() - t0, 1)})

    messages.append({"role": "user", "content": "Conclus maintenant : remplis la fiche."})
    c = LoopChecks.model_validate_json(call(fmt=LoopChecks.model_json_schema())["message"]["content"])
    # Guard: a defect "seen" must come from a photo actually opened.
    kept = [d for d in c.defects if d.source != "photo" or d.photo in viewed]
    dropped = len(c.defects) - len(kept)
    c = c.model_copy(update={"defects": kept})
    imitation = imitates(listing["title"], listing.get("brand"))
    return c.model_dump() | {
        "imitation": imitation,
        "verdict": decide(c, imitation),
        "hints": tips,
        "trace": trace,
        "dropped": dropped,
        "viewed": sorted(viewed),
        "timing": {k: round(v, 1) for k, v in spent.items()} | {"steps": len(trace)},
    }
