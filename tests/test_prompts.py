import base64
import io

from PIL import Image

from flair.agent import pictures, prompts
from flair.agent.pictures import encode
from flair.agent.prompts import prompt
from flair.schema import DEFECT_RULE


def test_system_prompt_carries_the_shared_defect_rule():
    assert DEFECT_RULE in prompts.SYSTEM


def test_prompt_gives_price_context_only_when_known():
    base = {
        "title": "Veste style Barbour",
        "brand": "Barbour",
        "condition": "Très bon état",
        "size": "M",
        "price": 20.0,
        "description": "x" * 5000,
    }
    text = prompt(
        base
        | {
            "p50": 110.0,
            "low": 60.0,
            "neighbours": [{"price": 95.0, "title": "Barbour Bedale", "condition": "Bon état"}, {"price": 120.0}],
        }
    )
    assert "110 €" in text and "- Barbour Bedale (Bon état) : 95 €" in text and "- ? (?) : 120 €" in text
    assert len(text) < 1800  # truncated description
    assert "habituel" not in prompt(base)


def test_hints_quote_the_admitted_defect_and_the_label_text():
    tips = prompts.hints(
        {"title": "Veste", "description": "Très bon état, juste le petit bout du zip à changer."},
        "J. BARBOUR & SONS MADE IN ENGLAND",
    )
    assert tips[0].startswith("défauts avoués dans le texte : fermeture cassée") and "zip a changer" in tips[0]
    assert "MADE IN ENGLAND" in tips[1]
    assert prompts.hints({"title": "Veste", "description": "aucune tache ni trou"}, "") == []
    assert "Indices automatiques" in prompt({"title": "t", "price": 20.0}, tips)
    assert "Indices" not in prompt({"title": "t", "price": 20.0})


def test_mlx_inspection_prompt_leaves_prices_to_the_price_model():
    listing = {
        "title": "Barbour Bedale",
        "brand": "Barbour",
        "price": 40.0,
        "p50": 120.0,
        "low": 80.0,
        "neighbours": [{"title": "Bedale", "condition": "Bon état", "price": 110.0}],
    }
    full, light = prompt(listing), prompt(listing, prices=False)
    assert "Prix" in full and "proches" in full
    assert "Prix" not in light and "proches" not in light and "Barbour Bedale" in light


def test_photos_are_shrunk_to_jpeg(tmp_path):
    Image.new("RGB", (1200, 1600), "red").save(tmp_path / "p.png")
    with Image.open(io.BytesIO(base64.b64decode(encode(tmp_path / "p.png")))) as im:
        assert im.format == "JPEG" and max(im.size) == pictures.IMAGE_SIDE
