import base64
import io
import json

from PIL import Image

from flair.agent import loop
from flair.agent.loop import MAX_STEPS, contact_sheet, crop, investigate

LISTING = {
    "title": "Veste Barbour Bedale",
    "brand": "Barbour",
    "condition": "Très bon état",
    "price": 40.0,
    "description": "Très bon état.",
}


def fiche(**over):
    base = {
        "brand_seen": "",
        "jacket_with_sleeves": True,
        "off_brand": False,
        "womens": False,
        "defects": [],
        "reworked": False,
        "condition_matches": True,
        "explanation": "Vérifié.",
    }
    return {"message": {"role": "assistant", "content": json.dumps(base | over)}}


def tool_call(name, **args):
    return {
        "message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}
    }


def photos(tmp_path, n=4):
    paths = []
    for k in range(n):
        p = tmp_path / f"{k:02d}.png"
        Image.new("RGB", (600, 800), (40 * k, 80, 120)).save(p)
        paths.append(p)
    return paths


def scripted(monkeypatch, replies):
    seen = []

    def fake(messages, model, tools=None, fmt=None):
        seen.append({"messages": list(messages), "tools": tools, "fmt": fmt})
        return replies.pop(0)

    monkeypatch.setattr(loop, "chat", fake)
    return seen


def test_zone_is_a_crop_without_downscaling(tmp_path):
    p = photos(tmp_path, 1)[0]
    with Image.open(io.BytesIO(base64.b64decode(crop(p, "haut gauche")))) as im:
        assert im.size == (360, 480)  # 60% of 600 × 800


def test_contact_sheet_is_one_image_for_all_photos(tmp_path):
    with Image.open(io.BytesIO(base64.b64decode(contact_sheet(photos(tmp_path, 6))))) as im:
        assert im.size == (4 * 260, 2 * 260)


def test_agent_opens_a_zone_then_concludes(tmp_path, monkeypatch):
    seen = scripted(
        monkeypatch,
        [
            tool_call("voir_photo", n=3, zone="bas droite"),
            {"message": {"role": "assistant", "content": "J'ai assez vu."}},
            fiche(defects=[{"kind": "stain", "where": "poche", "source": "photo", "evidence": "tache", "photo": 3}]),
        ],
    )
    v = investigate(LISTING, photos(tmp_path), with_hints=False)
    assert v["verdict"] == "douteuse" and v["viewed"] == [3] and v["dropped"] == 0
    assert v["trace"] == [
        {"tool": "voir_photo", "args": {"n": 3, "zone": "bas droite"}, "seconds": v["trace"][0]["seconds"]}
    ]
    first = seen[0]["messages"][1]
    assert len(first["images"]) == 1 and "planche contact" in first["content"]  # a single image at the start
    assert seen[1]["messages"][-1]["role"] == "tool" and len(seen[1]["messages"][-1]["images"]) == 1
    assert seen[2]["fmt"] is not None and seen[2]["tools"] is None  # constrained final sheet, without tools


def test_defect_seen_on_an_unopened_photo_is_dropped(tmp_path, monkeypatch):
    scripted(
        monkeypatch,
        [
            {"message": {"role": "assistant", "content": "ok"}},
            fiche(
                defects=[
                    {"kind": "hole", "where": "dos", "source": "photo", "evidence": "trou", "photo": 4},
                    {"kind": "broken_zip", "where": "", "source": "texte", "evidence": "zip à changer"},
                ]
            ),
        ],
    )
    v = investigate(LISTING, photos(tmp_path), with_hints=False)
    assert v["dropped"] == 1 and [d["kind"] for d in v["defects"]] == ["broken_zip"]
    assert v["verdict"] == "douteuse"  # the avowed defect stays


def test_tool_budget_forces_the_conclusion(tmp_path, monkeypatch):
    scripted(monkeypatch, [tool_call("voir_photo", n=2)] * MAX_STEPS + [fiche()])
    v = investigate(LISTING, photos(tmp_path), with_hints=False)
    assert len(v["trace"]) == MAX_STEPS and v["verdict"] == "affaire"


def test_bad_photo_number_answers_an_error_not_a_crash(tmp_path, monkeypatch):
    seen = scripted(
        monkeypatch, [tool_call("voir_photo", n=9), {"message": {"role": "assistant", "content": "ok"}}, fiche()]
    )
    v = investigate(LISTING, photos(tmp_path), with_hints=False)
    assert "erreur" in seen[1]["messages"][-1]["content"] and v["viewed"] == []
