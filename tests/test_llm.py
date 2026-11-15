from PIL import Image

from flair.agent import decide as decide_rules
from flair.agent import llm, pictures
from flair.agent.checks import Checks, Found

CHECKS = Checks(
    brand_seen="",
    jacket_with_sleeves=True,
    off_brand=True,
    womens=False,
    defects=[],
    reworked=False,
    condition_matches=True,
    explanation="« Style Barbour » : pas la marque.",
)


def test_text_reading_keeps_quoted_avowals_the_inspection_missed(monkeypatch):
    listing = {"title": "Giacca Barbour", "description": "Ottime condizioni. Da far ricerare. Zip rotta."}
    reply = {
        "defects": [
            {"kind": "needs_rewax", "where": "", "source": "photo", "evidence": "da far ricerare"},
            {"kind": "hole", "where": "manica", "source": "texte", "evidence": "un buco sulla manica"},
            {"kind": "broken_zip", "where": "", "source": "texte", "evidence": "Zip rotta."},
        ]
    }

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            import json

            return {"message": {"content": json.dumps(reply)}}

    sent = []
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: sent.append(k["json"]) or Response())
    read = llm.avowed(listing)
    assert sent[0]["options"]["num_predict"] == llm.MAX_OUTPUT  # no endless answer
    assert sent[0]["options"]["num_ctx"] == llm.NUM_CTX  # same window as the inspection: Ollama's cache holds
    assert [(d.kind.value, d.source) for d in read] == [
        ("needs_rewax", "texte"),
        ("broken_zip", "texte"),
    ]  # invented quote: discarded
    seen = [Found(kind="broken_zip", where="", source="texte", evidence="zip rotta")]
    assert [d.kind.value for d in decide_rules.merge(seen, read)] == [
        "broken_zip",
        "needs_rewax",
    ]  # not the same one twice


def test_avowed_defects_read_beforehand_are_not_asked_again(monkeypatch, tmp_path):
    import json

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": json.dumps(CHECKS.model_dump(mode="json"))}}

    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: Response())
    monkeypatch.setattr(llm, "avowed", lambda *a, **k: (_ for _ in ()).throw(AssertionError("appel texte refait")))
    monkeypatch.setattr(pictures, "labels", lambda photos: ("", None))
    read = [Found(kind="hole", where="manche", source="texte", evidence="trou")]
    v = llm.ask({"title": "Barbour Bedale", "brand": "Barbour", "price": 40.0}, [], read=read)
    assert [d["kind"] for d in v["defects"]] == ["hole"]


def test_mlx_reply_is_read_and_explained_in_code(monkeypatch, tmp_path):
    import json

    photo = tmp_path / "0.jpg"
    Image.new("RGB", (800, 600), "navy").save(photo)
    reply = {
        "brand_seen": "Pull & Bear",
        "jacket_with_sleeves": True,
        "off_brand": False,
        "womens": False,
        "defects": [{"kind": "hole", "where": "manche", "source": "photo", "evidence": "trou"}],
        "reworked": False,
        "condition_matches": False,
    }
    seen = []

    class Inspector:
        def __init__(self, system, schema=None):
            assert schema is not None and "explanation" not in schema["properties"]  # answer guided by the schema
            assert (
                '"off_brand"' in system and "explanation" not in system.split("schéma")[-1]
            )  # definitions without explanation

        def __call__(self, user, images):
            seen.append([im.size for im in images])
            return "```json\n" + json.dumps(reply) + "\n```", {
                "prompt_tokens": 500,
                "output_tokens": 60,
                "seconds": 7.0,
            }

    monkeypatch.setattr(llm, "_inspectors", {})
    monkeypatch.setattr("flair.agent.mlx_vision.Inspector", Inspector)
    monkeypatch.setattr(pictures, "labels", lambda photos: ("", Image.new("RGB", (1000, 500))))
    v = llm.ask({"title": "Barbour Bedale", "brand": "Barbour", "price": 40.0}, [photo], read=[], engine="mlx")
    assert seen == [[(336, 252), (448, 224)]]  # reduced cover, then the cropped label
    assert v["brand_mismatch"] and v["verdict"] == "a_ecarter" and v["timing"]["engine"] == "mlx"
    assert v["explanation"] == "Marque lue : Pull & Bear. Défauts : trou (manche), « trou »."


def test_unreadable_mlx_reply_falls_back_to_ollama(monkeypatch):
    import json

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": json.dumps(CHECKS.model_dump(mode="json"))}}

    monkeypatch.setattr(llm, "ask_json", lambda system, user, images=None, schema=None: (None, {}))
    monkeypatch.setattr(pictures, "labels", lambda photos: ("", None))
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: Response())
    v = llm.ask({"title": "Barbour Bedale", "brand": "Barbour", "price": 40.0}, [], read=[], engine="mlx")
    assert v["timing"]["engine"] == "ollama" and v["verdict"] == "a_ecarter"


def test_avowed_defects_on_mlx_fall_back_to_ollama_when_unreadable(monkeypatch):
    import json

    listing = {"title": "Giacca Barbour", "description": "Ottime condizioni. Zip rotta."}
    zip_ = {"kind": "broken_zip", "where": "", "source": "texte", "evidence": "Zip rotta."}
    monkeypatch.setattr(llm, "ask_json", lambda system, user, images=None, schema=None: ({"defects": [zip_]}, {}))
    assert [d.kind.value for d in llm.avowed(listing, engine="mlx")] == ["broken_zip"]

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": json.dumps({"defects": []})}}

    monkeypatch.setattr(llm, "ask_json", lambda system, user, images=None, schema=None: (None, {}))
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: Response())
    assert llm.avowed(listing, engine="mlx") == []
