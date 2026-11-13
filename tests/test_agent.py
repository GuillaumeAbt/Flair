import base64
import io

from PIL import Image

from flair import decisions
from flair.agent import agent
from flair.agent.agent import Checks, Found, build, decide, encode, other_brand, prompt, resume_with_review, thread
from flair.schema import DEFECT_RULE

CHECKS = Checks(brand_seen="", jacket_with_sleeves=True, off_brand=True, womens=False, defects=[], reworked=False,
                condition_matches=True, explanation="« Style Barbour » : pas la marque.")
VERDICT = CHECKS.model_dump() | {"verdict": decide(CHECKS)}


def test_verdict_is_decided_in_code_from_the_checks():
    clean = CHECKS.model_copy(update={"off_brand": False})
    assert decide(CHECKS) == "a_ecarter"
    assert decide(clean.model_copy(update={"jacket_with_sleeves": False})) == "a_ecarter"
    def found(kind: str, where: str = "") -> list[Found]:
        return [Found(kind=kind, where=where, source="texte", evidence="…")]
    assert decide(clean.model_copy(update={"defects": found("hole")})) == "douteuse"  # precise damage, no location
    assert decide(clean.model_copy(update={"defects": found("wear")})) == "affaire"  # wear without location: does not count
    assert decide(clean.model_copy(update={"defects": found("wear", "poignets")})) == "douteuse"
    assert decide(clean.model_copy(update={"reworked": True})) == "douteuse"
    assert decide(clean.model_copy(update={"condition_matches": False})) == "douteuse"
    assert decide(clean.model_copy(update={"womens": True})) == "affaire"  # the cut does not reject
    assert decide(clean, imitation=True) == "a_ecarter"  # "style Barbour" in the title, even if the model misses it


def test_system_prompt_carries_the_shared_defect_rule():
    assert DEFECT_RULE in agent.SYSTEM


def test_prompt_gives_price_context_only_when_known():
    base = {"title": "Veste style Barbour", "brand": "Barbour", "condition": "Très bon état", "size": "M",
            "price": 20.0, "description": "x" * 5000}
    text = prompt(base | {"p50": 110.0, "low": 60.0, "neighbours": [
        {"price": 95.0, "title": "Barbour Bedale", "condition": "Bon état"}, {"price": 120.0}]})
    assert "110 €" in text and "- Barbour Bedale (Bon état) : 95 €" in text and "- ? (?) : 120 €" in text
    assert len(text) < 1800  # truncated description
    assert "habituel" not in prompt(base)


def test_photos_are_shrunk_to_jpeg(tmp_path):
    Image.new("RGB", (1200, 1600), "red").save(tmp_path / "p.png")
    with Image.open(io.BytesIO(base64.b64decode(encode(tmp_path / "p.png")))) as im:
        assert im.format == "JPEG" and max(im.size) == agent.IMAGE_SIDE


def test_graph_waits_for_human_review_then_records_it(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "ask", lambda listing, photos, model, **kw: VERDICT)
    db = tmp_path / "agent.sqlite"
    graph = build(db)
    state = graph.invoke({"listing_id": 7, "listing": {"title": "t", "price": 20.0}, "photos": []}, thread(7))
    assert state["verdict"]["off_brand"] and graph.get_state(thread(7)).next == ("review",)  # waiting
    assert decisions.verdict(decisions.connect(db), 7)["verdict"] == "a_ecarter"
    resume_with_review(db, 7, "reject", "off_brand")
    rev = decisions.connect(db).execute("SELECT decision, reason, agent FROM reviews WHERE listing_id = 7").fetchone()
    assert rev["decision"] == "reject" and rev["reason"] == "off_brand" and "a_ecarter" in rev["agent"]
    assert graph.get_state(thread(7)).next == ()  # thread finished


def test_model_failure_keeps_the_thread_reviewable(tmp_path, monkeypatch):
    def broken(*_, **__):
        raise TimeoutError("ollama")
    monkeypatch.setattr(agent, "ask", broken)
    db = tmp_path / "agent.sqlite"
    state = build(db).invoke({"listing_id": 8, "listing": {"title": "t", "price": 20.0}, "photos": []}, thread(8))
    assert state["verdict"] is None
    resume_with_review(db, 8, "valid")
    assert decisions.connect(db).execute("SELECT decision FROM reviews WHERE listing_id = 8").fetchone()[0] == "valid"


def test_review_without_agent_pass_is_saved_directly(tmp_path):
    db = tmp_path / "agent.sqlite"
    resume_with_review(db, 9, "valid")
    assert decisions.connect(db).execute("SELECT agent FROM reviews WHERE listing_id = 9").fetchone()[0] is None


def test_hints_quote_the_admitted_defect_and_the_label_text():
    tips = agent.hints({"title": "Veste", "description": "Très bon état, juste le petit bout du zip à changer."},
                       "J. BARBOUR & SONS MADE IN ENGLAND")
    assert tips[0].startswith("défauts avoués dans le texte : fermeture cassée") and "zip a changer" in tips[0]
    assert "MADE IN ENGLAND" in tips[1]
    assert agent.hints({"title": "Veste", "description": "aucune tache ni trou"}, "") == []
    assert "Indices automatiques" in prompt({"title": "t", "price": 20.0}, tips)
    assert "Indices" not in prompt({"title": "t", "price": 20.0})


def test_text_reading_keeps_quoted_avowals_the_inspection_missed(monkeypatch):
    listing = {"title": "Giacca Barbour", "description": "Ottime condizioni. Da far ricerare. Zip rotta."}
    reply = {"defects": [{"kind": "needs_rewax", "where": "", "source": "photo", "evidence": "da far ricerare"},
                         {"kind": "hole", "where": "manica", "source": "texte", "evidence": "un buco sulla manica"},
                         {"kind": "broken_zip", "where": "", "source": "texte", "evidence": "Zip rotta."}]}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            import json
            return {"message": {"content": json.dumps(reply)}}
    sent = []
    monkeypatch.setattr(agent.httpx, "post", lambda *a, **k: sent.append(k["json"]) or Response())
    read = agent.avowed(listing)
    assert sent[0]["options"]["num_predict"] == agent.MAX_OUTPUT  # no endless answer
    assert sent[0]["options"]["num_ctx"] == agent.NUM_CTX  # same window as the inspection: Ollama's cache holds
    assert [(d.kind.value, d.source) for d in read] == [("needs_rewax", "texte"), ("broken_zip", "texte")]  # invented quote: discarded
    seen = [Found(kind="broken_zip", where="", source="texte", evidence="zip rotta")]
    assert [d.kind.value for d in agent.merge(seen, read)] == ["broken_zip", "needs_rewax"]  # not the same one twice


def test_brand_read_on_the_label_is_compared_in_code():
    assert other_brand("Pull & Bear", "barbour") and other_brand("Benchmark", "alpha industries")
    assert not other_brand("ARC TERYK", "arc'teryx") and not other_brand("sandio PARIS", "sandro")  # labels misread
    assert not other_brand("Carhartt", "Carhartt WIP") and not other_brand("Barbour International", "barbour")
    assert not other_brand("", "barbour") and not other_brand("vide", "arc'teryx") and not other_brand("Alpha Industries", None)
    assert not other_brand("D1802 CORDUROY LIDDESDALE", "barbour")  # a Barbour model on the label
    assert not other_brand("MA | R. ESTAN", "alpha industries")  # copied OCR fragments, not another brand
    clean = CHECKS.model_copy(update={"off_brand": False})
    assert decide(clean, mismatch=True) == "a_ecarter"


def test_avowed_defects_read_beforehand_are_not_asked_again(monkeypatch, tmp_path):
    import json

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": json.dumps(CHECKS.model_dump(mode="json"))}}
    monkeypatch.setattr(agent.httpx, "post", lambda *a, **k: Response())
    monkeypatch.setattr(agent, "avowed", lambda *a, **k: (_ for _ in ()).throw(AssertionError("appel texte refait")))
    monkeypatch.setattr(agent, "ocr_text", lambda photos: "")
    read = [Found(kind="hole", where="manche", source="texte", evidence="trou")]
    v = agent.ask({"title": "Barbour Bedale", "brand": "Barbour", "price": 40.0}, [], read=read)
    assert [d["kind"] for d in v["defects"]] == ["hole"]


def test_avowed_defect_or_imitation_skip_the_photos():
    from flair.agent.agent import without_photos
    hole = [Found(kind="hole", where="manche", source="texte", evidence="trou")]
    v = without_photos({"title": "Barbour Bedale", "brand": "Barbour"}, hole)
    assert v["verdict"] == "douteuse" and not v["photos_seen"]
    assert without_photos({"title": "Giacca stile Barbour", "brand": "Barbour"}, [])["verdict"] == "a_ecarter"
    assert without_photos({"title": "Barbour Bedale", "brand": "Barbour"}, []) is None  # nothing to say: the photos decide
    worn = [Found(kind="wear", where="", source="texte", evidence="usée")]  # wear without location: does not count
    assert without_photos({"title": "Barbour Bedale", "brand": "Barbour"}, worn) is None


def test_mlx_reply_is_read_and_explained_in_code(monkeypatch, tmp_path):
    import json

    photo = tmp_path / "0.jpg"
    Image.new("RGB", (800, 600), "navy").save(photo)
    reply = {"brand_seen": "Pull & Bear", "jacket_with_sleeves": True, "off_brand": False, "womens": False,
             "defects": [{"kind": "hole", "where": "manche", "source": "photo", "evidence": "trou"}],
             "reworked": False, "condition_matches": False}
    seen = []

    class Inspector:
        def __init__(self, system, schema=None):
            assert schema is not None and "explanation" not in schema["properties"]  # answer guided by the schema
            assert '"off_brand"' in system and "explanation" not in system.split("schéma")[-1]  # definitions without explanation

        def __call__(self, user, images):
            seen.append([im.size for im in images])
            return "```json\n" + json.dumps(reply) + "\n```", {"prompt_tokens": 500, "output_tokens": 60, "seconds": 7.0}
    monkeypatch.setattr(agent, "_inspectors", {})
    monkeypatch.setattr("flair.agent.mlx_vision.Inspector", Inspector)
    monkeypatch.setattr(agent, "labels", lambda photos: ("", Image.new("RGB", (1000, 500))))
    v = agent.ask({"title": "Barbour Bedale", "brand": "Barbour", "price": 40.0}, [photo], read=[], engine="mlx")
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
    monkeypatch.setattr(agent, "ask_json", lambda system, user, images=None, schema=None: (None, {}))
    monkeypatch.setattr(agent, "labels", lambda photos: ("", None))
    monkeypatch.setattr(agent.httpx, "post", lambda *a, **k: Response())
    v = agent.ask({"title": "Barbour Bedale", "brand": "Barbour", "price": 40.0}, [], read=[], engine="mlx")
    assert v["timing"]["engine"] == "ollama" and v["verdict"] == "a_ecarter"


def test_avowed_defects_on_mlx_fall_back_to_ollama_when_unreadable(monkeypatch):
    import json

    listing = {"title": "Giacca Barbour", "description": "Ottime condizioni. Zip rotta."}
    zip_ = {"kind": "broken_zip", "where": "", "source": "texte", "evidence": "Zip rotta."}
    monkeypatch.setattr(agent, "ask_json", lambda system, user, images=None, schema=None: ({"defects": [zip_]}, {}))
    assert [d.kind.value for d in agent.avowed(listing, engine="mlx")] == ["broken_zip"]

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": json.dumps({"defects": []})}}
    monkeypatch.setattr(agent, "ask_json", lambda system, user, images=None, schema=None: (None, {}))
    monkeypatch.setattr(agent.httpx, "post", lambda *a, **k: Response())
    assert agent.avowed(listing, engine="mlx") == []


def test_component_labels_and_self_contradiction_do_not_rule_out_the_brand():
    from flair.agent.agent import same_brand
    assert not other_brand("Luxury Fabric MOON Since 1897 ENGLAND", "barbour") and not other_brand("Thermore", "barracuta")
    assert same_brand("ARC TERYK", "arc'teryx") and same_brand("ARTAN Barbour", "barbour") and same_brand("Thermore", "barracuta")
    assert not same_brand("Pull & Bear", "barbour") and not same_brand("", "barbour")
    contradicted = CHECKS.model_copy(update={"off_brand": True})  # declared brand read, but "off brand" ticked
    assert decide(contradicted, same=True) == "affaire" and decide(contradicted) == "a_ecarter"


def test_mlx_inspection_prompt_leaves_prices_to_the_price_model():
    listing = {"title": "Barbour Bedale", "brand": "Barbour", "price": 40.0, "p50": 120.0, "low": 80.0,
               "neighbours": [{"title": "Bedale", "condition": "Bon état", "price": 110.0}]}
    full, light = prompt(listing), prompt(listing, prices=False)
    assert "Prix" in full and "proches" in full
    assert "Prix" not in light and "proches" not in light and "Barbour Bedale" in light
