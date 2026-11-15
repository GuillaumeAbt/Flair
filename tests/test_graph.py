from flair import decisions
from flair.agent import llm, shortlist
from flair.agent.checks import Checks
from flair.agent.decide import decide
from flair.agent.graph import build, resume_with_review, thread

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
VERDICT = CHECKS.model_dump() | {"verdict": decide(CHECKS)}


def test_graph_waits_for_human_review_then_records_it(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda listing, photos, model, **kw: VERDICT)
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

    monkeypatch.setattr(llm, "ask", broken)
    db = tmp_path / "agent.sqlite"
    state = build(db).invoke({"listing_id": 8, "listing": {"title": "t", "price": 20.0}, "photos": []}, thread(8))
    assert state["verdict"] is None
    resume_with_review(db, 8, "valid")
    assert decisions.connect(db).execute("SELECT decision FROM reviews WHERE listing_id = 8").fetchone()[0] == "valid"


def test_review_without_agent_pass_is_saved_directly(tmp_path):
    db = tmp_path / "agent.sqlite"
    resume_with_review(db, 9, "valid")
    assert decisions.connect(db).execute("SELECT agent FROM reviews WHERE listing_id = 9").fetchone()[0] is None


def test_shortlist_loads_the_price_model_before_the_graph(tmp_path, monkeypatch):
    # LightGBM (the price model) must be loaded before MLX, which only the graph's nodes load: the other order crashes.
    order = []

    class Graph:
        def get_state(self, config):
            return type("S", (), {"values": {}})()

    monkeypatch.setattr(shortlist, "load_pricer", lambda agent_db: order.append("pricer"))
    monkeypatch.setattr(shortlist, "build", lambda *a, **k: order.append("graph") or Graph())
    db = tmp_path / "vinted.sqlite"
    db.touch()
    shortlist.inspect_shortlist(db, tmp_path / "agent.sqlite", tmp_path / "images")
    assert order == ["pricer", "graph"]
