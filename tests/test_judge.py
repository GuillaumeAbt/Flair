from fastapi.testclient import TestClient

from flair.app.judge import create_app, judged, pool
from flair.evaluation.find_eval import score
from test_search import collector

REQUESTS = [{"id": 1, "type": "precise", "text": "Barbour en M"}, {"id": 2, "type": "style", "text": "veste cirée"}]
FILTERS = [
    {"id": 1, "results": [{"listing_id": 1}, {"listing_id": 2}], "seconds": 0.2},
    {"id": 2, "results": [], "seconds": 0.2},
]
AGENT = [
    {"id": 1, "results": [{"listing_id": 2}, {"listing_id": 3}], "seconds": 60.0},
    {"id": 2, "results": [{"listing_id": 4}], "seconds": 90.0},
]


def test_pool_merges_systems_without_revealing_them():
    pooled = dict((r["id"], lids) for r, lids in pool(REQUESTS, [FILTERS, AGENT]))
    assert sorted(pooled[1]) == [1, 2, 3] and pooled[2] == [4]  # a listing found twice is judged once
    again = dict((r["id"], lids) for r, lids in pool(REQUESTS, [AGENT, FILTERS]))
    assert again == pooled  # the order does not depend on which system came first


def test_verdicts_are_saved_and_resumed(tmp_path):
    collector(tmp_path, [(i, f"Veste {i}", "Barbour", "M", 1, 50, "") for i in (1, 2, 3, 4)])
    (tmp_path / "img").mkdir()
    out = tmp_path / "judged.jsonl"
    client = TestClient(create_app(tmp_path / "v.sqlite", tmp_path / "img", REQUESTS, [FILTERS, AGENT], out))
    items = client.get("/api/items").json()
    assert len(items) == 4 and all(i["relevant"] is None for i in items) and items[0]["price"] == 50
    assert client.post("/api/verdicts", json={"request": 1, "listing": 2, "relevant": True}).status_code == 200
    assert client.post("/api/verdicts", json={"request": 1, "listing": 2, "relevant": False}).status_code == 200
    assert client.post("/api/verdicts", json={"request": 2, "listing": 1, "relevant": True}).status_code == 404
    assert judged(out) == {(1, 2): False}


def test_precision_counts_missing_answers_as_misses():
    verdicts = {(1, 1): True, (1, 2): True, (1, 3): False, (2, 4): True}
    text = score(REQUESTS, {"filters": FILTERS, "agent": AGENT}, verdicts, k=2)
    rows = {(line.split()[0], line.split()[1]): line.split() for line in text.splitlines()[1:]}
    assert rows[("filters", "all")][2] == "50%"  # 2 right answers out of 2 requests × 2
    assert rows[("agent", "all")][2] == "50%" and rows[("agent", "all")][3] == "67%"
    assert rows[("agent", "style")][2] == "50%"
