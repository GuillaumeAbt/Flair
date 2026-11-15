from fastapi.testclient import TestClient

from flair import decisions
from flair.app.review import create_app
from flair.ingest import store


def setup(tmp_path):
    conn = store.connect(tmp_path / "v.sqlite")
    for lid, title in ((1, "Barbour Bedale"), (2, "Barbour Beaufort")):
        conn.execute(
            "INSERT INTO listings (source, id, niche, title, brand, size, condition, currency, url, is_pro, "
            "first_seen_at, first_seen_promoted, fresh, last_seen_at) VALUES ('vinted', ?, 'barbour', ?, "
            "'Barbour', 'M', 'Très bon état', 'EUR', ?, 0, 0, 0, 1, 0)",
            (lid, title, f"https://www.vinted.fr/items/{lid}"),
        )
        conn.execute(
            "INSERT INTO item_details VALUES ('vinted', ?, 0, 'active', 'cirée cette année', '{}', 0, 1)", (lid,)
        )
        conn.execute(
            "INSERT INTO item_photos VALUES ('vinted', ?, 0, 'u', ?, 10, NULL)", (lid, f"vinted/{lid}/00.avif")
        )
    conn.commit()
    agent = decisions.connect(tmp_path / "a.sqlite")
    decisions.save_candidates(
        agent,
        [
            {
                "listing_id": 1,
                "scored_at": 0,
                "first_seen_at": 0,
                "brand": "barbour",
                "title": "barbour Barbour Bedale",
                "price": 40.0,
                "p50": 120.0,
                "low": 70.0,
                "deal_score": 2.0,
                "sale_rank": 0.9,
                "priority": 1.8,
                "state": "active",
                "shortlisted": 1,
                "neighbours": [{"listing_id": 2, "price": 110.0, "sim": 0.93}],
            }
        ],
    )
    (tmp_path / "img").mkdir()
    return TestClient(create_app(tmp_path / "v.sqlite", tmp_path / "a.sqlite", tmp_path / "img"))


def test_candidates_carry_listing_and_neighbour_details(tmp_path):
    items = setup(tmp_path).get("/api/candidates").json()["items"]
    assert len(items) == 1
    it = items[0]
    assert it["title"] == "Barbour Bedale" and it["photos"] == ["vinted/1/00.avif"]  # raw Vinted title
    assert it["neighbours"][0]["photo"] == "vinted/2/00.avif" and it["neighbours"][0]["price"] == 110.0
    assert it["agent"] is None and it["market"] is None


def test_candidate_seen_sold_is_validated_by_the_market(tmp_path):
    c = setup(tmp_path)
    conn = store.connect(tmp_path / "v.sqlite")
    conn.execute("INSERT INTO watch_checks VALUES ('vinted', 1, 6, 21600, 21700, 'sold', '{}')")
    conn.commit()
    it = c.get("/api/candidates").json()["items"][0]
    assert it["state"] == "sold" and it["market"]["sold_within_h"] < 6.1


def test_review_validates_input_and_empties_the_queue(tmp_path):
    c = setup(tmp_path)
    assert c.post("/api/reviews/1", json={"decision": "maybe"}).status_code == 422
    assert c.post("/api/reviews/1", json={"decision": "reject", "reason": "nope"}).status_code == 422
    assert c.post("/api/reviews/99", json={"decision": "valid"}).status_code == 404
    assert c.post("/api/reviews/1", json={"decision": "reject", "reason": "defect", "note": "zip"}).status_code == 200
    assert c.get("/api/candidates").json()["items"] == []


def test_a_review_can_be_undone(tmp_path):
    c = setup(tmp_path)
    assert c.delete("/api/reviews/1").status_code == 404  # nothing to cancel
    c.post("/api/reviews/1", json={"decision": "valid"})
    assert c.delete("/api/reviews/1").status_code == 200
    assert [it["listing_id"] for it in c.get("/api/candidates").json()["items"]] == [1]


def test_tracking_lists_deals_with_review_and_market(tmp_path):
    c = setup(tmp_path)
    c.post("/api/reviews/1", json={"decision": "valid"})
    d = c.get("/api/suivi").json()
    assert len(d["collector"]["per_hour"]) == 48 and d["passes"][0]["deals"] == 1
    (r,) = d["rows"]
    assert r["decision"] == "valid" and r["url"].endswith("/items/1") and not r["checked"] and r["verdict"] is None
    assert c.get("/suivi").status_code == 200
