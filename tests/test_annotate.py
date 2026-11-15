import json

from fastapi.testclient import TestClient

from flair.app.annotate import create_app

ITEMS = [
    {
        "listing_id": 1,
        "niche": "barbour",
        "brand": "Barbour",
        "title": "Barbour Bedale",
        "description": "",
        "price_cents": 9900,
        "url": "u1",
        "photos": ["1/00.avif"],
        "attributes": {"material": "Coton"},
    },
    {
        "listing_id": 2,
        "niche": "premium_eu",
        "brand": "Sandro",
        "title": "Sandro veste",
        "description": "",
        "price_cents": 5000,
        "url": "u2",
        "photos": [],
        "attributes": {},
    },
]


def client(tmp_path, out=None):
    sample = tmp_path / "s.jsonl"
    sample.write_text("".join(json.dumps(i) + "\n" for i in ITEMS))
    (tmp_path / "img").mkdir(exist_ok=True)
    out = out or tmp_path / "a.jsonl"
    return TestClient(create_app(sample, out, tmp_path / "img")), out


def test_items_are_blind_and_offer_brand_models(tmp_path):
    c, _ = client(tmp_path)
    items = c.get("/api/items").json()
    assert "bedale" in items[0]["models"] and items[1]["models"] == []
    assert items[0]["annotation"] is None  # no pre-filling


def test_save_validates_and_persists_in_sample_order(tmp_path):
    c, out = client(tmp_path)
    bad = c.post("/api/annotations/1", json={"attributes": {"pit_to_pit_cm": 20}})
    assert bad.status_code == 422 and "pit_to_pit_cm" in bad.json()["detail"][0]
    assert (
        c.post("/api/annotations/2", json={"attributes": {"garment_type": "jacket"}, "seconds": 30}).status_code == 200
    )
    assert c.post("/api/annotations/1", json={"attributes": {"model_line": "bedale", "defects": []}}).status_code == 200
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["listing_id"] for r in recs] == [1, 2]
    assert recs[0]["attributes"]["defects"] == [] and recs[1]["seconds"] == 30


def test_resume_from_existing_file(tmp_path):
    c, out = client(tmp_path)
    c.post("/api/annotations/1", json={"attributes": {"hooded": True}})
    c2, _ = client(tmp_path, out)
    assert c2.get("/api/items").json()[0]["annotation"]["attributes"]["hooded"] is True


def test_unknown_listing(tmp_path):
    c, _ = client(tmp_path)
    assert c.post("/api/annotations/99", json={"attributes": {}}).status_code == 404


def test_external_edit_is_not_overwritten(tmp_path):
    c, out = client(tmp_path)
    c.post("/api/annotations/1", json={"attributes": {"lining": "pile"}})
    rec = json.loads(out.read_text())
    rec["attributes"]["lining"] = "quilted"  # correction made on the side, server still running
    out.write_text(json.dumps(rec) + "\n")
    c.post("/api/annotations/2", json={"attributes": {"hooded": False}})
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert recs[0]["attributes"]["lining"] == "quilted" and recs[1]["attributes"]["hooded"] is False
