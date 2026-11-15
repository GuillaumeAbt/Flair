import numpy as np

from flair import decisions
from flair.pricing.score import nearest, pick_shortlist


def test_nearest_stays_within_brand_and_skips_same_photos(monkeypatch):
    monkeypatch.setattr("flair.pricing.model.MIN_KNN_BRAND", 2)
    Xr = np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0]])
    q = np.array([[1.0, 0.0]])
    out = nearest(q, ["barbour"], Xr, ["barbour", "barbour", "sandro", "barbour"], k=2)
    # Listing 0 shows the same photos (similarity 1); the Sandro is excluded despite its proximity.
    assert [j for j, _ in out[0]] == [1, 3]


def row(i, deal, priority, state="active"):
    return {"listing_id": i, "deal_score": deal, "priority": priority, "state": state}


def test_shortlist_keeps_buyable_unreviewed_deals_by_priority():
    rows = [row(1, 2.0, 0.9), row(2, 0.5, 0.99), row(3, 1.5, 0.8, "sold"), row(4, 1.2, 0.5), row(5, 3.0, 0.95)]
    pick_shortlist(rows, reviewed={5}, k=2)
    assert [r["listing_id"] for r in rows if r["shortlisted"]] == [1, 4]


def test_store_round_trip_and_review_snapshots_agent_verdict(tmp_path):
    conn = decisions.connect(tmp_path / "a.sqlite")
    base = {
        "scored_at": 0,
        "first_seen_at": 0,
        "brand": "barbour",
        "title": "t",
        "price": 50.0,
        "p50": 100.0,
        "low": 60.0,
        "deal_score": 1.2,
        "sale_rank": 0.8,
        "state": "active",
        "neighbours": [],
    }
    decisions.save_candidates(
        conn,
        [
            base | {"listing_id": 1, "priority": 0.9, "shortlisted": 1},
            base | {"listing_id": 2, "priority": 0.5, "shortlisted": 1},
        ],
    )
    decisions.save_verdict(conn, 1, "m", {"verdict": "affaire"}, 12.0)
    decisions.save_review(conn, 1, "valid", note="ok")
    assert [r["listing_id"] for r in decisions.shortlist(conn)] == [2]  # reviewed: leaves the queue
    rev = conn.execute("SELECT decision, agent FROM reviews WHERE listing_id = 1").fetchone()
    assert rev["decision"] == "valid" and "affaire" in rev["agent"]
    decisions.save_candidates(conn, [base | {"listing_id": 2, "priority": 0.5, "shortlisted": 0}])
    assert decisions.shortlist(conn) == []  # shortlist recomputed at each pass


def test_old_databases_gain_the_sale_probability_columns(tmp_path):
    import re
    import sqlite3

    path = tmp_path / "old.sqlite"
    old = re.sub(r"NOT NULL,( +-- JSON[^\n]*)\n +p_sold_7h[^\n]*\n +p_sold_1d[^\n]*", r"NOT NULL \1", decisions.SCHEMA)
    assert "p_sold_7h" not in old
    sqlite3.connect(path).executescript(old)
    cols = {r[1] for r in decisions.connect(path).execute("PRAGMA table_info(candidates)")}
    assert {"p_sold_7h", "p_sold_1d"} <= cols
