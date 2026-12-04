from datetime import datetime

from flair.agent.search import Filters, search
from flair.ingest import store

DAY = 86400
START = datetime.fromisoformat("2026-11-26").timestamp()


def collector(tmp_path, rows):
    """rows: (id, title, brand, size, day in the window, price in €, description)."""
    conn = store.connect(tmp_path / "v.sqlite")
    conn.execute("INSERT INTO crawls (id, source, niche, started_at) VALUES (1, 'vinted', 'n', 0)")
    for lid, title, brand, size, day, price, desc in rows:
        seen = int(START + day * DAY)
        conn.execute(
            "INSERT INTO listings (source, id, niche, title, brand, size, condition, currency, url, is_pro, "
            "first_seen_at, first_seen_promoted, fresh, last_seen_at) VALUES ('vinted', ?, 'n', ?, ?, ?, 'Bon état', "
            "'EUR', 'u', 0, ?, 0, 1, ?)",
            (lid, title, brand, size, seen, seen),
        )
        conn.execute(
            "INSERT INTO sightings VALUES ('vinted', ?, 1, ?, 0, ?, NULL, 0, 0)", (lid, seen, price * 100 + 500)
        )
        conn.execute(
            "INSERT INTO sightings VALUES ('vinted', ?, 1, ?, 0, ?, NULL, 0, 0)", (lid, seen + 60, price * 100)
        )
        if desc:
            conn.execute(
                "INSERT INTO item_details VALUES ('vinted', ?, ?, 'active', ?, '{}', NULL, 2)", (lid, seen, desc)
            )
    conn.commit()
    return conn


WEEK = ["2026-11-26", "2026-12-03"]


def ids(hits):
    return [h.listing_id for h in hits]


def test_filters_match_brand_words_size_price_and_window(tmp_path):
    conn = collector(
        tmp_path,
        [
            (1, "Barbour Bedale verte", "Barbour", "M", 1, 90, ""),
            (2, "Veste cirée", "Barbour", "M", 2, 80, "modèle Bedale, très bon état"),  # word in the description
            (3, "Barbour Bedale", "Barbour", "L", 3, 90, ""),  # wrong size
            (4, "Barbour Bedale", "Barbour", "M", 4, 150, ""),  # too expensive (last price seen)
            (5, "Bedale style", "Zara", "M", 5, 30, ""),  # another brand
            (6, "Barbour Bedale", "Barbour", "M", 9, 50, ""),  # after the window
        ],
    )
    f = Filters(brand="barbour", text="bedale", sizes=("M",), max_price=120)
    assert ids(search(conn, f, WEEK)) == [2, 1]  # newest first
    assert ids(search(conn, Filters(brand="barbour", text="bedale", sort="price"), WEEK)) == [
        2,
        3,
        1,
        4,
    ]  # ties: newest first


def test_words_ignore_case_accents_and_hyphens(tmp_path):
    conn = collector(
        tmp_path,
        [(1, "Bomber MA1 kaki", "Alpha Industries", "S", 1, 40, ""), (2, "Veste CIRÉE", None, "M", 1, 40, "")],
    )
    assert ids(search(conn, Filters(text="ma-1"), WEEK)) == [1]
    assert ids(search(conn, Filters(text="veste cirée"), WEEK)) == [2]
    assert search(conn, Filters(text="ma-1 noir"), WEEK) == []  # every word must match


def test_limit_and_no_window(tmp_path):
    conn = collector(tmp_path, [(i, f"Carhartt Detroit {i}", "Carhartt", "L", i, 50, "") for i in range(1, 9)])
    assert len(search(conn, Filters(brand="carhartt"), WEEK, limit=3)) == 3
    assert len(search(conn, Filters(brand="carhartt"), None, limit=10)) == 8
