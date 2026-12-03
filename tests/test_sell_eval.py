from datetime import datetime
from pathlib import Path

from flair.evaluation.sell_eval import sample
from flair.features.table import SPLIT
from flair.ingest import store


def collector(tmp_path, ids_and_days):
    conn = store.connect(tmp_path / "v.sqlite")
    start = datetime.fromisoformat(SPLIT[1]).timestamp()
    for lid, day in ids_and_days:
        conn.execute(
            "INSERT INTO listings (source, id, niche, title, brand, size, condition, currency, url, is_pro, "
            "first_seen_at, first_seen_promoted, fresh, last_seen_at) VALUES ('vinted', ?, 'carhartt', 't', "
            "'Carhartt', 'M', 'Très bon état', 'EUR', 'u', 0, ?, 0, 1, 0)",
            (lid, start + day * 86400),
        )
        for pos in range(2 if lid != 3 else 1):  # listing 3 has a single photo
            conn.execute("INSERT INTO item_photos VALUES ('vinted', ?, ?, 'u', ?, 1, NULL)", (lid, pos, f"{lid}/{pos}"))
    conn.commit()
    return conn


def test_until_keeps_the_draw_when_the_database_grows(tmp_path):
    conn = collector(tmp_path, [(1, 1), (2, 2), (3, 2), (4, 3), (5, 4)])
    until = datetime.fromtimestamp(datetime.fromisoformat(SPLIT[1]).timestamp() + 3.5 * 86400).isoformat()
    first = [r["id"] for r in sample(conn, Path("img"), 10, 1, until)]
    assert sorted(first) == [1, 2, 4]  # before the cut-off, with two photos
    for lid in range(6, 30):  # the database grows after the cut-off
        conn.execute(
            "INSERT INTO listings (source, id, niche, title, brand, size, condition, currency, url, is_pro, "
            "first_seen_at, first_seen_promoted, fresh, last_seen_at) SELECT source, ?, niche, title, brand, size, "
            "condition, currency, url, is_pro, first_seen_at + 10 * 86400, 0, 1, 0 FROM listings WHERE id = 5",
            (lid,),
        )
        conn.executemany("INSERT INTO item_photos VALUES ('vinted', ?, ?, 'u', 'p', 1, NULL)", [(lid, 0), (lid, 1)])
    assert [r["id"] for r in sample(conn, Path("img"), 10, 1, until)] == first
    assert len(sample(conn, Path("img"), 10, 1)) == 10  # without a cut-off, the new listings enter the draw
