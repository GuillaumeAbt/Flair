from flair.ingest import store
from flair.ingest.population import load_population


def db(states: dict[int, str]):
    conn = store.connect(":memory:")
    conn.execute("INSERT INTO crawls (id, source, niche, started_at) VALUES (1, 'vinted', 'barbour:x', 0)")
    for lid, state in states.items():
        conn.execute(
            "INSERT INTO listings VALUES ('vinted', ?, 'barbour:x', 't', 'Barbour', 'M', 'Bon état', 'EUR', NULL, 'u',"
            " 0, 100, 0, 1, 100)",
            (lid,),
        )
        conn.execute("INSERT INTO sightings VALUES ('vinted', ?, 1, 100, 0, 5000, NULL, 0, 0)", (lid,))
        conn.execute("INSERT INTO item_details VALUES ('vinted', ?, 110, ?, 'd', '{}', NULL, 1)", (lid, state))
        conn.execute("INSERT INTO item_photos VALUES ('vinted', ?, 0, 'u', ?, 1, NULL)", (lid, f"vinted/{lid}/00.avif"))
    return conn


def test_sold_at_visit_is_opt_in():
    conn = db({1: "active", 2: "reserved", 3: "sold", 4: "unknown"})
    assert {c.listing_id for c in load_population(conn, {"barbour"})} == {1, 2}
    kept = load_population(conn, {"barbour"}, sold_at_visit=True)
    assert {c.listing_id for c in kept} == {1, 2, 3}
    assert {c.listing_id: c.state_at_visit for c in kept}[3] == "sold"
