from datetime import datetime

import numpy as np

from flair.features.table import CATEGORICAL, NUMERIC, Data, dedupe_reposts, size_rank
from flair.ingest import store
from flair.ingest.population import Candidate
from flair.pricing.model import Encoder, comparables, conformal_margin, deal_score, knn_by_brand, knn_price, past_only
from flair.pricing.targets import favourites_at, sale_speed


def cand(i: int, t: int, price: int, desc: str = "", title: str = "Veste Barbour") -> Candidate:
    return Candidate(i, "barbour", "Barbour", "Très bon état", "M", title, price, "", t, desc, {})


def test_reposts_keep_the_first_listing():
    long = "Veste Barbour Bedale taille M, très bon état, cirée l'an dernier, envoi rapide."
    kept = dedupe_reposts([cand(2, 20, 9000, long), cand(1, 10, 9900, long), cand(3, 30, 9000)])
    assert sorted(c.listing_id for c in kept) == [1, 3]  # same description: a single listing, the oldest


def test_knn_ignores_near_duplicates():
    X = np.array([[1.0, 0.0], [1.0, 0.0], [0.8, 0.6], [0.6, 0.8]])
    y = np.array([5.0, 5.0, 3.0, 1.0])
    # The query is identical to the first two: their prices must not count.
    assert knn_price(X[:1], X, y, k=1)[0, 0] == 3.0


def test_weighted_knn_follows_the_closest_neighbour():
    X = np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8]])
    y = np.array([5.0, 3.0, 1.0])
    q = np.array([[np.cos(0.96), np.sin(0.96)]])  # similarities 0.57, 0.95 and 1.00 (same photo, ignored)
    median, weighted, sim = knn_price(q, X, y, k=2)[0]
    assert median == 4.0 and abs(weighted - 3.0) < 0.01 and abs(sim - 0.76) < 0.01


def test_knn_stays_within_brand_unless_too_rare():
    X = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    y = np.array([5.0, 3.0, 1.0])
    q = np.array([[0.8, 0.6], [0.8, 0.6]])
    # Visually closest: the Sandro listing (3.0); but the Barbour query reads only Barbours.
    out = knn_by_brand(q, ["barbour", "rare"], X, ["barbour", "sandro", "barbour"], y, k=1, min_brand=2)
    assert out[:, 0].tolist() == [5.0, 3.0]  # rare brand: fall back on the whole train set


def row(brand, model, cond=2):
    return {"brand": brand, "model_line": model, "garment_type": None, "condition": cond, "group": "g"}


def test_comparables_back_off_to_wider_cells():
    rows = [row("barbour", "bedale")] * 10 + [row("barbour", "other")] * 10
    train = Data(np.arange(20), np.zeros(20), np.r_[np.full(10, 5.0), np.full(10, 3.0)], rows, np.zeros((20, 2)))
    query = Data(
        np.arange(2), np.zeros(2), np.zeros(2), [row("barbour", "bedale"), row("barbour", "rare")], np.zeros((2, 2))
    )
    assert comparables(train, query).tolist() == [5.0, 4.0]  # full cell, then fall back on the brand


def test_conformal_margin_restores_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 2000)
    lo, hi = np.full(2000, -0.5), np.full(2000, 0.5)  # interval too narrow (≈ 38%)
    m = conformal_margin(lo[:1000], hi[:1000], y[:1000], alpha=0.2)
    assert m > 0 and abs(np.mean((y[1000:] >= lo[1000:] - m) & (y[1000:] <= hi[1000:] + m)) - 0.8) < 0.04


def test_deal_score_scale():
    s = deal_score(np.log([100.0, 60.0, 40.0]), np.log([60.0] * 3), np.log([100.0] * 3))
    assert np.allclose(s[:2], [0, 1]) and s[2] > 1


def test_encoder_maps_unseen_and_missing_to_nan():
    enc = Encoder([{"brand": "barbour"}] * 25, drop=set(CATEGORICAL + NUMERIC) - {"brand", "size"})
    M = enc([{"brand": "inconnue", "size": None}, {"brand": "barbour", "size": size_rank("L")}])
    assert np.isnan(M[0]).all() and M[1].tolist() == [0.0, 3.0]


def test_train_features_only_look_at_previous_days():
    day = 86400
    t = np.array([0, 3600, day, day + 3600, 2 * day]) + datetime(2026, 10, 20).timestamp()
    d = Data(np.arange(5), t, np.zeros(5), [{}] * 5, np.zeros((5, 2)))
    latest_seen = past_only(d, lambda ref, q: np.full((len(q.y), 1), ref.t.max()), 1)[:, 0]
    assert np.isnan(latest_seen[:2]).all()  # first day: no past
    assert (latest_seen[2:] < t[2:] - (t[2:] - t[0]) % day).all()  # nothing from the same day or after


def test_favourites_read_at_one_hour_without_promoted_listings(tmp_path):
    conn = store.connect(tmp_path / "v.sqlite")
    conn.execute("INSERT INTO crawls (id, source, niche, started_at) VALUES (1, 'vinted', 'n', 0)")
    for lid, promoted in ((1, 0), (2, 0), (3, 1)):
        conn.execute(
            "INSERT INTO listings (source, id, niche, title, currency, url, is_pro, first_seen_at, "
            "first_seen_promoted, fresh, last_seen_at) VALUES ('vinted', ?, 'n', 't', 'EUR', '', 0, 0, ?, 1, 0)",
            (lid, promoted),
        )
    sightings = [
        (1, 0, 0),
        (1, 3000, 4),
        (1, 5000, 9),  # 50 min: 4 favourites; after 1 h, ignored
        (2, 0, 0),
        (2, 600, 2),  # last seen at 10 min: too early
        (3, 3000, 7),
    ]  # promoted
    conn.executemany(
        "INSERT INTO sightings (source, listing_id, crawl_id, seen_at, position, price_cents, "
        "favourites, is_promoted) VALUES ('vinted', ?, 1, ?, 0, 1000, ?, 0)",
        sightings,
    )
    assert favourites_at(conn) == {1: 4}


def test_sale_speed_takes_the_first_sold_horizon(tmp_path):
    conn = store.connect(tmp_path / "v.sqlite")
    h = 3600
    checks = [
        (1, 0, "active"),
        (1, 6, "sold"),
        (1, 24, "sold"),
        (1, 48, "sold"),  # sold between 30 min and 7 h
        (2, 0, "active"),
        (2, 48, "active"),  # unsold
        (3, 0, "active"),
        (3, 6, "gone"),
        (3, 48, "gone"),  # gone without a signal: ignored
        (4, 24, "reserved"),
        (4, 48, "reserved"),
    ]
    conn.executemany(
        "INSERT INTO liquidity_checks (source, listing_id, horizon_h, due_at, checked_at, state) "
        "VALUES ('vinted', ?, ?, ?, ?, ?)",
        [(i, hz, hz * h, hz * h, st) for i, hz, st in checks],
    )
    # Recent listing sold fast: the 48 h horizon has not elapsed yet, no label (otherwise bias towards "sold").
    conn.executemany(
        "INSERT INTO liquidity_checks (source, listing_id, horizon_h, due_at, checked_at, state) "
        "VALUES ('vinted', 5, ?, ?, ?, 'sold')",
        [(6, 70 * h, 70 * h), (48, 112 * h, 70 * h)],
    )
    conn.execute(
        "INSERT INTO liquidity_checks (source, listing_id, horizon_h, due_at, checked_at, state) "
        "VALUES ('vinted', 6, 0, 0, ?, 'active')",
        (100 * h,),
    )  # last revisit: t = 100 h
    assert sale_speed(conn) == {1: "sold_7h", 2: "unsold_2d", 4: "sold_1d"}
