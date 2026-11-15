import math
from decimal import Decimal

from flair.ingest import store
from flair.ingest.niche_selection import compute, coverage_hours, render, residual_dispersion, wilson
from flair.ingest.source import ItemCheck, ItemState, Listing

T0 = 1_000_000


def mk(id_, price, brand="Carhartt", cond="Très bon état"):
    return Listing(
        id=id_,
        title="v",
        brand=brand,
        size="M",
        condition=cond,
        price=Decimal(price),
        total_price=None,
        currency="EUR",
        favourites=0,
        is_promoted=False,
        is_pro=False,
        photo_url=None,
        url="u",
    )


def crawl(conn, niche, t, listings):
    return store.record_crawl(conn, "s", niche, listings, t, 0)


def test_wilson():
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_dispersion():
    same = [("a", "x", 50.0)] * 10
    assert residual_dispersion(same) == 0.0
    spread = [("a", "x", p) for p in (20, 30, 40, 50, 60, 80, 100, 150)]
    assert residual_dispersion(spread) > 0.3
    # Dispersion explained by condition is not "residual"
    by_cond = [("a", "neuf", 100.0)] * 6 + [("a", "usé", 30.0)] * 6
    assert residual_dispersion(by_cond) == 0.0


def test_coverage_ignores_gaps():
    conn = store.connect(":memory:")
    for t in (T0, T0 + 600, T0 + 1200, T0 + 1200 + 7 * 3600, T0 + 1800 + 7 * 3600):
        crawl(conn, "n", t, [])
    assert coverage_hours(conn)["n"] == 3 * 600 / 3600


def test_compute_filters_and_liquidity():
    conn = store.connect(":memory:")
    # "big": 2 h of collection, 12 fresh at €50-120; "cheap": low prices; "tiny": 1 fresh
    crawl(conn, "big", T0, [mk(1, 60)])
    crawl(conn, "cheap", T0, [mk(1001, 10)])
    crawl(conn, "tiny:a", T0, [mk(2001, 90)])
    for k in range(1, 13):
        t = T0 + k * 600
        crawl(conn, "big", t, [mk(1 + k, 50 + 6 * k)])
        crawl(conn, "cheap", t, [mk(1001 + k, 10 + k)])
        crawl(conn, "tiny:a", t, [mk(2002, 90)] if k == 6 else [])
    # "big" liquidity: 2 → sold on time, 3 → active on time, 4 → seen too late (excluded),
    # 5 → deleted at the 1st visit (state propagated, kept)
    for lid in (2, 3, 4, 5):
        store.schedule_checks(conn, "s", [lid], T0, (0, 6))
    store.record_check(conn, "s", 2, 6, ItemCheck(ItemState.SOLD, {}), T0 + 6 * 3600 + 60)
    store.record_check(conn, "s", 3, 6, ItemCheck(ItemState.ACTIVE, {}), T0 + 6 * 3600 + 60)
    store.record_check(conn, "s", 4, 6, ItemCheck(ItemState.SOLD, {}), T0 + 12 * 3600)
    store.record_check(conn, "s", 5, 0, ItemCheck(ItemState.GONE, {}), T0 + 300)
    store.schedule_checks(conn, "s", [1002], T0, (6,))
    store.record_check(conn, "s", 1002, 6, ItemCheck(ItemState.SOLD, {}), T0 + 6 * 3600)

    stats = {s.group: s for s in compute(conn, min_fresh_per_h=4, min_median_price=40)}
    big, cheap, tiny = stats["big"], stats["cheap"], stats["tiny"]
    assert big.fresh == 12 and big.fresh_per_h == 6.0
    assert (big.tracked_6h, big.gone_6h, big.sold_6h) == (3, 2, 1)
    assert big.passes_volume and big.passes_price and big.score > 0
    assert cheap.passes_volume and not cheap.passes_price and cheap.score == 0
    assert tiny.fresh == 1 and not tiny.passes_volume

    report = render(list(stats.values()), 3, 4, 40)
    assert "✅ retenue" in report and "❌ prix" in report and "❌ volume" in report
