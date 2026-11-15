import io
import json
import random
from dataclasses import replace
from decimal import Decimal

import pytest
from PIL import Image

from flair.ingest import store
from flair.ingest.collector import Collector, Config, CycleReport, brand_matches, pick_tracked
from flair.ingest.source import Blocked, ItemCheck, ItemDetails, ItemState, Listing, Niche
from flair.text import normalize


def _webp() -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (60, 80), (120, 30, 30)).save(b, "WEBP")
    return b.getvalue()


WEBP = _webp()


def mk(id_: int, brand: str = "Carhartt", promoted: bool = False) -> Listing:
    return Listing(
        id=id_,
        title=f"veste {id_}",
        brand=brand,
        size="M",
        condition="Bon état",
        price=Decimal("50"),
        total_price=Decimal("53.20"),
        currency="EUR",
        favourites=0,
        is_promoted=promoted,
        is_pro=False,
        photo_url=None,
        url=f"https://example.test/items/{id_}",
    )


class FakeSource:
    name = "fake"

    def __init__(self, pages: list[list[Listing]]):
        self.pages = pages
        self.states: dict[int, ItemState] = {}
        self.checked: list[int] = []
        self.photos_fetched: list[str] = []
        self.block = False

    def fetch_listings(self, niche: Niche) -> list[Listing]:
        if self.block:
            raise Blocked("403")
        return self.pages.pop(0) if self.pages else []

    def check_item(self, listing_id: int) -> ItemCheck:
        self.checked.append(listing_id)
        details = ItemDetails(
            description=f"desc {listing_id}",
            attributes={"color": "Noir", "upload_date": "Il y a 5 minutes"},
            age_s=300,
            photo_urls=(f"https://img.test/{listing_id}/a", f"https://img.test/{listing_id}/b"),
        )
        return ItemCheck(self.states.get(listing_id, ItemState.ACTIVE), {"fake": True}, details)

    def fetch_photo(self, url: str) -> bytes:
        self.photos_fetched.append(url)
        return WEBP


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


NICHE = Niche("carhartt", {}, frozenset({"carhartt"}))
CFG = Config(liquidity_horizons_h=(6, 24, 48), track_per_group=1)  # frozen scenarios, independent of the setting


def make(pages, tmp_path=None, niches=(NICHE,), free_gb=100.0, cfg=CFG):
    clock = Clock()
    src = FakeSource(pages)
    conn = store.connect(":memory:")
    col = Collector(
        src,
        conn,
        list(niches),
        cfg,
        images_dir=tmp_path,
        clock=clock,
        sleep=clock.sleep,
        rng=random.Random(0),
        free_bytes=lambda p: int(free_gb * 1e9),
    )
    return col, src, conn, clock


def tracked_ids(conn):
    return {r[0] for r in conn.execute("SELECT DISTINCT listing_id FROM liquidity_checks")}


def test_brand_normalization():
    assert normalize("Samsøe Samsøe") == "samsoe samsoe"
    assert normalize("Maison Kitsuné") == "maison kitsune"
    assert brand_matches("Carhartt WIP", frozenset({"carhartt"}))
    assert brand_matches("Arc’teryx", frozenset({"arc'teryx"}))
    assert not brand_matches("Carharttish", frozenset({"carhartt"}))
    assert not brand_matches(None, frozenset({"carhartt"}))


def test_first_crawl_is_backlog_not_tracked():
    col, _, conn, _ = make([[mk(1), mk(2)]])
    r = col.run_cycle()
    assert r.new == 2 and r.fresh == 0 and r.scheduled == 0
    assert conn.execute("SELECT count(*) FROM listings WHERE fresh = 0").fetchone()[0] == 2


def test_fresh_rule():
    # 10 seen at the 1st pass; then: 12 fresh, 5 (shows up at the bottom, old id) not,
    # 13 sponsored not, Zara filtered.
    col, _, conn, _ = make([[mk(10)], [mk(12), mk(13, promoted=True), mk(10), mk(5), mk(14, "Zara")]])
    col.run_cycle()
    r = col.run_cycle()
    assert r.new == 3 and r.fresh == 1
    assert dict(conn.execute("SELECT id, fresh FROM listings")) == {10: 0, 12: 1, 13: 0, 5: 0}
    assert tracked_ids(conn) == {12}


def test_one_tracked_per_group_per_cycle():
    fresh = [("heritage:a", mk(1)), ("heritage:b", mk(2)), ("carhartt", mk(3)), ("carhartt", mk(4))]
    picked = pick_tracked(fresh, 1)
    assert len(picked) == 2
    assert {li.id for li in picked} & {1, 2} and {li.id for li in picked} & {3, 4}
    assert pick_tracked(fresh, 1) == picked  # reproducible


def test_immediate_visit_stores_details_and_photos(tmp_path):
    col, src, conn, _ = make([[mk(1)], [mk(3)]], tmp_path)
    col.run_cycle()
    r = col.run_cycle()
    assert src.checked == [3]  # horizon 0: visit in the same cycle
    assert r.photos == 2
    desc, attrs, age, n = conn.execute(
        "SELECT description, attributes, age_s, n_photos FROM item_details WHERE listing_id = 3"
    ).fetchone()
    assert desc == "desc 3" and json.loads(attrs)["color"] == "Noir" and age == 300 and n == 2
    paths = [p for (p,) in conn.execute("SELECT path FROM item_photos WHERE listing_id = 3 ORDER BY position")]
    assert paths == ["fake/3/00.avif", "fake/3/01.avif"]
    with Image.open(tmp_path / "fake/3/00.avif") as im:
        assert im.format == "AVIF" and im.size == (60, 80)


def test_unreadable_photo_kept_as_is(tmp_path):
    col, src, conn, _ = make([[mk(1)], [mk(3)]], tmp_path)
    src.fetch_photo = lambda url: b"RIFF\x00\x00\x00\x00WEBPcorrompu"
    col.run_cycle()
    col.run_cycle()
    assert (tmp_path / "fake/3/00.webp").exists()


def test_details_and_photos_only_once(tmp_path):
    col, src, conn, clock = make([[mk(1)], [mk(3)]], tmp_path)
    col.run_cycle()
    col.run_cycle()
    clock.t += 6 * 3600 + 60
    col.run_cycle()
    assert src.checked == [3, 3]
    assert len(src.photos_fetched) == 2


def test_low_disk_skips_photos(tmp_path):
    col, src, conn, _ = make([[mk(1)], [mk(3)]], tmp_path, free_gb=1.0)
    col.run_cycle()
    col.run_cycle()
    assert src.photos_fetched == []
    assert conn.execute("SELECT count(*) FROM item_details").fetchone()[0] == 1  # details kept


def test_photos_missed_on_full_disk_are_backfilled(tmp_path):
    col, src, conn, _ = make([[mk(1)], [mk(3)], []], tmp_path, free_gb=1.0)
    col.run_cycle()
    col.run_cycle()
    assert src.photos_fetched == []
    col.free_bytes = lambda p: int(100e9)  # space freed
    col.run_cycle()
    assert len(src.photos_fetched) == 2  # the two photos of listing 3, caught up
    assert store.missing_photos(conn, "fake", 10) == []


def test_checks_run_when_due_and_terminal_state_propagates():
    col, src, conn, clock = make([[mk(1)], [mk(3)]])
    col.run_cycle()
    col.run_cycle()
    assert src.checked == [3]
    clock.t += 6 * 3600 + 60
    col.run_cycle()
    assert src.checked == [3, 3]
    src.states[3] = ItemState.SOLD
    clock.t += 18 * 3600
    col.run_cycle()
    assert src.checked == [3, 3, 3]
    clock.t += 30 * 3600
    col.run_cycle()
    assert src.checked == [3, 3, 3]  # +48h inherits "sold" without a request
    states = dict(conn.execute("SELECT horizon_h, state FROM liquidity_checks WHERE listing_id = 3"))
    assert states == {0: "active", 6: "active", 24: "sold", 48: "sold"}


def test_blocked_backoff_then_stop():
    col, src, conn, clock = make([])
    src.block = True
    t0 = clock.t
    assert col.run_forever(max_cycles=10) == "5 blocages consécutifs : arrêt du collecteur"
    errors = conn.execute("SELECT count(*) FROM crawls WHERE error = 'blocked'").fetchone()[0]
    assert errors == CFG.max_consecutive_blocks  # stop after 5 blocks
    # backoff: 2+4+8+16 × 10 min (±20%) ≥ 0.8 × 30 × 600 s
    assert clock.t - t0 >= 0.8 * 30 * 600


def test_prices_stored_in_cents():
    col, _, conn, _ = make([[mk(1)]])
    col.run_cycle()
    assert conn.execute("SELECT price_cents, total_cents FROM sightings").fetchone() == (5000, 5320)


@pytest.mark.parametrize("state", [ItemState.SOLD, ItemState.GONE])
def test_terminal_states(state):
    assert state.terminal
    assert not ItemState.RESERVED.terminal


def test_all_fresh_visited_but_only_sample_followed():
    niches = [Niche("carhartt", {}, frozenset({"carhartt"}))]
    col, src, conn, clock = make([[mk(1)], [mk(5), mk(4), mk(3)]], niches=niches)
    col.run_cycle()
    col.run_cycle()
    assert sorted(src.checked) == [3, 4, 5]  # all the fresh ones visited
    followed = {r[0] for r in conn.execute("SELECT DISTINCT listing_id FROM liquidity_checks WHERE horizon_h > 0")}
    assert len(followed) == CFG.track_per_group  # sample per group for liquidity
    assert conn.execute("SELECT count(*) FROM item_details").fetchone()[0] == 3


def test_reserved_revisits_before_first_visits():
    # 6 h clock jump with no collection gap (threshold raised for the test).
    cfg = replace(CFG, max_gap_s=10 * 3600)
    col, src, conn, clock = make([[mk(1)], [mk(3)], [mk(7), mk(6)]], cfg=cfg)
    col.run_cycle()
    col.run_cycle()
    clock.t += 6 * 3600 + 60
    src.checked.clear()
    col.run_cycle()
    assert src.checked[0] == 3 and set(src.checked[1:]) == {6, 7}


def test_revisit_reserve_is_capped_and_newest_first():
    conn = store.connect(":memory:")
    now = 1_000_000
    # 20 due revisits, from the oldest (id 0) to the most recent (id 19)
    for i in range(20):
        store.schedule_checks(conn, "fake", [i], now - 6 * 3600 - (20 - i) * 60, (6,))
    store.schedule_checks(conn, "fake", [100, 101], now - 60, (0,))
    clock = Clock(now)
    src = FakeSource([])
    col = Collector(src, conn, [], Config(reserved_revisits=5), clock=clock, sleep=clock.sleep, rng=random.Random(0))
    col.run_checks(CycleReport(), deadline=None)
    assert src.checked[:5] == [19, 18, 17, 16, 15]  # reserve: the most recently due
    assert src.checked[5:7] == [100, 101]  # then the first visits
    assert src.checked[7:] == list(range(14, -1, -1))  # then the rest if time remains


def test_time_budget_leaves_backlog():
    pages = [[mk(1)], [mk(i) for i in range(100, 400)]]  # 300 visits × ~2.75 s > budget
    col, src, conn, clock = make(pages)
    col.run_cycle()
    r = col.run_cycle()
    assert 0 < r.checks < 300 and r.backlog == 300 - r.checks
    assert clock.t - 1_000_000 < 2 * CFG.cycle_s  # collection keeps its pace


def test_gap_resets_freshness():
    col, src, conn, clock = make([[mk(1)], [mk(2)], [mk(3), mk(2)], [mk(4)]])
    col.run_cycle()
    col.run_cycle()  # 2 fresh
    clock.t += 7 * 3600  # machine off for 7 h
    r = col.run_cycle()  # 3 published during the gap: not fresh
    assert r.new == 1 and r.fresh == 0
    r = col.run_cycle()  # pace recovered: 4 fresh
    assert r.fresh == 1
    assert dict(conn.execute("SELECT id, fresh FROM listings")) == {1: 0, 2: 1, 3: 0, 4: 1}


def test_block_slows_pages_then_recovers():
    class Flaky(FakeSource):
        def __init__(self):
            super().__init__([])
            self.calls = 0

        def fetch_listings(self, niche):
            self.calls += 1
            if self.calls == 2:
                raise Blocked("429")
            return []

    clock = Clock()
    src = Flaky()
    cfg = Config(clean_cycles_to_speed_up=2)
    col = Collector(
        src, store.connect(":memory:"), [NICHE, NICHE], cfg, clock=clock, sleep=clock.sleep, rng=random.Random(0)
    )
    col.run_forever(max_cycles=2)
    assert col.slowdown == 2.0  # blocked at cycle 1: ×2
    col.run_forever(max_cycles=2)
    assert col.slowdown == 1.0  # 2 clean cycles: back to the base pace


def test_silent_failure_alerts_and_stops():
    class Broken(FakeSource):
        def fetch_listings(self, niche):
            raise ValueError("clé items introuvable")

    clock = Clock()
    alerts = []
    col = Collector(
        Broken([]),
        store.connect(":memory:"),
        [NICHE, NICHE],
        Config(),
        clock=clock,
        sleep=clock.sleep,
        rng=random.Random(0),
        on_alert=alerts.append,
    )
    reason = col.run_forever(max_cycles=10)
    assert "arrêt" in alerts[-1] and reason == alerts[-1]
    assert clock.t - 1_000_000 < 3 * 700  # stopped after 3 cycles, not 10


def test_one_niche_failing_alerts_without_stopping():
    other = Niche("barbour", {}, None)

    class HalfBroken(FakeSource):
        def fetch_listings(self, niche):
            return [] if niche.name == "carhartt" else [mk(1, "Barbour")]  # carhartt: empty page

    clock = Clock()
    alerts = []
    conn = store.connect(":memory:")
    col = Collector(
        HalfBroken([]),
        conn,
        [NICHE, other],
        Config(),
        clock=clock,
        sleep=clock.sleep,
        rng=random.Random(0),
        on_alert=alerts.append,
    )
    assert col.run_forever(max_cycles=6) is None  # planned stop, not on alert
    assert alerts == ["niche carhartt : 3 cycles d'affilée sans annonce"]
    assert conn.execute("SELECT count(*) FROM crawls WHERE error = 'page vide'").fetchone()[0] == 6


def test_aberrant_visits_alert_and_stop():
    class Redirecting(FakeSource):
        def check_item(self, listing_id):
            self.checked.append(listing_id)
            return ItemCheck(ItemState.GONE, {"redirect": "/ailleurs"})

    clock = Clock()
    alerts = []
    pages = [[mk(1)], [mk(i) for i in range(100, 115)]] + [[]] * 5
    col = Collector(
        Redirecting(pages),
        store.connect(":memory:"),
        [NICHE],
        Config(),
        clock=clock,
        sleep=clock.sleep,
        rng=random.Random(0),
        on_alert=alerts.append,
    )
    reason = col.run_forever(max_cycles=5)
    assert len(alerts) == 1 and "aberrantes" in alerts[0] and reason == alerts[0]


def test_heartbeat_called_each_cycle_with_next_time():
    beats = []
    clock = Clock()
    col = Collector(
        FakeSource([[mk(1)], [mk(2)]]),
        store.connect(":memory:"),
        [NICHE],
        Config(),
        clock=clock,
        sleep=clock.sleep,
        rng=random.Random(0),
        on_cycle_end=lambda report, next_at: beats.append((clock.t, next_at)),
    )
    col.run_forever(max_cycles=2)
    assert len(beats) == 2
    assert all(0.7 * 600 <= next_at - t0 <= 1.3 * 600 for t0, next_at in [(1_000_000.0, beats[0][1])])


def test_watched_candidates_are_revisited_apart_from_liquidity_sample():
    niches = [Niche("carhartt", {}, frozenset({"carhartt"}))]
    col, src, conn, clock = make([[mk(1)], [mk(5), mk(4), mk(3)]], niches=niches)
    col.run_cycle()
    col.run_cycle()
    sampled = {r[0] for r in conn.execute("SELECT listing_id FROM liquidity_checks WHERE horizon_h > 0")}
    store.schedule_watch(conn, "fake", [3, 4, 5], (6, 24))
    watched = {r[0] for r in conn.execute("SELECT listing_id FROM watch_checks")}
    assert watched == {3, 4, 5} - sampled  # not two trackings for the same listing
    lid = min(watched)
    src.states[lid] = ItemState.SOLD
    src.checked.clear()
    clock.t += 6 * 3600 + 60
    col.run_cycle()
    assert lid in src.checked
    assert dict(conn.execute("SELECT horizon_h, state FROM watch_checks WHERE listing_id = ?", (lid,))) == {
        6: "sold",
        24: "sold",
    }  # +24 h inherits without a request
    out = store.outcomes(conn, "fake", [lid])[lid]
    assert out["state"] == "sold" and 6 <= out["sold_within_h"] < 7
    assert not conn.execute("SELECT 1 FROM liquidity_checks WHERE listing_id = ? AND horizon_h > 0", (lid,)).fetchone()
