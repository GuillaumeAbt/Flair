"""Generic collection loop: page 1 of each niche + tracking a sample of listings.

Sequential, random delays between requests. If the source blocks, cycles are spaced
out (exponential backoff) and then it stops; protections are never bypassed.

Visits: every fresh listing is visited right away (details + photos,
before it disappears). For liquidity, `track_per_group` of them
per niche group and per cycle (drawn on the id hash) are
revisited at +6 h, +24 h, +48 h. Visits stop when the cycle's time
budget is used up, so that collection keeps its pace; the rest
goes to the next cycle.
"""

import logging
import random
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from flair.ingest import store
from flair.ingest.images import to_avif
from flair.ingest.source import Blocked, ItemCheck, Listing, Niche, Source
from flair.text import normalize

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    cycle_s: float = 600.0  # one pass every ~10 min
    cycle_jitter: float = 0.2  # ±20%
    delay_s: tuple[float, float] = (3.0, 8.0)  # between two pages (shorter delays trigger 429s during the day)
    photo_delay_s: tuple[float, float] = (0.1, 0.3)  # between two images (CDN)
    liquidity_horizons_h: tuple[int, ...] = (2, 6, 24, 48)  # 2 h: catches fast sales
    track_per_group: int = 2  # listings tracked for liquidity, per group and per cycle
    reserved_revisits: int = 15  # revisits done first at each cycle
    max_checks_per_cycle: int = 250
    photo_backfill_per_cycle: int = 40  # listings with missed photos (disk full), caught up per cycle
    checks_budget_frac: float = 0.9  # share of the cycle allotted to collection + visits
    min_free_gb: float = 5.0  # below this, no more image downloads
    max_gap_s: int = 1800  # beyond this, the next pass counts nothing as fresh
    max_backoff_s: float = 7200.0
    max_consecutive_blocks: int = 5
    max_failed_cycles: int = 3  # consecutive cycles in which every niche fails: alert + stop
    niche_alert_cycles: int = 3  # a niche failing (error or empty page) 3 cycles in a row: alert
    niche_realert_cycles: int = 18  # then a reminder every ~3 h while it lasts
    anomaly_min_visits: int = 10  # aberrant visits: judged from 10 visits in the cycle
    anomaly_share: float = 0.8  # ≥ 80% unknown or deleted: alert + stop
    max_slowdown: float = 4.0  # after a block, delay between pages ×2, up to ×4
    clean_cycles_to_speed_up: int = 6  # ~1 h without a block: the factor is halved


def brand_matches(brand: str | None, allowed: frozenset[str]) -> bool:
    if not brand:
        return False
    b = normalize(brand)
    return any(b == a or b.startswith(a + " ") for a in allowed)


def niche_group(niche_name: str) -> str:
    return niche_name.split(":", 1)[0]


def _mix(listing_id: int) -> int:
    """Deterministic hash of the id: reproducible draw, independent of page order."""
    return (listing_id * 2654435761) % 2**32


def pick_tracked(fresh: Sequence[tuple[str, Listing]], per_group: int) -> list[Listing]:
    by_group: dict[str, list[Listing]] = defaultdict(list)
    for niche_name, li in fresh:
        by_group[niche_group(niche_name)].append(li)
    picked: list[Listing] = []
    for items in by_group.values():
        picked += sorted(items, key=lambda li: _mix(li.id))[:per_group]
    return picked


@dataclass
class CycleReport:
    requests: int = 0
    new: int = 0
    fresh: int = 0
    scheduled: int = 0
    checks: int = 0
    photos: int = 0
    backlog: int = 0  # due visits not done at the end of the cycle
    errors: int = 0
    blocked: bool = False
    failed_niches: list[str] = field(default_factory=list)  # error or page without listings
    visit_states: Counter = field(default_factory=Counter)

    def visit_anomaly(self, min_visits: int, share: float) -> bool:
        n = sum(self.visit_states.values())
        bad = self.visit_states["unknown"] + self.visit_states["gone"]
        return n >= min_visits and bad >= share * n


@dataclass
class Streaks:
    """Consecutive cycles counted across a run: they decide the alerts, the stops and the pace."""

    blocks: int = 0  # blocked cycles in a row
    clean: int = 0  # cycles without a block in a row, since the last change of pace
    failed: int = 0  # cycles in a row in which every niche failed
    niche: dict[str, int] = field(default_factory=lambda: defaultdict(int))  # per niche: failed cycles in a row


class Clock:
    """Wall time and waiting, in seconds. Tests pass a subclass whose `sleep` moves its time forward."""

    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class Collector:
    def __init__(
        self,
        source: Source,
        conn: sqlite3.Connection,
        niches: Sequence[Niche],
        config: Config = Config(),
        *,
        images_dir: Path | None = None,
        clock: Clock | None = None,
        rng: random.Random | None = None,
        free_bytes: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
        slowdown: float = 1.0,
        on_alert: Callable[[str], None] = lambda msg: None,
        on_cycle_end: Callable[[CycleReport, float], None] = lambda report, next_at: None,
    ) -> None:
        self.source, self.conn, self.niches, self.cfg = source, conn, niches, config
        self.images_dir = images_dir
        if images_dir is not None:
            images_dir.mkdir(parents=True, exist_ok=True)
        self.clock, self.free_bytes = clock or Clock(), free_bytes
        self.rng = rng or random.Random()
        self.slowdown = slowdown
        self.on_alert = on_alert
        self.on_cycle_end = on_cycle_end  # (report, planned time of the next cycle): heartbeat
        self._first_request = True

    def _pause(self, bounds: tuple[float, float] | None = None) -> None:
        """Delay before a request. Without `bounds` (pages): slowed by `slowdown`."""
        if not self._first_request:
            lo, hi = bounds or (self.cfg.delay_s[0] * self.slowdown, self.cfg.delay_s[1] * self.slowdown)
            self.clock.sleep(self.rng.uniform(lo, hi))
        self._first_request = False

    # --- Collection -----------------------------------------------------------

    def collect_niche(self, niche: Niche, report: CycleReport) -> list[Listing]:
        """Collects one niche and returns its fresh listings."""
        self._pause()
        started = int(self.clock.now())
        t0 = time.perf_counter()
        report.requests += 1
        try:
            listings = self.source.fetch_listings(niche)
        except Blocked:
            store.record_crawl_error(self.conn, self.source.name, niche.name, started, "blocked")
            raise
        except Exception as e:  # network, parsing: note it and move on to the next niche
            log.warning("niche %s: %s", niche.name, e)
            store.record_crawl_error(self.conn, self.source.name, niche.name, started, repr(e)[:500])
            report.errors += 1
            report.failed_niches.append(niche.name)
            return []
        if not listings:
            # "Normal" response with no listing at all: probable silent failure.
            log.warning("niche %s: page without listings", niche.name)
            store.record_crawl_error(self.conn, self.source.name, niche.name, started, "empty page")
            report.failed_niches.append(niche.name)
            return []
        if niche.brands is not None:
            kept = [li for li in listings if brand_matches(li.brand, niche.brands)]
            if log.isEnabledFor(logging.DEBUG):
                dropped = Counter(li.brand for li in listings if li not in kept)
                log.debug("niche %s, brands left out: %s", niche.name, dropped.most_common(5))
        else:
            kept = listings
        new, fresh = store.record_crawl(
            self.conn,
            self.source.name,
            niche.name,
            kept,
            started,
            int((time.perf_counter() - t0) * 1000),
            self.cfg.max_gap_s,
        )
        report.new += len(new)
        report.fresh += len(fresh)
        log.info(
            "niche %-28s %2d/%2d kept, %2d new, %2d fresh",
            niche.name,
            len(kept),
            len(listings),
            len(new),
            len(fresh),
        )
        return fresh

    # --- Tracking --------------------------------------------------------------

    def _download_photos(self, listing_id: int, report: CycleReport) -> None:
        """Downloads the listing's photos not stored yet and converts them to AVIF; nothing when the disk is
        nearly full (`backfill_photos` catches up later). A failed photo is recorded with its error; a block stops
        everything."""
        if self.images_dir is None:
            return
        if self.free_bytes(self.images_dir) < self.cfg.min_free_gb * 1e9:
            log.warning("less than %.0f GB free: photos of %d not downloaded", self.cfg.min_free_gb, listing_id)
            return
        folder = self.images_dir / self.source.name / str(listing_id)
        folder.mkdir(parents=True, exist_ok=True)
        for position, url in store.pending_photos(self.conn, self.source.name, listing_id):
            self._pause(self.cfg.photo_delay_s)
            report.requests += 1
            try:
                data = self.source.fetch_photo(url)
            except Blocked:
                raise
            except Exception as e:
                store.record_photo(self.conn, self.source.name, listing_id, position, None, None, repr(e)[:200])
                report.errors += 1
                continue
            try:
                data, ext = to_avif(data), ".avif"
            except Exception as e:  # unreadable image: keep the original
                log.warning("AVIF %d/%d: %s", listing_id, position, e)
                ext = ".webp" if data[8:12] == b"WEBP" else ".jpg"
            path = folder / f"{position:02d}{ext}"
            path.write_bytes(data)
            store.record_photo(
                self.conn, self.source.name, listing_id, position, str(path.relative_to(self.images_dir)), len(data)
            )
            report.photos += 1

    def backfill_photos(self, report: CycleReport, deadline: float | None = None) -> None:
        """Photos missed for lack of space, caught up with the time left in the cycle (never in parallel)."""
        if self.images_dir is None or self.free_bytes(self.images_dir) < self.cfg.min_free_gb * 1e9:
            return
        for listing_id in store.missing_photos(self.conn, self.source.name, self.cfg.photo_backfill_per_cycle):
            if deadline is not None and self.clock.now() >= deadline:
                break
            self._download_photos(listing_id, report)

    def _visit(self, listing_id: int, horizon: int, report: CycleReport, table: str = "liquidity_checks") -> None:
        """Visits one listing at one horizon and records its state; the first visit that shows the page's content
        also stores its description, attributes and photos."""
        self._pause()
        report.requests += 1
        try:
            check: ItemCheck = self.source.check_item(listing_id)
        except Blocked:
            raise
        except Exception as e:
            log.warning("visit %d (+%dh): %s", listing_id, horizon, e)
            report.errors += 1
            return
        now = int(self.clock.now())
        store.record_check(self.conn, self.source.name, listing_id, horizon, check, now, table)
        report.checks += 1
        report.visit_states[check.state.value] += 1
        if check.details is not None and not store.has_details(self.conn, self.source.name, listing_id):
            store.record_details(self.conn, self.source.name, listing_id, check, now)
            self._download_photos(listing_id, report)
        log.info("visit %d +%dh: %s", listing_id, horizon, check.state)

    def run_checks(self, report: CycleReport, deadline: float | None = None) -> None:
        """Order: `reserved_revisits` revisits, then first visits, then
        the watched candidates (stage 4), then the other revisits, as long as
        the time budget allows."""
        now = int(self.clock.now())
        name, cap = self.source.name, self.cfg.max_checks_per_cycle
        liq, watch = "liquidity_checks", "watch_checks"
        revisits = [(lid, h, liq) for lid, h in store.due_revisits(self.conn, name, now, cap)]
        first = [(lid, h, liq) for lid, h in store.due_checks(self.conn, name, now, cap)]
        watched = [(lid, h, watch) for lid, h in store.due_watch(self.conn, name, now, cap)]
        reserved = self.cfg.reserved_revisits
        due = revisits[:reserved] + first + watched + revisits[reserved:]
        for listing_id, horizon, table in due[:cap]:
            if deadline is not None and self.clock.now() >= deadline:
                break
            # A horizon may have been settled by a terminal state in the meantime.
            row = self.conn.execute(
                f"SELECT checked_at FROM {table} WHERE source=? AND listing_id=? AND horizon_h=?",
                (name, listing_id, horizon),
            ).fetchone()
            if row and row[0] is not None:
                continue
            self._visit(listing_id, horizon, report, table)

    # --- Loop -------------------------------------------------------------

    def run_cycle(self) -> CycleReport:
        """One cycle: page 1 of every niche, a first visit planned for each fresh listing (and every horizon for
        a sample), then the visits and missed photos due, within the cycle's time budget. A block ends the cycle."""
        report = CycleReport()
        self._first_request = True
        start = self.clock.now()
        try:
            fresh: list[tuple[str, Listing]] = []
            for niche in self.niches:
                fresh += [(niche.name, li) for li in self.collect_niche(niche, report)]
            now = int(self.clock.now())
            store.schedule_checks(self.conn, self.source.name, [li.id for _, li in fresh], now, (0,))
            tracked = pick_tracked(fresh, self.cfg.track_per_group)
            store.schedule_checks(
                self.conn, self.source.name, [li.id for li in tracked], now, self.cfg.liquidity_horizons_h
            )
            report.scheduled = len(tracked)
            self.run_checks(report, deadline=start + self.cfg.cycle_s * self.cfg.checks_budget_frac)
            self.backfill_photos(report, deadline=start + self.cfg.cycle_s * self.cfg.checks_budget_frac)
        except Blocked as e:
            log.error("blocked: %s", e)
            report.blocked = True
        report.backlog = store.backlog(self.conn, self.source.name, int(self.clock.now()))
        return report

    def run_forever(self, max_cycles: int | None = None, until: float | None = None) -> str | None:
        """Runs cycle after cycle. Returns the reason for an alert stop, None for a planned stop."""
        streaks = Streaks()
        cycles = 0
        while (max_cycles is None or cycles < max_cycles) and (until is None or self.clock.now() < until):
            start = self.clock.now()
            report = self.run_cycle()
            cycles += 1
            log.info("cycle %d: %s", cycles, report)
            if reason := self._stop_reason(report, streaks):
                log.error(reason)
                self.on_alert(reason)
                return reason
            self._adapt_pace(report, streaks)
            interval = min(self.cfg.cycle_s * 2**streaks.blocks, self.cfg.max_backoff_s)
            interval *= 1 + self.rng.uniform(-self.cfg.cycle_jitter, self.cfg.cycle_jitter)
            self.on_cycle_end(report, max(self.clock.now(), start + interval))
            if max_cycles is not None and cycles >= max_cycles:
                return None
            self.clock.sleep(max(0.0, start + interval - self.clock.now()))
        return None

    def _stop_reason(self, report: CycleReport, streaks: Streaks) -> str | None:
        """Counts this cycle in the streaks and says why the collector must stop, if it must."""
        # Silent failure (unusable 200 responses): better to stop noisily than to write wrong labels.
        if report.visit_anomaly(self.cfg.anomaly_min_visits, self.cfg.anomaly_share):
            return f"aberrant visits ({dict(report.visit_states)}): collector stopped so as not to corrupt the labels"
        if report.blocked:  # a blocked cycle says nothing about the niches
            streaks.blocks += 1
            streaks.failed = 0
            if streaks.blocks >= self.cfg.max_consecutive_blocks:
                return f"{streaks.blocks} blocks in a row: collector stopped"
            return None
        streaks.blocks = 0
        self._alert_failing_niches(report, streaks.niche)
        all_failed = bool(self.niches) and set(report.failed_niches) >= {n.name for n in self.niches}
        streaks.failed = streaks.failed + 1 if all_failed else 0
        if streaks.failed >= self.cfg.max_failed_cycles:
            return f"{streaks.failed} cycles in a row without any niche collected: collector stopped"
        return None

    def _alert_failing_niches(self, report: CycleReport, failing: dict[str, int]) -> None:
        """Alerts when a niche fails `niche_alert_cycles` cycles in a row, then every `niche_realert_cycles`."""
        for niche in self.niches:
            if niche.name not in report.failed_niches:
                failing[niche.name] = 0
                continue
            failing[niche.name] += 1
            beyond = failing[niche.name] - self.cfg.niche_alert_cycles
            if beyond >= 0 and beyond % self.cfg.niche_realert_cycles == 0:
                msg = f"niche {niche.name}: {failing[niche.name]} cycles in a row without listings"
                log.error(msg)
                self.on_alert(msg)

    def _adapt_pace(self, report: CycleReport, streaks: Streaks) -> None:
        """Slows the pages down twice as much after a block (up to `max_slowdown`); halves the slowdown after
        `clean_cycles_to_speed_up` cycles in a row without one."""
        if report.blocked:
            streaks.clean = 0
            self.slowdown = min(self.slowdown * 2, self.cfg.max_slowdown)
            log.warning("slowing down: delays between pages ×%g", self.slowdown)
            return
        streaks.clean += 1
        if self.slowdown > 1 and streaks.clean >= self.cfg.clean_cycles_to_speed_up:
            self.slowdown = max(1.0, self.slowdown / 2)
            streaks.clean = 0
            log.info("speeding up: delays between pages ×%g", self.slowdown)
