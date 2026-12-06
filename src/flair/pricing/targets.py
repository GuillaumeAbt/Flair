"""What the market did with the listings: favourites at 1 h, sale speed, sold within a horizon."""

import sqlite3
from collections import defaultdict

FAV_AGE_H = 1  # beyond this, the listing leaves the "new" pages and is hardly sampled any more


def favourites_at(conn: sqlite3.Connection, hours: float = FAV_AGE_H) -> dict[int, int]:
    """Favourites of a listing `hours` h after its first appearance: last reading before that age,
    if it dates from at least 70% of that age. Promoted listings excluded (paid exposure)."""
    seen: dict[int, tuple[float, int]] = {}
    promoted: set[int] = set()
    for lid, age, fav, promo in conn.execute(
        "SELECT s.listing_id, (s.seen_at - l.first_seen_at) / 3600.0, s.favourites, "
        "s.is_promoted OR l.first_seen_promoted FROM sightings s "
        "JOIN listings l ON l.source = s.source AND l.id = s.listing_id WHERE s.source = 'vinted'"
    ):
        if promo:
            promoted.add(lid)
        if age <= hours and (lid not in seen or age > seen[lid][0]):
            seen[lid] = (age, fav)
    return {lid: fav for lid, (age, fav) in seen.items() if age >= 0.7 * hours and lid not in promoted}


# Sale speed: first revisit horizon at which the listing is sold (horizon 0: review ~30 min later;
# 2 h: only for listings tracked at that horizon).
SALE_SPEED = (
    (0, "sold < 30 min", "sold_30min"),
    (2, "sold < 3 h", "sold_3h"),
    (6, "sold < 7 h", "sold_7h"),
    (24, "sold < 1 day", "sold_1d"),
    (48, "sold < 2 days", "sold_2d"),
    (None, "unsold at 2 days", "unsold_2d"),
)


# A detected sale immediately fills the later horizons, whereas an unsold listing waits for its
# revisit: a listing is labelled only once the horizon has elapsed by this delay (late revisits included),
# otherwise recent listings lean towards "sold".
CHECK_LAG_H = 24


def _snapshot(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT max(checked_at) FROM liquidity_checks WHERE source = 'vinted'").fetchone()[0] or 0


def sale_speed(conn: sqlite3.Connection) -> dict[int, str]:
    """Slug of SALE_SPEED for each listing whose 48 h horizon has elapsed; listings gone without a sale signal are ignored."""
    mature = _snapshot(conn) - CHECK_LAG_H * 3600
    states: dict[int, dict[int, str]] = defaultdict(dict)
    due48: dict[int, int] = {}
    for lid, h, state, due in conn.execute(
        "SELECT listing_id, horizon_h, state, due_at FROM liquidity_checks "
        "WHERE source = 'vinted' AND checked_at IS NOT NULL"
    ):
        states[lid][h] = state
        if h == 48:
            due48[lid] = due
    out = {}
    for lid, s in states.items():
        if due48.get(lid, mature + 1) > mature:
            continue
        sold = next((slug for h, _, slug in SALE_SPEED[:-1] if s.get(h) in ("sold", "reserved")), None)
        if sold or s.get(48) == "active":
            out[lid] = sold or SALE_SPEED[-1][2]
    return out


def sold_within(
    conn: sqlite3.Connection,
    horizon_h: int,
    tables: tuple[str, ...] = ("liquidity_checks",),
    until: float | None = None,
) -> dict[int, bool]:
    """Listings revisited at the elapsed horizon: sold (or reserved), or still online.
    Listings gone without a sale signal are ignored. `liquidity_checks` is the random tracking sample;
    `watch_checks` holds the revisits of the shortlisted listings. `until` keeps only the revisits due and done before
    it, so that a published figure stays the same as the collection goes on."""
    mature = _snapshot(conn) - CHECK_LAG_H * 3600
    done = float("inf") if until is None else until
    if until is not None:
        mature = min(mature, until)
    return {
        lid: state in ("sold", "reserved")
        for table in tables
        for lid, state in conn.execute(
            f"SELECT listing_id, state FROM {table} WHERE source = 'vinted' AND horizon_h = ? "
            "AND state IN ('sold', 'reserved', 'active') AND due_at <= ? AND checked_at <= ?",
            (horizon_h, mature, done),
        )
    }
