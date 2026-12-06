"""SQLite storage of collections and liquidity tracking.

Timestamps in epoch seconds UTC, prices in cents.
"""

import json
import sqlite3
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any

from flair.ingest.source import ItemCheck, Listing

SCHEMA = """
CREATE TABLE IF NOT EXISTS crawls (
    id          INTEGER PRIMARY KEY,
    source      TEXT NOT NULL,
    niche       TEXT NOT NULL,
    started_at  INTEGER NOT NULL,
    duration_ms INTEGER,
    n_items     INTEGER,
    n_new       INTEGER,
    error       TEXT
);

CREATE TABLE IF NOT EXISTS listings (
    source              TEXT NOT NULL,
    id                  INTEGER NOT NULL,
    niche               TEXT NOT NULL,
    title               TEXT NOT NULL,
    brand               TEXT,
    size                TEXT,
    condition           TEXT,
    currency            TEXT NOT NULL,
    photo_url           TEXT,
    url                 TEXT NOT NULL,
    is_pro              INTEGER NOT NULL,
    first_seen_at       INTEGER NOT NULL,
    first_seen_promoted INTEGER NOT NULL,
    -- true if the listing, not promoted, appeared after the niche's first crawl
    -- with an id above any already seen: first_seen_at is then a reliable bound
    -- on its publication time.
    fresh               INTEGER NOT NULL,
    last_seen_at        INTEGER NOT NULL,
    PRIMARY KEY (source, id)
);

CREATE TABLE IF NOT EXISTS sightings (
    source       TEXT NOT NULL,
    listing_id   INTEGER NOT NULL,
    crawl_id     INTEGER NOT NULL REFERENCES crawls(id),
    seen_at      INTEGER NOT NULL,
    position     INTEGER NOT NULL,
    price_cents  INTEGER NOT NULL,
    total_cents  INTEGER,
    favourites   INTEGER NOT NULL,
    is_promoted  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS sightings_listing ON sightings (source, listing_id);

CREATE TABLE IF NOT EXISTS liquidity_checks (
    source      TEXT NOT NULL,
    listing_id  INTEGER NOT NULL,
    horizon_h   INTEGER NOT NULL,
    due_at      INTEGER NOT NULL,
    checked_at  INTEGER,
    state       TEXT,
    detail      TEXT,  -- JSON of the source's raw signals
    PRIMARY KEY (source, listing_id, horizon_h)
);
CREATE INDEX IF NOT EXISTS liquidity_due ON liquidity_checks (checked_at, due_at);

-- Stage 4 candidates followed until they sell (checked by the market). Kept apart:
-- the liquidity sample is drawn regardless of price, and cut-price listings would bias it.
CREATE TABLE IF NOT EXISTS watch_checks (
    source      TEXT NOT NULL,
    listing_id  INTEGER NOT NULL,
    horizon_h   INTEGER NOT NULL,
    due_at      INTEGER NOT NULL,
    checked_at  INTEGER,
    state       TEXT,
    detail      TEXT,
    PRIMARY KEY (source, listing_id, horizon_h)
);

-- Content of the listing page, read at the first visit. Nothing about the seller.
CREATE TABLE IF NOT EXISTS item_details (
    source      TEXT NOT NULL,
    listing_id  INTEGER NOT NULL,
    fetched_at  INTEGER NOT NULL,
    state       TEXT NOT NULL,
    description TEXT,
    attributes  TEXT NOT NULL,  -- JSON {code: value}
    age_s       INTEGER,        -- age given by the page at fetched_at
    n_photos    INTEGER NOT NULL,
    PRIMARY KEY (source, listing_id)
);

CREATE TABLE IF NOT EXISTS item_photos (
    source      TEXT NOT NULL,
    listing_id  INTEGER NOT NULL,
    position    INTEGER NOT NULL,  -- 0 = main photo
    url         TEXT NOT NULL,
    path        TEXT,              -- relative to the images folder; NULL if not downloaded
    bytes       INTEGER,
    error       TEXT,
    PRIMARY KEY (source, listing_id, position)
);

CREATE TABLE IF NOT EXISTS photo_ocr (
    source      TEXT NOT NULL,
    listing_id  INTEGER NOT NULL,
    position    INTEGER NOT NULL,
    level       TEXT NOT NULL,     -- accurate | fast
    text        TEXT NOT NULL,     -- '' if nothing is readable
    ms          INTEGER NOT NULL,
    PRIMARY KEY (source, listing_id, position)
);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def _cents(amount: Decimal | None) -> int | None:
    return None if amount is None else int((amount * 100).to_integral_value())


def last_crawl_at(conn: sqlite3.Connection, source: str, niche: str) -> int | None:
    row = conn.execute(
        "SELECT max(started_at) FROM crawls WHERE source = ? AND niche = ? AND error IS NULL",
        (source, niche),
    ).fetchone()
    return row[0]


def max_seen_id(conn: sqlite3.Connection, source: str, niche: str) -> int | None:
    row = conn.execute(
        "SELECT max(id) FROM listings WHERE source = ? AND niche = ? AND first_seen_promoted = 0",
        (source, niche),
    ).fetchone()
    return row[0]


def record_crawl(
    conn: sqlite3.Connection,
    source: str,
    niche: str,
    listings: list[Listing],
    started_at: int,
    duration_ms: int,
    max_gap_s: int = 1800,
) -> tuple[list[Listing], list[Listing]]:
    """Records a successful collection. Returns (never seen, fresh).

    Fresh = never seen, not sponsored, id above anything the niche
    has already shown. An unknown listing that shows up at the bottom of the page (republished,
    reindexed) is new to us but of unknown age: not fresh.

    After a gap longer than `max_gap_s` (machine off, block), the page
    contains listings published during the gap: this pass is treated
    as a first pass, nothing is fresh.
    """
    last = last_crawl_at(conn, source, niche)
    watching = last is not None and started_at - last <= max_gap_s
    max_id = max_seen_id(conn, source, niche) or 0
    fresh_list: list[Listing] = []
    with conn:
        cur = conn.execute(
            "INSERT INTO crawls (source, niche, started_at, duration_ms, n_items) VALUES (?, ?, ?, ?, ?)",
            (source, niche, started_at, duration_ms, len(listings)),
        )
        crawl_id = cur.lastrowid
        new: list[Listing] = []
        for pos, li in enumerate(listings):
            fresh = watching and not li.is_promoted and li.id > max_id
            inserted = conn.execute(
                """INSERT INTO listings (source, id, niche, title, brand, size, condition, currency,
                       photo_url, url, is_pro, first_seen_at, first_seen_promoted, fresh, last_seen_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (source, id) DO NOTHING""",
                (
                    source,
                    li.id,
                    niche,
                    li.title,
                    li.brand,
                    li.size,
                    li.condition,
                    li.currency,
                    li.photo_url,
                    li.url,
                    li.is_pro,
                    started_at,
                    li.is_promoted,
                    fresh,
                    started_at,
                ),
            ).rowcount
            if inserted:
                new.append(li)
                if fresh:
                    fresh_list.append(li)
            else:
                conn.execute(
                    "UPDATE listings SET last_seen_at = ? WHERE source = ? AND id = ?",
                    (started_at, source, li.id),
                )
            conn.execute(
                """INSERT INTO sightings (source, listing_id, crawl_id, seen_at, position,
                       price_cents, total_cents, favourites, is_promoted)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    source,
                    li.id,
                    crawl_id,
                    started_at,
                    pos,
                    _cents(li.price),
                    _cents(li.total_price),
                    li.favourites,
                    li.is_promoted,
                ),
            )
        conn.execute("UPDATE crawls SET n_new = ? WHERE id = ?", (len(new), crawl_id))
    return new, fresh_list


def record_crawl_error(conn: sqlite3.Connection, source: str, niche: str, started_at: int, error: str) -> None:
    with conn:
        conn.execute(
            "INSERT INTO crawls (source, niche, started_at, error) VALUES (?, ?, ?, ?)",
            (source, niche, started_at, error),
        )


def schedule_checks(
    conn: sqlite3.Connection,
    source: str,
    listing_ids: Iterable[int],
    first_seen_at: int,
    horizons_h: Iterable[int],
) -> None:
    horizons = list(horizons_h)
    with conn:
        conn.executemany(
            """INSERT OR IGNORE INTO liquidity_checks (source, listing_id, horizon_h, due_at)
               VALUES (?, ?, ?, ?)""",
            [(source, lid, h, first_seen_at + h * 3600) for lid in listing_ids for h in horizons],
        )


def due_checks(conn: sqlite3.Connection, source: str, now: int, limit: int) -> list[tuple[int, int]]:
    """Due first visits (horizon 0), oldest first: a listing
    that leaves before being visited loses its description and photos."""
    return conn.execute(
        """SELECT listing_id, horizon_h FROM liquidity_checks
           WHERE source = ? AND checked_at IS NULL AND due_at <= ? AND horizon_h = 0
           ORDER BY due_at LIMIT ?""",
        (source, now, limit),
    ).fetchall()


def due_revisits(conn: sqlite3.Connection, source: str, now: int, limit: int) -> list[tuple[int, int]]:
    """Due revisits (horizon > 0), most recently due first: a
    revisit on time really measures the targeted horizon; old backlogs are
    caught up when capacity remains (at night)."""
    return conn.execute(
        """SELECT listing_id, horizon_h FROM liquidity_checks
           WHERE source = ? AND checked_at IS NULL AND due_at <= ? AND horizon_h > 0
           ORDER BY due_at DESC LIMIT ?""",
        (source, now, limit),
    ).fetchall()


CHECK_TABLES = ("liquidity_checks", "watch_checks")


def schedule_watch(
    conn: sqlite3.Connection, source: str, listing_ids: Iterable[int], horizons_h: Iterable[int]
) -> None:
    """Revisits of the candidates, counted from their first appearance; a listing already
    tracked for liquidity is not revisited twice."""
    ids, horizons = list(listing_ids), list(horizons_h)
    if not ids:
        return
    marks = ",".join("?" * len(ids))
    with conn:
        for h in horizons:
            conn.execute(
                f"""INSERT OR IGNORE INTO watch_checks (source, listing_id, horizon_h, due_at)
                    SELECT source, id, ?, first_seen_at + ? FROM listings
                    WHERE source = ? AND id IN ({marks}) AND id NOT IN (
                        SELECT listing_id FROM liquidity_checks WHERE source = ? AND horizon_h > 0)""",
                (h, h * 3600, source, *ids, source),
            )


def due_watch(conn: sqlite3.Connection, source: str, now: int, limit: int) -> list[tuple[int, int]]:
    return conn.execute(
        """SELECT listing_id, horizon_h FROM watch_checks
           WHERE source = ? AND checked_at IS NULL AND due_at <= ? ORDER BY due_at LIMIT ?""",
        (source, now, limit),
    ).fetchall()


def outcomes(conn: sqlite3.Connection, source: str, listing_ids: list[int]) -> dict[int, dict[str, Any]]:
    """Last known state of the listings, and for a sold one, the delay from its first appearance
    to the revisit that saw it sold (upper bound of the time to sell)."""
    if not listing_ids:
        return {}
    marks = ",".join("?" * len(listing_ids))
    out: dict[int, dict[str, Any]] = {}
    for table in CHECK_TABLES:
        for lid, state, checked, first in conn.execute(
            f"""SELECT c.listing_id, c.state, c.checked_at, l.first_seen_at FROM {table} c
                    JOIN listings l ON l.source = c.source AND l.id = c.listing_id
                    WHERE c.source = ? AND c.listing_id IN ({marks}) AND c.checked_at IS NOT NULL""",
            (source, *listing_ids),
        ):
            cur = out.get(lid)
            if state == "sold" and (cur is None or cur["state"] != "sold" or checked < cur["checked_at"]):
                out[lid] = {"state": state, "checked_at": checked, "sold_within_h": (checked - first) / 3600}
            elif cur is None or (cur["state"] != "sold" and checked > cur["checked_at"]):
                out[lid] = {"state": state, "checked_at": checked, "sold_within_h": None}
    return out


def record_check(
    conn: sqlite3.Connection,
    source: str,
    listing_id: int,
    horizon_h: int,
    check: ItemCheck,
    now: int,
    table: str = "liquidity_checks",
) -> None:
    """Records the state seen at one horizon; a terminal state (sold, gone) also settles the later horizons,
    without visiting again."""
    assert table in CHECK_TABLES
    detail = json.dumps(check.detail, sort_keys=True)
    with conn:
        conn.execute(
            f"""UPDATE {table} SET checked_at = ?, state = ?, detail = ?
               WHERE source = ? AND listing_id = ? AND horizon_h = ?""",
            (now, check.state.value, detail, source, listing_id, horizon_h),
        )
        if check.state.terminal:
            # Sold or deleted: the later horizons inherit the state, without a request.
            conn.execute(
                f"""UPDATE {table} SET checked_at = ?, state = ?, detail = ?
                   WHERE source = ? AND listing_id = ? AND horizon_h > ? AND checked_at IS NULL""",
                (now, check.state.value, detail, source, listing_id, horizon_h),
            )


def has_details(conn: sqlite3.Connection, source: str, listing_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM item_details WHERE source = ? AND listing_id = ?", (source, listing_id)
    ).fetchone()
    return row is not None


def record_details(conn: sqlite3.Connection, source: str, listing_id: int, check: ItemCheck, now: int) -> None:
    """Stores the content of the listing page (description, attributes, photo URLs) the first time it is seen;
    nothing about the seller."""
    d = check.details
    if d is None:
        return
    with conn:
        conn.execute(
            """INSERT OR IGNORE INTO item_details
                   (source, listing_id, fetched_at, state, description, attributes, age_s, n_photos)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                source,
                listing_id,
                now,
                check.state.value,
                d.description,
                json.dumps(d.attributes, ensure_ascii=False, sort_keys=True),
                d.age_s,
                len(d.photo_urls),
            ),
        )
        conn.executemany(
            "INSERT OR IGNORE INTO item_photos (source, listing_id, position, url) VALUES (?, ?, ?, ?)",
            [(source, listing_id, i, url) for i, url in enumerate(d.photo_urls)],
        )


def missing_photos(conn: sqlite3.Connection, source: str, limit: int) -> list[int]:
    """Visited listings with photos still to download (disk full at the time of the visit),
    most recent first: they are still useful to the models."""
    return [
        r[0]
        for r in conn.execute(
            """SELECT listing_id FROM item_photos WHERE source = ? AND path IS NULL AND error IS NULL
           GROUP BY listing_id ORDER BY listing_id DESC LIMIT ?""",
            (source, limit),
        )
    ]


def pending_photos(conn: sqlite3.Connection, source: str, listing_id: int) -> list[tuple[int, str]]:
    return conn.execute(
        """SELECT position, url FROM item_photos
           WHERE source = ? AND listing_id = ? AND path IS NULL AND error IS NULL ORDER BY position""",
        (source, listing_id),
    ).fetchall()


def record_photo(
    conn: sqlite3.Connection,
    source: str,
    listing_id: int,
    position: int,
    path: str | None,
    size: int | None,
    error: str | None = None,
) -> None:
    """Records the outcome of one photo download: its path and size, or the error."""
    with conn:
        conn.execute(
            """UPDATE item_photos SET path = ?, bytes = ?, error = ?
               WHERE source = ? AND listing_id = ? AND position = ?""",
            (path, size, error, source, listing_id, position),
        )


def backlog(conn: sqlite3.Connection, source: str, now: int) -> int:
    return conn.execute(
        "SELECT count(*) FROM liquidity_checks WHERE source = ? AND checked_at IS NULL AND due_at <= ?",
        (source, now),
    ).fetchone()[0]


def pending_ocr(conn: sqlite3.Connection, source: str, listing_ids: list[int]) -> list[tuple[int, int, str]]:
    """Downloaded photos not yet passed to OCR: (listing_id, position, path)."""
    marks = ",".join("?" * len(listing_ids))
    return conn.execute(
        f"""SELECT p.listing_id, p.position, p.path FROM item_photos p
            LEFT JOIN photo_ocr o USING (source, listing_id, position)
            WHERE p.source = ? AND p.listing_id IN ({marks}) AND p.path IS NOT NULL AND o.text IS NULL
            ORDER BY p.listing_id, p.position""",
        (source, *listing_ids),
    ).fetchall()


def record_ocr(
    conn: sqlite3.Connection, source: str, listing_id: int, position: int, level: str, text: str, ms: int
) -> None:
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO photo_ocr (source, listing_id, position, level, text, ms) VALUES (?, ?, ?, ?, ?, ?)",
            (source, listing_id, position, level, text, ms),
        )


def ocr_text(conn: sqlite3.Connection, source: str, listing_id: int) -> str:
    rows = conn.execute(
        "SELECT text FROM photo_ocr WHERE source = ? AND listing_id = ? AND text != '' ORDER BY position",
        (source, listing_id),
    ).fetchall()
    return " | ".join(r[0] for r in rows)


INFO_PHOTOS = 4  # photos shown on a listing sheet


def listing_info(conn: sqlite3.Connection, ids: list[int]) -> dict[int, dict[str, Any]]:
    """Listing sheet (collector database, read-only): link, condition, size, description, photos."""
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    info: dict[int, dict[str, Any]] = {
        lid: {"url": url, "title": title, "condition": cond, "size": size, "description": "", "photos": []}
        for lid, url, title, cond, size in conn.execute(
            f"SELECT id, url, title, condition, size FROM listings WHERE source = 'vinted' AND id IN ({marks})", ids
        )
    }
    for lid, desc in conn.execute(
        f"SELECT listing_id, description FROM item_details WHERE listing_id IN ({marks})", ids
    ):
        if lid in info:
            info[lid]["description"] = desc or ""
    for lid, path in conn.execute(
        f"SELECT listing_id, path FROM item_photos WHERE path IS NOT NULL "
        f"AND listing_id IN ({marks}) ORDER BY listing_id, position",
        ids,
    ):
        if lid in info and len(info[lid]["photos"]) < INFO_PHOTOS:
            info[lid]["photos"].append(path)
    return info
