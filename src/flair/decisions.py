"""Stage 4 database: scored candidates, agent verdicts, human reviews.

Separate from the collector's database, which writes continuously: stage 4 only
reads it (read-only) and never writes to it.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS candidates (
    listing_id    INTEGER PRIMARY KEY,
    scored_at     INTEGER NOT NULL,
    first_seen_at INTEGER NOT NULL,
    brand         TEXT,
    title         TEXT NOT NULL,
    price         REAL NOT NULL,      -- €
    p50           REAL NOT NULL,      -- prix attendu (médiane prédite), €
    low           REAL NOT NULL,      -- borne basse calibrée de l'intervalle à 80 %, €
    deal_score    REAL NOT NULL,      -- ≥ 1 : moins cher que 90 % des vestes comparables
    sale_rank     REAL NOT NULL,      -- part des annonces de référence qui partent moins vite (0-1)
    priority      REAL NOT NULL,
    state         TEXT,               -- dernier état connu (active, sold, gone…)
    shortlisted   INTEGER NOT NULL,
    neighbours    TEXT NOT NULL,      -- JSON : voisins visuels {listing_id, price, sim}
    p_sold_7h     REAL,               -- P(vendue en moins de 7 h), modèle de survie
    p_sold_1d     REAL                -- P(vendue en moins d'un jour)
);
CREATE TABLE IF NOT EXISTS verdicts (
    listing_id INTEGER PRIMARY KEY,
    model      TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    seconds    REAL,
    verdict    TEXT NOT NULL,         -- JSON (agent.Checks + verdict calculé)
    error      TEXT
);
CREATE TABLE IF NOT EXISTS reviews (
    listing_id INTEGER PRIMARY KEY,
    created_at INTEGER NOT NULL,
    decision   TEXT NOT NULL,         -- valid | reject
    reason     TEXT,
    note       TEXT,
    agent      TEXT                   -- verdict de l'agent au moment de la revue (JSON), s'il y en avait un
);
"""
CANDIDATE_COLS = (
    "listing_id",
    "scored_at",
    "first_seen_at",
    "brand",
    "title",
    "price",
    "p50",
    "low",
    "deal_score",
    "sale_rank",
    "priority",
    "state",
    "shortlisted",
    "neighbours",
    "p_sold_7h",
    "p_sold_1d",
)
ADDED_COLS = ("p_sold_7h", "p_sold_1d")  # migrations: columns missing from older databases


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.executescript(SCHEMA)
    have = {r[1] for r in conn.execute("PRAGMA table_info(candidates)")}
    for col in ADDED_COLS:
        if col not in have:
            conn.execute(f"ALTER TABLE candidates ADD COLUMN {col} REAL")
    conn.row_factory = sqlite3.Row
    return conn


def save_candidates(conn: sqlite3.Connection, rows: list[dict[str, Any]]) -> None:
    """Replaces the scoring of the listings passed as argument; the shortlist is recomputed at each pass."""
    with conn:
        conn.execute("UPDATE candidates SET shortlisted = 0")
        conn.executemany(
            f"INSERT OR REPLACE INTO candidates ({', '.join(CANDIDATE_COLS)}) "
            f"VALUES ({', '.join('?' * len(CANDIDATE_COLS))})",
            [tuple(json.dumps(r[c]) if c == "neighbours" else r.get(c) for c in CANDIDATE_COLS) for r in rows],
        )


def shortlist(conn: sqlite3.Connection, reviewed: bool = False) -> list[sqlite3.Row]:
    """Candidates kept at the latest pass, by priority; without human review by default."""
    return conn.execute(
        f"""SELECT c.*, v.verdict AS agent, r.decision FROM candidates c
            LEFT JOIN verdicts v USING (listing_id) LEFT JOIN reviews r USING (listing_id)
            WHERE c.shortlisted = 1 {"" if reviewed else "AND r.decision IS NULL"}
            ORDER BY c.priority DESC"""
    ).fetchall()


def save_verdict(
    conn: sqlite3.Connection,
    listing_id: int,
    model: str,
    verdict: dict[str, Any] | None,
    seconds: float | None,
    error: str | None = None,
) -> None:
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO verdicts VALUES (?, ?, ?, ?, ?, ?)",
            (listing_id, model, int(time.time()), seconds, json.dumps(verdict, ensure_ascii=False), error),
        )


def verdict(conn: sqlite3.Connection, listing_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT verdict FROM verdicts WHERE listing_id = ? AND error IS NULL", (listing_id,)).fetchone()
    return json.loads(row[0]) if row else None


def save_review(
    conn: sqlite3.Connection, listing_id: int, decision: str, reason: str | None = None, note: str | None = None
) -> None:
    if decision not in ("valid", "reject"):
        raise ValueError(decision)
    agent = verdict(conn, listing_id)
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?, ?, ?)",
            (
                listing_id,
                int(time.time()),
                decision,
                reason,
                note,
                json.dumps(agent, ensure_ascii=False) if agent else None,
            ),
        )


def delete_review(conn: sqlite3.Connection, listing_id: int) -> bool:
    """Cancels a review (click too fast): the listing goes back to the queue. False if there was none."""
    with conn:
        return conn.execute("DELETE FROM reviews WHERE listing_id = ?", (listing_id,)).rowcount > 0
