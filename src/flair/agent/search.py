"""Search the collected listings with the filters a person would set on the site: brand, words, size, maximum price.

This is the baseline `flair find` is measured against, and the agent's first tool. Every word must appear in the
title or the description, ignoring case, accents and hyphens ("MA-1" finds "ma1"); the brand is matched on the
declared brand; the price is the last one seen. Results come newest first, or cheapest first.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime

from flair.extract.rules import brand_key
from flair.text import normalize


@dataclass(frozen=True)
class Filters:
    brand: str | None = None
    text: str = ""
    sizes: tuple[str, ...] = ()
    max_price: float | None = None
    sort: str = "recent"  # "recent" or "price" ("deal" too in the find agent's catalogue, which knows the scores)

    @classmethod
    def from_dict(cls, d: dict) -> Filters:
        return cls(
            brand=d.get("brand"),
            text=d.get("text", ""),
            sizes=tuple(d.get("sizes", ())),
            max_price=d.get("max_price"),
            sort=d.get("sort", "recent"),
        )


@dataclass(frozen=True)
class Hit:
    listing_id: int
    title: str
    brand: str | None
    size: str | None
    price: float
    first_seen_at: int
    description: str = field(default="", repr=False)


def window_bounds(window: tuple[str, str] | list[str] | None) -> tuple[float, float]:
    """First-seen bounds (local dates, end excluded); no window means every listing."""
    if not window:
        return float("-inf"), float("inf")
    start, end = window
    return datetime.fromisoformat(start).timestamp(), datetime.fromisoformat(end).timestamp()


def _squash(text: str) -> str:
    return normalize(text).replace("-", "")


def matches(hit: Hit, filters: Filters) -> bool:
    if filters.brand and brand_key(hit.brand) != brand_key(filters.brand):
        if normalize(filters.brand) not in normalize(hit.brand or ""):
            return False
    haystack = _squash(f"{hit.title} {hit.description}")
    return all(_squash(word) in haystack for word in filters.text.split())


def candidates(conn: sqlite3.Connection, filters: Filters, window: tuple[str, str] | list[str] | None) -> list[Hit]:
    """Listings of the window that pass the size and price filters, with their last seen price."""
    start, end = window_bounds(window)
    sql = """SELECT l.id, l.title, l.brand, l.size, l.first_seen_at, COALESCE(d.description, ''),
                    (SELECT s.price_cents FROM sightings s WHERE s.source = l.source AND s.listing_id = l.id
                     ORDER BY s.seen_at DESC LIMIT 1) / 100.0
             FROM listings l LEFT JOIN item_details d ON d.source = l.source AND d.listing_id = l.id
             WHERE l.source = 'vinted' AND l.first_seen_at >= ? AND l.first_seen_at < ?"""
    params: list = [start, end]
    if filters.sizes:
        sql += f" AND l.size IN ({','.join('?' * len(filters.sizes))})"
        params += list(filters.sizes)
    hits = []
    for lid, title, brand, size, seen, desc, price in conn.execute(sql, params):
        if price is None or (filters.max_price is not None and price > filters.max_price):
            continue
        hits.append(Hit(lid, title, brand, size, price, seen, desc))
    return hits


def search(
    conn: sqlite3.Connection, filters: Filters, window: tuple[str, str] | list[str] | None = None, limit: int = 5
) -> list[Hit]:
    hits = [h for h in candidates(conn, filters, window) if matches(h, filters)]
    if filters.sort == "price":
        hits.sort(key=lambda h: (h.price, -h.first_seen_at))
    else:
        hits.sort(key=lambda h: -h.first_seen_at)
    return hits[:limit]
