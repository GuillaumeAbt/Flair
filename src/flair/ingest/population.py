"""The population of collected listings the models are built on: visited niche listings with photos."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field

GROUPS = ("carhartt", "barbour", "heritage", "premium_eu")  # niche groups kept


@dataclass
class Candidate:
    listing_id: int
    niche: str
    brand: str | None
    condition: str | None
    size: str | None
    title: str
    price_cents: int
    url: str
    first_seen_at: int
    description: str | None
    attributes: dict
    photos: list[str] = field(default_factory=list)
    state_at_visit: str = ""

    @property
    def group(self) -> str:
        return self.niche.split(":", 1)[0]


def load_population(conn: sqlite3.Connection, groups: set[str]) -> list[Candidate]:
    photos: dict[int, list[str]] = defaultdict(list)
    for lid, path in conn.execute(
        "SELECT listing_id, path FROM item_photos WHERE path IS NOT NULL ORDER BY listing_id, position"
    ):
        photos[lid].append(path)
    rows = conn.execute(
        """SELECT l.id, l.niche, l.brand, l.condition, l.size, l.title, s.price_cents, l.url,
                  l.first_seen_at, d.description, d.attributes, d.state
           FROM listings l
           JOIN item_details d ON d.listing_id = l.id AND d.source = l.source
           JOIN sightings s ON s.listing_id = l.id AND s.seen_at = l.first_seen_at
           WHERE d.state IN ('active', 'reserved')
           GROUP BY l.id"""
    ).fetchall()
    out = []
    for lid, niche, brand, cond, size, title, price, url, seen, desc, attrs, state in rows:
        if niche.split(":", 1)[0] not in groups or not photos.get(lid):
            continue
        out.append(
            Candidate(
                lid, niche, brand, cond, size, title, price, url, seen, desc, json.loads(attrs), photos[lid], state
            )
        )
    return out
