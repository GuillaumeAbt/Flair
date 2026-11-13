"""Generic interface of a listing source.

The core of the project (storage, liquidity, extraction, price) depends only on this
module. The concrete implementation for a platform lives outside the public repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Listing:
    """Listing as seen on a results page.

    No seller identifier or profile: only `is_pro` is kept.
    """

    id: int
    title: str
    brand: str | None
    size: str | None
    condition: str | None
    price: Decimal
    total_price: Decimal | None
    currency: str
    favourites: int
    is_promoted: bool
    is_pro: bool
    photo_url: str | None
    url: str


class ItemState(StrEnum):
    ACTIVE = "active"
    RESERVED = "reserved"  # transaction in progress, not terminal
    SOLD = "sold"
    GONE = "gone"          # deleted / hidden (404, 410)
    UNKNOWN = "unknown"    # unexpected response, not to be interpreted

    @property
    def terminal(self) -> bool:
        return self in (ItemState.SOLD, ItemState.GONE)


@dataclass(frozen=True, slots=True)
class ItemDetails:
    """Content of the listing page entered by the seller (never their identity)."""

    description: str | None
    attributes: dict[str, str]   # structured fields: colour, material, size…
    age_s: int | None            # estimated age of the listing at the time of the visit
    photo_urls: tuple[str, ...]  # in display order, the main one first


@dataclass(frozen=True, slots=True)
class ItemCheck:
    state: ItemState
    detail: dict[str, object]  # raw signals, to reinterpret later
    details: ItemDetails | None = None


@dataclass(frozen=True, slots=True)
class Niche:
    name: str
    query: dict[str, object]  # source-specific parameters
    brands: frozenset[str] | None = None  # post-collection filter (casefold)


class Blocked(Exception):
    """The source refuses requests (403, 429, challenge). We slow down, we do not bypass."""


class Source(Protocol):
    name: str

    def fetch_listings(self, niche: Niche) -> list[Listing]:
        """First page of results, most recent first. Raises `Blocked`."""
        ...

    def check_item(self, listing_id: int) -> ItemCheck:
        """Current state of a listing (+ details if the page exposes them). Raises `Blocked`."""
        ...

    def fetch_photo(self, url: str) -> bytes:
        """Raises `Blocked`."""
        ...
