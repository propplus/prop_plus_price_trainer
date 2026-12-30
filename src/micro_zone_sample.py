"""One price sample of the Micro-Zone batch, and how samples are weighted."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np

BANGKOK = ZoneInfo("Asia/Bangkok")


def local_date(value: datetime) -> date:
    return value.astimezone(BANGKOK).date()


@dataclass(frozen=True)
class Listing:
    """A PropPlus listing, or a BotManager post when `from_post`."""

    property_type_id: int
    transaction_type_id: int
    price: float
    area_sqm: float | None
    first_listed_at: datetime  # timezone-aware; `posted_at` for a post
    closed: date | None  # None = still on the market
    price_cut: bool
    lat: float
    lng: float
    project_id: str | None
    subdistrict_code: int | None
    district_code: int | None
    province_code: int | None
    from_post: bool = False

    @property
    def first_listed(self) -> date:
        return local_date(self.first_listed_at)

    @property
    def ppsm(self) -> float:
        return self.price / self.area_sqm


def effective_size(weights: Sequence[float]) -> float:
    """Sum of weights, cut to the 2 decimals `effective_sample_size` stores.

    This one value decides whether a row gets a price range and is what the
    lookup RPC orders overlapping zones by. Left to the column to round, 2.996
    (no range) would be stored as 3.00 and tie a row that has one.
    """
    # The inner round keeps float error from cutting 4.1 down to 4.09.
    return math.floor(round(math.fsum(weights) * 100, 4)) / 100


def weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    """Median by weight. With equal weights this is `np.median`."""
    order = np.argsort(values, kind="stable")
    ordered = np.asarray(values, dtype=float)[order]
    upto = np.cumsum(np.asarray(weights, dtype=float)[order])
    half, slack = upto[-1] / 2, upto[-1] * 1e-9
    low = ordered[np.searchsorted(upto, half - slack, side="left")]
    high = ordered[np.searchsorted(upto, half + slack, side="right")]
    return float((low + high) / 2)
