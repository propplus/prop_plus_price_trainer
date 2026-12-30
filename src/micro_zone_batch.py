"""Micro-Zone batch: H3 cells and price statistics per zone.

Samples are PropPlus listings and, when BOT_MGR_DB_URL_READONLY is set and
`--skip-posts` is not given, BotManager posts. Writes `properties.h3_res7/8/9`,
`public.micro_zones` and `public.micro_zone_stats` through
SUPABASE_DB_URL_SERVICE. Rules: PropPlus
`docs/epics/micro-zone/design-rev3.1.md` §1.1, §3.3, §3.5 and `spec.md` Decisions.

    uv run python -m src.micro_zone_batch --window-months 6 --shrinkage-k 15 --post-weight 0.7

Exit status: 0 done; 1 an error or a refusal (see the log); 2 bad arguments;
3 (`EXIT_OLD_ROWS_KEPT`) the new stats are committed, but the 50% guard kept rows
of some pair that should have been deleted, so the month mixes new and old rows.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from itertools import groupby
from operator import itemgetter
from typing import Any

import h3
import numpy as np
import pandas as pd
import psycopg

from . import botmgr_posts_loader, micro_zone_lock
from .micro_zone_sample import BANGKOK, Listing, effective_size, local_date, weighted_median
from .micro_zone_stats_writer import STAT_COLUMNS, check_post_loss, write_stats

log = logging.getLogger("micro_zone_batch")

# One geographic tree, finest level first. Each property type computes (and
# borrows through) only its own levels.
LEVELS = ("project", "h3_9", "h3_8", "h3_7", "subdistrict", "district", "province")
ADMIN_LEVELS = LEVELS[4:]
TYPE_LEVELS = {
    1: {"project", "h3_9", "h3_8", *ADMIN_LEVELS},  # condo
    2: {"h3_8", "h3_7", *ADMIN_LEVELS},  # house
    3: {"h3_7", *ADMIN_LEVELS},  # land
}
LIST_TO_CLOSE_RATIO = {1: 0.93, 2: 0.90, 3: 0.85}

# Layer 1 sanity bounds (inclusive); transaction type 1 = sale, 2 = rent.
PRICE_BOUNDS = {1: (100_000, 500_000_000), 2: (1_500, 1_000_000)}
AREA_BOUNDS = {1: (15, 1_000), 2: (30, 5_000), 3: (20, 1_600_000)}
SALE_PPSM_BOUNDS = {1: (10_000, 1_000_000), 2: (5_000, 500_000), 3: (100, 2_000_000)}
RENT_PPSM_BOUNDS = (30, 5_000)

N_MIN = 3.0
POST_WEIGHT = 0.7  # a listing weighs 1.0
# Under 20 samples a 5% tail is less than one row, so there is nothing to trim.
TRIM_MIN_SAMPLES = 20
# The stats are committed, but the month still holds rows from an earlier run.
EXIT_OLD_ROWS_KEPT = 3


def within_bounds(x: Listing) -> bool:
    if not x.area_sqm:
        return False
    checks = (
        (x.price, PRICE_BOUNDS[x.transaction_type_id]),
        (x.area_sqm, AREA_BOUNDS[x.property_type_id]),
        (
            x.ppsm,
            SALE_PPSM_BOUNDS[x.property_type_id]
            if x.transaction_type_id == 1
            else RENT_PPSM_BOUNDS,
        ),
    )
    return all(lo <= value <= hi for value, (lo, hi) in checks)


def shrink(n: float, raw: float | None, parent: float | None, k: float) -> tuple[float, float | None]:
    """(weight, estimate). Estimate None means the zone gets no row."""
    if n < N_MIN:
        return 0.0, parent
    weight = n / (n + k)
    return weight, raw if parent is None else weight * raw + (1 - weight) * parent


def has_new_sample(last_sample_at: datetime | None, as_of: date) -> bool:
    return last_sample_at is not None and (as_of - local_date(last_sample_at)).days <= 90


def quality_grade(n: float, mad: float | None, raw: float | None, has_new_sample: bool) -> str:
    if n < N_MIN:
        return "D"
    spread = mad / raw
    if has_new_sample and n >= 30 and spread <= 0.15:
        return "A"
    if has_new_sample and n >= 15 and spread <= 0.25:
        return "B"
    return "C"


def momentum(
    recent: list[float],
    previous: list[float],
    price_cut_rate: float | None,
    recent_weights: list[float] | None = None,  # None = every sample weighs 1
    previous_weights: list[float] | None = None,
) -> str:
    recent_weights = recent_weights or [1.0] * len(recent)
    previous_weights = previous_weights or [1.0] * len(previous)
    recent_n, previous_n = effective_size(recent_weights), effective_size(previous_weights)
    if recent_n < N_MIN or previous_n < N_MIN:
        return "insufficient"
    # Whole satang, so that exactly -3% and +3% are not lost to float error.
    now = round(weighted_median(recent, recent_weights) * 100)
    before = round(weighted_median(previous, previous_weights) * 100)
    if now * 100 <= before * 97:
        return "down"
    if now * 100 >= before * 103:
        confirmed = (
            recent_n >= 10
            and previous_n >= 10
            and price_cut_rate is not None
            and price_cut_rate <= 0.20
        )
        return "confirmed_up" if confirmed else "early_up"
    return "stable"


def lifecycle(listings: list[Listing], as_of: date) -> tuple[float | None, float | None, float | None]:
    """(median days on market, price cut rate, 30-day absorption rate)."""
    if not listings:
        return None, None, None
    dom = float(np.median([((x.closed or as_of) - x.first_listed).days for x in listings]))
    price_cut_rate = sum(x.price_cut for x in listings) / len(listings)
    month_ago = as_of - timedelta(days=30)
    on_market = [x for x in listings if x.closed is None or x.closed >= month_ago]
    absorption = (
        sum(x.closed is not None for x in on_market) / len(on_market) if on_market else None
    )
    return dom, price_cut_rate, absorption


def months_before(day: date, months: int) -> date:
    return (pd.Timestamp(day) - pd.DateOffset(months=months)).date()


def zone_keys(x: Listing) -> dict[str, Any]:
    """level -> code of every zone this listing sits in, finest first."""
    codes = (
        x.project_id if x.property_type_id == 1 else None,
        h3.latlng_to_cell(x.lat, x.lng, 9),
        h3.latlng_to_cell(x.lat, x.lng, 8),
        h3.latlng_to_cell(x.lat, x.lng, 7),
        x.subdistrict_code,
        x.district_code,
        x.province_code,
    )
    return {level: code for level, code in zip(LEVELS, codes) if code is not None}


def _majority(values: list[tuple]) -> tuple:
    counts = Counter(values)
    return max(sorted(counts, key=repr), key=counts.__getitem__)


def build_zones(listings: list[Listing]) -> dict[str, dict[str, Any]]:
    """zone_id -> `micro_zones` upsert parameters for every zone holding a listing."""
    members: dict[tuple[str, Any], list[tuple[Listing, dict[str, Any]]]] = defaultdict(list)
    for x in listings:
        keys = zone_keys(x)
        for level, code in keys.items():
            members[level, code].append((x, keys))

    zones = {}
    for (level, code), found in members.items():
        # Parent = the finest coarser level any member has, then the most common one.
        parents = []
        for _, keys in found:
            above = next((lv for lv in LEVELS[LEVELS.index(level) + 1:] if lv in keys), None)
            if above:
                parents.append((LEVELS.index(above), f"{above}:{keys[above]}"))
        finest = min((rank for rank, _ in parents), default=None)
        sub, district, province = _majority(
            [(x.subdistrict_code, x.district_code, x.province_code) for x, _ in found]
        )
        is_cell = level.startswith("h3_")
        lat = lng = None
        if level == "project":
            lat = math.fsum(x.lat for x, _ in found) / len(found)
            lng = math.fsum(x.lng for x, _ in found) / len(found)
        elif is_cell:
            lat, lng = h3.cell_to_latlng(code)
        zones[f"{level}:{code}"] = {
            "zone_id": f"{level}:{code}",
            "zone_level": level,
            "parent_zone_id": _majority([p for r, p in parents if r == finest]) if parents else None,
            "code": code,
            "h3_resolution": int(level[-1]) if is_cell else None,
            "province_code": province,
            "district_code": None if level == "province" else district,
            "subdistrict_code": None if level in ("district", "province") else sub,
            "project_id": code if level == "project" else None,
            "center_lat": lat,
            "center_lng": lng,
            "wkt": _cell_wkt(code) if is_cell else None,
        }
    return zones


def _cell_wkt(cell: str) -> str:
    ring = [f"{lng} {lat}" for lat, lng in h3.cell_to_boundary(cell)]
    return f"POLYGON(({', '.join(ring + ring[:1])}))"


def _nearest_ancestor(zones: dict, zone_id: str, key_tail: tuple, found: dict) -> Any:
    while (zone_id := zones[zone_id]["parent_zone_id"]) is not None:
        if (zone_id, *key_tail) in found:
            return found[(zone_id, *key_tail)]
    return None


def _money(value: float | None) -> float | None:
    return None if value is None else round(float(value), 2)


def _ratio(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)


def compute(
    listings: list[Listing],
    as_of: date,
    *,
    posts: list[Listing] | None = None,
    post_weight: float = POST_WEIGHT,
    window_months: int = 6,
    shrinkage_k: float = 15.0,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Zones and `micro_zone_stats` rows for the month of `as_of`.

    `posts` must already be free of copies of `listings`.
    """
    since = months_before(as_of, window_months)
    priced = [x for x in listings + (posts or []) if within_bounds(x)]
    zones = build_zones(priced)

    def weigh(found: list[Listing]) -> list[float]:
        return [post_weight if x.from_post else 1.0 for x in found]

    samples: dict[tuple, list[Listing]] = defaultdict(list)  # newly listed: prices
    on_market: dict[tuple, list[Listing]] = defaultdict(list)  # lifecycle signals
    for x in priced:
        for level, code in zone_keys(x).items():
            if level not in TYPE_LEVELS[x.property_type_id]:
                continue
            key = (f"{level}:{code}", x.property_type_id, x.transaction_type_id)
            if since <= x.first_listed <= as_of:
                samples[key].append(x)
            # DOM, absorption and price cuts come from PropPlus listings alone.
            if x.from_post:
                continue
            if x.first_listed <= as_of and (x.closed is None or x.closed >= since):
                on_market[key].append(x)

    recent_from = months_before(as_of, 3)
    previous_from = months_before(as_of, 6)
    estimates: dict[tuple, float] = {}
    rows = []
    # Coarsest first: a child borrows from its parent's finished estimate.
    for key in sorted(samples, key=lambda k: (-LEVELS.index(zones[k[0]]["zone_level"]), k)):
        zone_id, property_type_id, transaction_type_id = key
        found = samples[key]
        reference = _nearest_ancestor(zones, zone_id, key[1:], samples) or found
        if len(reference) >= TRIM_MIN_SAMPLES:
            low, high = np.percentile([x.ppsm for x in reference], [5, 95])
            found = [x for x in found if low <= x.ppsm <= high]

        weights = weigh(found)
        n = effective_size(weights)
        prices = np.array([x.ppsm for x in found])
        raw = mad = p10 = p25 = p75 = p90 = None
        if n >= N_MIN:
            median = weighted_median(prices, weights)
            raw = _money(median)
            mad = _money(weighted_median(np.abs(prices - median), weights))
            p10, p25, p75, p90 = (_money(v) for v in np.percentile(prices, [10, 25, 75, 90]))
        parent_estimate = _nearest_ancestor(zones, zone_id, key[1:], estimates)
        weight, estimate = shrink(n, raw, parent_estimate, shrinkage_k)
        if estimate is None:
            continue
        estimates[key] = estimate

        dom, price_cut_rate, absorption = lifecycle(on_market[key], as_of)
        ratio = LIST_TO_CLOSE_RATIO[property_type_id]
        last_sample_at = max((x.first_listed_at for x in found), default=None)
        from_posts = sum(x.from_post for x in found)
        recent = [x for x in found if x.first_listed >= recent_from]
        previous = [x for x in found if previous_from <= x.first_listed < recent_from]
        values = (
            zone_id, property_type_id, transaction_type_id, as_of.replace(day=1),
            raw, _money(estimate), mad,
            p10, p25, p75, p90,
            len(found), len(found) - from_posts, from_posts, n,
            _ratio(weight), shrinkage_k, ratio, "default",
            _money(estimate * ratio), _money(dom), _ratio(price_cut_rate), _ratio(absorption),
            quality_grade(n, mad, raw, has_new_sample(last_sample_at, as_of)),
            momentum(
                [x.ppsm for x in recent], [x.ppsm for x in previous], price_cut_rate,
                weigh(recent), weigh(previous),
            ),
            last_sample_at,
        )
        rows.append(dict(zip(STAT_COLUMNS, values)))
    return zones, rows


# -----------------------------------------------------------------------------
# Database
# -----------------------------------------------------------------------------

_BACKFILL_SELECT = """
    SELECT id, extensions.ST_Y(location_geom), extensions.ST_X(location_geom)
      FROM public.properties
     WHERE id > %s AND location_geom IS NOT NULL AND h3_res9 IS NULL
     ORDER BY id LIMIT %s
"""
_BACKFILL_UPDATE = """
    UPDATE public.properties SET h3_res7 = %s, h3_res8 = %s, h3_res9 = %s WHERE id = %s
"""


def backfill_h3(conn: Any, batch_size: int = 500) -> int:
    """Fill missing H3 cells by keyset, committing per batch to keep locks short."""
    last_id: Any = "00000000-0000-0000-0000-000000000000"
    total = 0
    while True:
        with conn.cursor() as cur:
            cur.execute(_BACKFILL_SELECT, (last_id, batch_size))
            batch = cur.fetchall()
            if not batch:
                break
            updates = [
                (*(h3.latlng_to_cell(lat, lng, res) for res in (7, 8, 9)), property_id)
                for property_id, lat, lng in batch
                if lat is not None and lng is not None
            ]
            if updates:
                cur.executemany(_BACKFILL_UPDATE, updates)
        conn.commit()
        total += len(updates)
        last_id = batch[-1][0]
    conn.commit()
    return total


_LISTINGS_SELECT = """
    SELECT p.property_type_id, l.transaction_type_id, l.price,
           public.fn_effective_area_sqm(p.id, p.property_type_id),
           l.status, l.first_listed_at, l.closed_at,
           EXISTS (SELECT 1 FROM public.listing_price_history h
                    WHERE h.listing_id = l.id AND h.new_price < h.old_price
                      AND h.changed_at >= %(since)s),
           p.project_id,
           extensions.ST_Y(p.location_geom), extensions.ST_X(p.location_geom),
           COALESCE(s.code, p.subdistrict_code),
           COALESCE(s.district_code, p.district_code),
           COALESCE(s.province_code, p.province_code)
      FROM public.listings l
      JOIN public.properties p ON p.id = l.property_id
      LEFT JOIN LATERAL (
           SELECT code, district_code, province_code FROM public.th_subdistricts
            WHERE extensions.ST_Covers(boundary, p.location_geom)
            ORDER BY code LIMIT 1
           ) s ON TRUE
     WHERE p.location_geom IS NOT NULL AND NOT extensions.ST_IsEmpty(p.location_geom)
       AND p.property_type_id IN (1, 2, 3) AND l.transaction_type_id IN (1, 2)
       AND l.status IN ('active', 'closed')
       AND l.first_listed_at < %(until)s
       AND (l.status = 'active' OR l.closed_at >= %(since)s OR l.first_listed_at >= %(since)s)
"""


def to_listing(row: tuple) -> Listing:
    (property_type_id, transaction_type_id, price, area, status, first_listed_at, closed_at,
     price_cut, project_id, lat, lng, sub, district, province) = row
    closed = None
    if status == "closed":
        # A closed row without a date cannot be placed in time: treat it as long gone.
        closed = local_date(closed_at) if closed_at else date.min
    return Listing(
        property_type_id, transaction_type_id, float(price),
        None if area is None else float(area),
        first_listed_at, closed, price_cut, lat, lng,
        None if project_id is None else str(project_id), sub, district, province,
    )


def sample_window(as_of: date, window_months: int) -> tuple[datetime, datetime]:
    """[start, end) of the run's window, at Bangkok midnights."""
    def midnight(day: date) -> datetime:
        return datetime.combine(day, time(), BANGKOK)

    return midnight(months_before(as_of, window_months)), midnight(as_of + timedelta(days=1))


def load_listings(conn: Any, as_of: date, window_months: int) -> list[Listing]:
    since, until = sample_window(as_of, window_months)
    with conn.cursor() as cur:
        cur.execute(_LISTINGS_SELECT, {"since": since, "until": until})
        return [to_listing(row) for row in cur.fetchall()]


_ZONE_UPSERT = """
    INSERT INTO public.micro_zones
        (zone_id, zone_level, parent_zone_id, h3_resolution, province_code, district_code,
         subdistrict_code, project_id, display_name, center_lat, center_lng, boundary_geom)
    SELECT %(zone_id)s::text, %(zone_level)s::text, %(parent_zone_id)s::text,
           %(h3_resolution)s::smallint, %(province_code)s::int, %(district_code)s::int,
           %(subdistrict_code)s::int, %(project_id)s::uuid, {source}
    ON CONFLICT (zone_id) DO UPDATE SET
        parent_zone_id = EXCLUDED.parent_zone_id,
        province_code = EXCLUDED.province_code,
        district_code = EXCLUDED.district_code,
        subdistrict_code = EXCLUDED.subdistrict_code,
        display_name = EXCLUDED.display_name,
        center_lat = EXCLUDED.center_lat,
        center_lng = EXCLUDED.center_lng,
        boundary_geom = EXCLUDED.boundary_geom,
        updated_at = NOW()
"""
_H3_SOURCE = """
    COALESCE(
        (SELECT name_th FROM public.th_subdistricts WHERE code = %(subdistrict_code)s::int),
        (SELECT name_th FROM public.th_districts WHERE code = %(district_code)s::int),
        (SELECT name_th FROM public.th_provinces WHERE code = %(province_code)s::int),
        %(code)s::text),
    %(center_lat)s::double precision, %(center_lng)s::double precision,
    extensions.ST_Multi(extensions.ST_GeomFromText(%(wkt)s::text, 4326))
"""
_ZONE_SOURCES = {
    "project": """
        project_name, %(center_lat)s::double precision, %(center_lng)s::double precision,
        NULL::extensions.geometry
        FROM public.property_projects WHERE id = %(code)s::uuid
    """,
    **{level: _H3_SOURCE for level in ("h3_9", "h3_8", "h3_7")},
    **{
        level: f"name_th, lat, lng, boundary FROM public.th_{level}s WHERE code = %(code)s::int"
        for level in ADMIN_LEVELS
    },
}


def write_zones(conn: Any, zones: dict[str, dict[str, Any]]) -> None:
    # Coarsest first: parent_zone_id is a foreign key.
    ordered = sorted(zones.values(), key=lambda z: (-LEVELS.index(z["zone_level"]), z["zone_id"]))
    with conn.cursor() as cur:
        # One executemany per level: thousands of zones, few round trips.
        for level, group in groupby(ordered, key=itemgetter("zone_level")):
            cur.executemany(_ZONE_UPSERT.format(source=_ZONE_SOURCES[level]), list(group))


def run_batch(
    conn: Any,
    as_of: date,
    *,
    window_months: int = 6,
    shrinkage_k: float = 15.0,
    batch_size: int = 500,
    bot_mgr_url: str | None = None,  # None = posts are not read
    post_weight: float = POST_WEIGHT,
    force_delete: bool = False,
) -> bool:
    """Returns True if old rows of the month were kept beside the new ones."""
    with micro_zone_lock.run_lock(conn):
        # All of BotManager is read, and its access checked, before PropPlus is written.
        posts = None
        if bot_mgr_url:
            window = sample_window(as_of, window_months)
            posts = botmgr_posts_loader.read_posts(bot_mgr_url, *window)
        listings = load_listings(conn, as_of, window_months)
        kept = []
        if posts is not None:
            kept = botmgr_posts_loader.drop_duplicates(posts, listings)
            log.info("%d posts read, %d left after duplicates", len(posts), len(kept))
            kept = botmgr_posts_loader.locate(conn, kept)
        zones, rows = compute(
            listings, as_of, posts=kept, post_weight=post_weight,
            window_months=window_months, shrinkage_k=shrinkage_k,
        )
        stat_month = as_of.replace(day=1)
        if not rows:
            log.warning("0 stat rows computed for %s from %d listings and %d posts",
                        stat_month, len(listings), len(kept))
        if posts is not None:
            check_post_loss(conn, rows, stat_month, force_delete=force_delete)
        # The first write of the run, so that a refusal above leaves nothing behind.
        # `compute` takes its cells from the coordinates, not from these columns.
        log.info("h3 backfill: %d properties", backfill_h3(conn, batch_size))
        micro_zone_lock.assert_held(conn)
        write_zones(conn, zones)
        kept_old = write_stats(conn, rows, stat_month,
                               read_posts=posts is not None, force_delete=force_delete)
        conn.commit()
    log.info("%d listings -> %d zones, %d stat rows", len(listings), len(zones), len(rows))
    return kept_old


def main(argv: list[str] | None = None) -> None:
    def positive(text: str) -> int:
        value = int(text)
        if value <= 0:
            raise argparse.ArgumentTypeError("must be a positive integer")
        return value

    def weight(text: str) -> float:
        value = float(text)
        if not 0 < value < math.inf:
            raise argparse.ArgumentTypeError("must be a positive number")
        return value

    parser = argparse.ArgumentParser(description="PropPlus Micro-Zone batch")
    parser.add_argument("--window-months", type=positive, default=6)
    parser.add_argument("--shrinkage-k", type=float, default=15.0)
    parser.add_argument("--backfill-batch-size", type=positive, default=500)
    parser.add_argument("--post-weight", type=weight, default=POST_WEIGHT)
    parser.add_argument("--skip-posts", action="store_true",
                        help="use PropPlus listings only; BotManager is not contacted")
    parser.add_argument("--force-delete", action="store_true",
                        help="delete stale rows even when a type has under half its stored "
                             "rows, and replace a month built with posts by one without any")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    url = os.environ.get("SUPABASE_DB_URL_SERVICE")
    if not url:
        raise RuntimeError("missing required env var: SUPABASE_DB_URL_SERVICE")
    bot_mgr_url = None if args.skip_posts else os.environ.get("BOT_MGR_DB_URL_READONLY") or None
    if not bot_mgr_url:
        log.info("BotManager posts are not read in this run")
    # No server-side prepared statements: they break on a transaction pooler.
    with psycopg.connect(url, prepare_threshold=None) as conn:
        kept_old = run_batch(
            conn,
            datetime.now(BANGKOK).date(),
            window_months=args.window_months,
            shrinkage_k=args.shrinkage_k,
            batch_size=args.backfill_batch_size,
            bot_mgr_url=bot_mgr_url,
            post_weight=args.post_weight,
            force_delete=args.force_delete,
        )
    if kept_old:
        log.warning("exit status %d: this month's stats mix new and old rows", EXIT_OLD_ROWS_KEPT)
        raise SystemExit(EXIT_OLD_ROWS_KEPT)


if __name__ == "__main__":
    main()
