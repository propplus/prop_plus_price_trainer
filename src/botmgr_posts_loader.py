"""BotManager posts as price samples for the Micro-Zone batch.

Reads `posts` and `post_propplus_matches` through BOT_MGR_DB_URL_READONLY in a
read-only session, and drops the posts that repeat a PropPlus listing. Rules:
PropPlus `docs/epics/micro-zone/design-rev3.1.md` §3.2 B and §3.3.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from typing import Any

import h3
import psycopg

from .micro_zone_sample import Listing

log = logging.getLogger("micro_zone_batch")

READER_ROLE = "propplus_micro_zone_reader"
POLICY = "micro_zone_reader_select"
TABLES = ("posts", "post_propplus_matches", "post_price_history")
PROPERTY_TYPES = {"condo": 1, "house": 2, "townhouse": 2, "land": 3}  # 'other' is skipped
TRANSACTION_TYPES = {"selling": 1, "renting": 2}
# A post with no match result repeats a listing when it is within all of these.
MAX_DIFF_PERCENT = 5
MAX_DAYS_APART = 30

_POSTS_SELECT = """
    SELECT p.property_type, p.post_category, p.extracted_price,
           CASE WHEN p.area_sqm > 0 THEN p.area_sqm ELSE p.land_size_rai * 1600 END,
           p.posted_at AS posted_at, p.latitude, p.longitude, m.match_status
      FROM public.posts p
      LEFT JOIN public.post_propplus_matches m ON m.post_id = p.id
     WHERE p.post_status = 'active' AND p.extraction_status = 'completed'
       AND p.post_category IN ('selling', 'renting') AND p.extracted_price > 0
       AND (p.area_sqm > 0 OR p.land_size_rai > 0)
       AND p.latitude IS NOT NULL AND p.longitude IS NOT NULL
       AND p.posted_at >= %(since)s AND p.posted_at < %(until)s
"""


def _check_access(cur: Any) -> None:
    """Fail unless the reader role can really read all three tables.

    Without its own policy RLS returns no rows and no error, so the privilege
    alone proves nothing.
    """
    missing = []
    for table in TABLES:
        cur.execute("SELECT has_table_privilege(current_user, %s, 'SELECT')", (f"public.{table}",))
        if not cur.fetchone()[0]:
            missing.append(f"SELECT privilege on public.{table}")
    cur.execute(
        "SELECT tablename, policyname, roles::text[], cmd FROM pg_policies "
        "WHERE schemaname = 'public'"
    )
    covered = {
        table
        for table, policy, roles, cmd in cur.fetchall()
        if policy == POLICY and cmd == "SELECT" and READER_ROLE in roles
    }
    missing += [
        f"policy {POLICY} (FOR SELECT TO {READER_ROLE}) on public.{table}"
        for table in TABLES
        if table not in covered
    ]
    if missing:
        raise RuntimeError("BotManager access is incomplete, missing " + "; ".join(missing))


def _to_post(row: tuple) -> tuple[Listing, str | None] | None:
    kind, category, price, area, posted_at, lat, lng, match_status = row
    if kind not in PROPERTY_TYPES:
        return None
    sample = Listing(
        property_type_id=PROPERTY_TYPES[kind],
        transaction_type_id=TRANSACTION_TYPES[category],
        price=float(price),
        area_sqm=float(area),
        first_listed_at=posted_at,
        closed=None,
        price_cut=False,
        lat=float(lat),
        lng=float(lng),
        project_id=None,
        subdistrict_code=None,
        district_code=None,
        province_code=None,
        from_post=True,
    )
    return sample, match_status


def read_posts(url: str, since: datetime, until: datetime) -> list[tuple[Listing, str | None]]:
    """(post, match status or None) for every post that passes the quality gate."""
    with psycopg.connect(url, prepare_threshold=None) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
            conn.commit()
            _check_access(cur)
            cur.execute("SELECT count(*) FROM public.post_propplus_matches")
            matches = cur.fetchone()[0]
            cur.execute(_POSTS_SELECT, {"since": since, "until": until})
            posts = [post for row in cur.fetchall() if (post := _to_post(row))]
    if not matches:
        log.warning(
            "post_propplus_matches has 0 rows (%d posts read): "
            "copies of listings are cut by the fallback rule only", len(posts),
        )
    return posts


def _place(x: Listing) -> tuple[str, int, int]:
    return h3.latlng_to_cell(x.lat, x.lng, 9), x.property_type_id, x.transaction_type_id


def _close(value: float, reference: float) -> bool:
    # Whole hundredths, so that exactly 5% is not lost to float error.
    value, reference = round(value * 100), round(reference * 100)
    return abs(value - reference) * 100 <= reference * MAX_DIFF_PERCENT


def _repeats(post: Listing, listing: Listing) -> bool:
    return (
        listing.area_sqm is not None
        and _close(post.price, listing.price)
        and _close(post.area_sqm, listing.area_sqm)
        and abs((post.first_listed - listing.first_listed).days) <= MAX_DAYS_APART
    )


def drop_duplicates(
    posts: list[tuple[Listing, str | None]], listings: list[Listing]
) -> list[Listing]:
    """The posts that are not a copy of a listing. The listing is the one that stays."""
    by_place: dict[tuple, list[Listing]] = defaultdict(list)
    for x in listings:
        by_place[_place(x)].append(x)
    return [
        post
        for post, match_status in posts
        if match_status != "likely_duplicate"
        # The fallback rule judges only posts nobody has matched yet.
        and not (match_status is None and any(_repeats(post, x) for x in by_place[_place(post)]))
    ]


_ADMIN_SELECT = """
    SELECT k.n, s.code, s.district_code, s.province_code
      FROM unnest(%(lat)s::float8[], %(lng)s::float8[]) WITH ORDINALITY AS k(lat, lng, n)
      LEFT JOIN LATERAL (
           SELECT code, district_code, province_code FROM public.th_subdistricts
            WHERE extensions.ST_Covers(
                  boundary, extensions.ST_SetSRID(extensions.ST_MakePoint(k.lng, k.lat), 4326))
            ORDER BY code LIMIT 1
           ) s ON TRUE
     ORDER BY k.n
"""


def locate(conn: Any, posts: list[Listing]) -> list[Listing]:
    """Give each post the admin codes under its point, from PropPlus boundaries."""
    if not posts:
        return []
    with conn.cursor() as cur:
        cur.execute(_ADMIN_SELECT, {"lat": [x.lat for x in posts], "lng": [x.lng for x in posts]})
        codes = cur.fetchall()
    return [
        replace(x, subdistrict_code=sub, district_code=district, province_code=province)
        for x, (_, sub, district, province) in zip(posts, codes, strict=True)
    ]
