"""Write a month's `micro_zone_stats` rows and delete the ones no source has any more."""

from __future__ import annotations

import logging
from collections import Counter
from datetime import date
from typing import Any

log = logging.getLogger("micro_zone_batch")

STAT_COLUMNS = (
    "zone_id property_type_id transaction_type_id stat_month "
    "raw_median_ppsm shrunk_median_ppsm mad_ppsm p10_ppsm p25_ppsm p75_ppsm p90_ppsm "
    "sample_size propplus_sample_size botmgr_sample_size effective_sample_size "
    "shrinkage_weight shrinkage_k list_to_close_ratio ratio_source calibrated_ppsm "
    "dom_median_days price_cut_rate absorption_rate quality_grade momentum_status "
    "last_sample_at"
).split()

_STATS_UPSERT = f"""
    INSERT INTO public.micro_zone_stats ({", ".join(STAT_COLUMNS)})
    VALUES ({", ".join(f"%({c})s" for c in STAT_COLUMNS)})
    ON CONFLICT (zone_id, property_type_id, transaction_type_id, stat_month) DO UPDATE SET
        {", ".join(f"{c} = EXCLUDED.{c}" for c in STAT_COLUMNS[4:])}, computed_at = NOW()
"""
# A run that did not read posts leaves a row that holds them exactly as it is.
_KEEP_POST_ROWS = " WHERE micro_zone_stats.botmgr_sample_size = 0"
_STORED_COUNTS = """
    SELECT property_type_id, transaction_type_id, count(*) FROM public.micro_zone_stats
     WHERE stat_month = %(stat_month)s GROUP BY 1, 2
"""
_STORED_LISTING_ONLY_KEYS = """
    SELECT zone_id, property_type_id, transaction_type_id FROM public.micro_zone_stats
     WHERE stat_month = %(stat_month)s AND botmgr_sample_size = 0
"""
# Of the latest month, up to the run's own, that has a row built from posts. A month of
# rows without any says nothing about posts: a run that did not read them leaves such rows.
_STORED_POST_SAMPLES = """
    SELECT stat_month, property_type_id, transaction_type_id, sum(botmgr_sample_size)
      FROM public.micro_zone_stats
     WHERE stat_month = (SELECT max(stat_month) FROM public.micro_zone_stats
                          WHERE stat_month <= %(stat_month)s AND botmgr_sample_size > 0)
       AND botmgr_sample_size > 0 GROUP BY 1, 2, 3
"""
_STATS_DELETE_STALE = """
    DELETE FROM public.micro_zone_stats AS s
     WHERE s.stat_month = %(stat_month)s
       AND s.property_type_id = %(pair_property_type_id)s
       AND s.transaction_type_id = %(pair_transaction_type_id)s
       AND (%(read_posts)s::boolean OR s.botmgr_sample_size = 0)
       AND NOT EXISTS (
           SELECT 1
             FROM unnest(%(zone_id)s::text[], %(property_type_id)s::smallint[],
                         %(transaction_type_id)s::smallint[])
                  AS k(zone_id, property_type_id, transaction_type_id)
            WHERE k.zone_id = s.zone_id AND k.property_type_id = s.property_type_id
              AND k.transaction_type_id = s.transaction_type_id)
"""


def check_post_loss(
    conn: Any, rows: list[dict[str, Any]], stat_month: date, *, force_delete: bool = False
) -> None:
    """For a run that read posts, before its first write of any kind.

    Such a run overwrites and deletes rows that hold posts. The stored side is
    the rows with posts of the latest month, up to `stat_month`, that has any.
    Where there are such rows and `rows` holds no post at all, that is taken for
    a broken read and refused unless `force_delete`. A pair that keeps
    under half its post samples is only warned about: posts do leave the market,
    and one quiet segment must not stop the whole batch.
    """
    with conn.cursor() as cur:
        cur.execute(_STORED_POST_SAMPLES, {"stat_month": stat_month})
        stored = cur.fetchall()
    new: Counter = Counter()
    for r in rows:
        new[r["property_type_id"], r["transaction_type_id"]] += r["botmgr_sample_size"]
    for month, property_type_id, transaction_type_id, old in sorted(stored):
        count = new[property_type_id, transaction_type_id]
        if count * 2 < old:
            log.warning(
                "property_type_id=%d transaction_type_id=%d: post samples summed over the "
                "rows of %s fall from %d to %d, under 50%%: check the BotManager read",
                property_type_id, transaction_type_id, month, old, count,
            )
    if stored and not any(new.values()) and not force_delete:
        raise RuntimeError(
            f"{stored[0][0]} has rows built from posts and this run has none: nothing written. "
            "Check the BotManager read, or pass --force-delete if the posts really are gone"
        )


def write_stats(
    conn: Any,
    rows: list[dict[str, Any]],
    stat_month: date,
    *,
    read_posts: bool,
    force_delete: bool = False,
) -> bool:
    """Make `rows` the month's stats, inside the caller's transaction.

    A (property type, transaction type) pair with fewer than half as many new
    rows as stored ones keeps all of them unless `force_delete`: that is far
    more likely a broken or partial read than a change in the market. Returns
    True if rows that should have gone were kept that way, so the month mixes
    new and old rows. A run that did not read posts only ever deletes rows
    without posts: a pair with none of those left over has nothing to report.
    """
    new = Counter((r["property_type_id"], r["transaction_type_id"]) for r in rows)
    new_keys = {tuple(r[column] for column in STAT_COLUMNS[:3]) for r in rows}
    keys = {column: [row[column] for row in rows] for column in STAT_COLUMNS[:3]}
    deleted = 0
    kept_old = False
    with conn.cursor() as cur:
        # Counted before the upsert, or this run's own rows would pad the stored ones.
        cur.execute(_STORED_COUNTS, {"stat_month": stat_month})
        stored = cur.fetchall()
        cur.execute(_STORED_LISTING_ONLY_KEYS, {"stat_month": stat_month})
        left_over = {key[1:] for key in map(tuple, cur.fetchall()) if key not in new_keys}
        cur.executemany(_STATS_UPSERT if read_posts else _STATS_UPSERT + _KEEP_POST_ROWS, rows)
        if not read_posts and rows and cur.rowcount < len(rows):
            log.info("%d rows that hold posts left unchanged: posts were not read",
                     len(rows) - cur.rowcount)
        for property_type_id, transaction_type_id, old in sorted(stored):
            count = new[property_type_id, transaction_type_id]
            if count * 2 < old and not force_delete:
                if read_posts or (property_type_id, transaction_type_id) in left_over:
                    log.warning(
                        "property_type_id=%d transaction_type_id=%d: %d new rows against %d "
                        "stored, under 50%%, so none of this pair's rows are deleted "
                        "(--force-delete overrides)",
                        property_type_id, transaction_type_id, count, old,
                    )
                    kept_old = True
                continue
            cur.execute(_STATS_DELETE_STALE, {
                "stat_month": stat_month, "read_posts": read_posts,
                "pair_property_type_id": property_type_id,
                "pair_transaction_type_id": transaction_type_id, **keys,
            })
            deleted += cur.rowcount
    log.info("%d stale stat rows deleted", deleted)
    return kept_old
