import random
import sqlite3
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import h3

from src import micro_zone_batch as mz

AS_OF = date(2026, 12, 28)

# Two points far enough apart to share no H3 cell at res 7.
POINT_A = (13.7563, 100.5018)
POINT_B = (13.9000, 100.7000)


def days_ago(n):
    return AS_OF - timedelta(days=n)


def listing(ppsm=100_000.0, *, ptype=1, tx=1, area=30.0, age=10, closed_age=None,
            price_cut=False, point=POINT_A, project=None, sub=100101, district=1001,
            province=10):
    return mz.Listing(
        property_type_id=ptype,
        transaction_type_id=tx,
        price=ppsm * area,
        area_sqm=area,
        first_listed=days_ago(age),
        closed=None if closed_age is None else days_ago(closed_age),
        price_cut=price_cut,
        lat=point[0],
        lng=point[1],
        project_id=project,
        subdistrict_code=sub,
        district_code=district,
        province_code=province,
    )


def cell(point, res):
    return f"h3_{res}:{h3.latlng_to_cell(point[0], point[1], res)}"


def stats(listings, **kwargs):
    zones, rows = mz.compute(listings, AS_OF, **kwargs)
    return zones, {(r["zone_id"], r["property_type_id"], r["transaction_type_id"]): r for r in rows}


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.result = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.log.append(("execute", sql, params))
        self.result = self.conn.respond(sql, params)

    def executemany(self, sql, params):
        self.conn.log.append(("executemany", sql, list(params)))

    def fetchall(self):
        return self.result


class FakeConn:
    def __init__(self, respond):
        self.respond = respond
        self.log = []

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.log.append(("commit", None, None))


class BackfillTests(unittest.TestCase):
    def test_keyset_batches_of_500_commit_each_batch(self):
        properties = [(f"00000000-0000-0000-0000-{i:012d}", *POINT_A) for i in range(1, 1202)]
        # POINT EMPTY is not NULL in SQL but has no coordinates.
        properties[3] = (properties[3][0], None, None)

        def respond(sql, params):
            last_id, limit = params
            return [p for p in properties if p[0] > last_id][:limit]

        conn = FakeConn(respond)
        total = mz.backfill_h3(conn)

        self.assertEqual(total, 1200)
        selects = [e for e in conn.log if e[0] == "execute"]
        self.assertEqual(
            [e[2] for e in selects],
            [
                ("00000000-0000-0000-0000-000000000000", 500),
                (properties[499][0], 500),
                (properties[999][0], 500),
                (properties[1200][0], 500),
            ],
        )
        for _, sql, _ in selects:
            flat = " ".join(sql.split())
            self.assertIn("id > %s", flat)
            self.assertIn("location_geom IS NOT NULL", flat)
            self.assertIn("h3_res9 IS NULL", flat)
            self.assertIn("ORDER BY id LIMIT %s", flat)
        # one commit right after each batch's write, before the next read
        kinds = [e[0] for e in conn.log]
        self.assertEqual(kinds[:9], ["execute", "executemany", "commit"] * 3)
        writes = [e for e in conn.log if e[0] == "executemany"]
        self.assertEqual([len(e[2]) for e in writes], [499, 500, 201])
        self.assertEqual(
            writes[0][2][0],
            (*(h3.latlng_to_cell(*POINT_A, r) for r in (7, 8, 9)), properties[0][0]),
        )
        all_sql = " ".join(e[1] for e in conn.log if e[1])
        self.assertNotIn("idx_properties_h3", all_sql)


class BoundsAndTrimTests(unittest.TestCase):
    def test_sale_condo_20_sqm_edge(self):
        below = listing(ppsm=199_000 / 20, area=20.0)
        edge = listing(ppsm=200_000 / 20, area=20.0)
        self.assertFalse(mz.within_bounds(below))
        self.assertTrue(mz.within_bounds(edge))

    def test_each_bound_rejects_independently(self):
        self.assertTrue(mz.within_bounds(listing(ppsm=100_000, area=30)))
        self.assertFalse(mz.within_bounds(listing(ppsm=100_000, area=14.9)))
        self.assertFalse(mz.within_bounds(listing(ppsm=600_000, area=900)))  # price > 500M
        self.assertFalse(mz.within_bounds(listing(ppsm=5_000, area=15)))  # price < 100k
        self.assertFalse(mz.within_bounds(listing(ppsm=1_000_001, area=30)))
        self.assertTrue(mz.within_bounds(listing(ppsm=50, tx=2, area=30)))  # rent 1,500
        self.assertFalse(mz.within_bounds(listing(ppsm=29, tx=2, area=100)))
        self.assertFalse(mz.within_bounds(replace(listing(), area_sqm=None)))

    def test_bounds_apply_before_stats(self):
        rows = [listing(100_000) for _ in range(3)] + [listing(199_000 / 20, area=20.0)]
        _, out = stats(rows)
        self.assertEqual(out[(cell(POINT_A, 9), 1, 1)]["sample_size"], 3)

    def test_child_is_trimmed_by_parent_p5_p95(self):
        # Parent (h3_8) holds 40 ordinary samples; the h3_9 child adds two tail
        # prices that are inside the sanity bounds but outside the parent P5-P95.
        base = [listing(100_000 + i * 100, ptype=1) for i in range(40)]
        tails = [listing(20_000), listing(900_000)]
        _, out = stats(base + tails)
        child = out[(cell(POINT_A, 9), 1, 1)]
        self.assertLess(child["sample_size"], 42)
        self.assertGreaterEqual(child["p10_ppsm"], 100_000)
        self.assertLessEqual(child["p90_ppsm"], 104_000)

    def test_small_parent_is_not_trimmed(self):
        _, out = stats([listing(p) for p in (90_000, 100_000, 110_000)])
        self.assertEqual(out[(cell(POINT_A, 9), 1, 1)]["sample_size"], 3)

    def test_trim_uses_parent_range_not_own(self):
        # Land: h3_7 (child) under subdistrict. The child's own 40 samples are all
        # at 9,000; the parent's bulk (cell B, same subdistrict) is at 1,000.
        child = [listing(9_000, ptype=3, area=100) for _ in range(20)]
        bulk = [listing(1_000, ptype=3, area=200, point=POINT_B) for _ in range(500)]
        _, out = stats(child + bulk)
        self.assertEqual(out[(cell(POINT_A, 7), 3, 1)]["sample_size"], 0)


class ShrinkageTests(unittest.TestCase):
    def test_formula(self):
        weight, estimate = mz.shrink(40, 100_000, 95_000, 15)
        self.assertAlmostEqual(weight, 0.7273, places=4)
        self.assertAlmostEqual(estimate, 98_636.36, places=2)

    def test_child_borrows_from_parent_top_down(self):
        area = dict(ptype=3, area=100, sub=None, district=None)
        child = [listing(100_000, **area) for _ in range(40)]
        rest = [listing(95_000, point=POINT_B, **area) for _ in range(60)]
        _, out = stats(child + rest)
        row = out[(cell(POINT_A, 7), 3, 1)]
        self.assertEqual(out[("province:10", 3, 1)]["shrunk_median_ppsm"], 95_000)
        self.assertEqual(row["raw_median_ppsm"], 100_000)
        self.assertEqual(row["shrinkage_weight"], 0.7273)
        self.assertEqual(row["shrunk_median_ppsm"], 98_636.36)
        self.assertEqual(row["effective_sample_size"], 40)
        self.assertEqual(row["shrinkage_k"], 15)

    def test_borrows_the_parents_shrunk_value_not_its_raw_median(self):
        # h3_7 -> district -> province: the district is itself pulled to the province.
        area = dict(ptype=3, area=100, sub=None)
        child = [listing(120_000, **area) for _ in range(5)]
        elsewhere = [listing(90_000, point=POINT_B, district=1002, **area) for _ in range(40)]
        _, out = stats(child + elsewhere)
        district = out[("district:1001", 3, 1)]
        row = out[(cell(POINT_A, 7), 3, 1)]
        self.assertEqual(district["raw_median_ppsm"], 120_000)
        self.assertEqual(district["shrunk_median_ppsm"], 97_500)  # 5/20 of the way
        self.assertEqual(row["shrunk_median_ppsm"], 103_125)
        self.assertEqual(row["calibrated_ppsm"], 87_656.25)  # 0.85 x shrunk, not raw

    def test_exactly_3_uses_raw_and_below_3_inherits(self):
        area = dict(ptype=3, area=100, sub=None, district=None)
        three = [listing(100_000, **area) for _ in range(3)]
        two = [listing(50_000, point=POINT_B, **area) for _ in range(2)]
        _, out = stats(three + two)
        a = out[(cell(POINT_A, 7), 3, 1)]
        b = out[(cell(POINT_B, 7), 3, 1)]
        parent = out[("province:10", 3, 1)]["shrunk_median_ppsm"]
        self.assertEqual(a["raw_median_ppsm"], 100_000)
        self.assertEqual(a["shrinkage_weight"], round(3 / 18, 4))
        self.assertIsNone(b["raw_median_ppsm"])
        self.assertEqual(b["shrinkage_weight"], 0)
        self.assertEqual(b["shrunk_median_ppsm"], parent)
        for column in ("mad_ppsm", "p10_ppsm", "p25_ppsm", "p75_ppsm", "p90_ppsm"):
            self.assertIsNone(b[column])
        self.assertEqual(b["sample_size"], 2)

    def test_nothing_to_borrow_writes_no_row(self):
        _, out = stats([listing(100_000), listing(110_000)])
        self.assertEqual(out, {})

    def test_borrow_chain_skips_levels_the_type_does_not_use(self):
        condo = [listing(100_000) for _ in range(3)]
        _, out = stats(condo)
        levels = {zone_id.split(":")[0] for zone_id, _, _ in out}
        self.assertEqual(levels, {"h3_9", "h3_8", "subdistrict", "district", "province"})
        _, out = stats([listing(50_000, ptype=2, area=100, project="p1") for _ in range(3)])
        levels = {zone_id.split(":")[0] for zone_id, _, _ in out}
        self.assertEqual(levels, {"h3_8", "h3_7", "subdistrict", "district", "province"})
        _, out = stats([listing(5_000, ptype=3, area=100) for _ in range(3)])
        levels = {zone_id.split(":")[0] for zone_id, _, _ in out}
        self.assertEqual(levels, {"h3_7", "subdistrict", "district", "province"})

    def test_parent_tree_is_one_geographic_chain(self):
        zones, _ = stats([listing(project="p1") for _ in range(3)])
        chain, zone_id = [], "project:p1"
        while zone_id:
            chain.append(zone_id)
            zone_id = zones[zone_id]["parent_zone_id"]
        self.assertEqual(
            chain,
            ["project:p1", cell(POINT_A, 9), cell(POINT_A, 8), cell(POINT_A, 7),
             "subdistrict:100101", "district:1001", "province:10"],
        )


class TypeAndRatioTests(unittest.TestCase):
    def test_stats_split_by_type_and_transaction_with_default_ratios(self):
        rows = []
        specs = [(1, 1, 100_000), (1, 2, 500), (2, 1, 50_000), (3, 1, 20_000)]
        for ptype, tx, ppsm in specs:
            rows += [listing(ppsm, ptype=ptype, tx=tx, area=100) for _ in range(3)]
        _, out = stats(rows)
        expected = {(1, 1): (100_000, 0.93), (1, 2): (500, 0.93),
                    (2, 1): (50_000, 0.90), (3, 1): (20_000, 0.85)}
        for (ptype, tx), (ppsm, ratio) in expected.items():
            row = out[("province:10", ptype, tx)]
            self.assertEqual(row["sample_size"], 3)
            self.assertEqual(row["propplus_sample_size"], 3)
            self.assertEqual(row["botmgr_sample_size"], 0)
            self.assertEqual(row["shrunk_median_ppsm"], ppsm)
            self.assertEqual(row["list_to_close_ratio"], ratio)
            self.assertEqual(row["calibrated_ppsm"], round(ppsm * ratio, 2))
            self.assertEqual(row["ratio_source"], "default")
            self.assertEqual(row["stat_month"], date(2026, 12, 1))


class GradeTests(unittest.TestCase):
    def test_edges(self):
        g = mz.quality_grade
        self.assertEqual(g(30, 15_000, 100_000, True), "A")
        self.assertEqual(g(30, 15_001, 100_000, True), "B")
        self.assertEqual(g(29, 15_000, 100_000, True), "B")
        self.assertEqual(g(15, 25_000, 100_000, True), "B")
        self.assertEqual(g(15, 25_001, 100_000, True), "C")
        self.assertEqual(g(14, 0, 100_000, True), "C")
        self.assertEqual(g(3.0, 90_000, 100_000, True), "C")
        self.assertEqual(g(2.9, None, None, True), "D")
        self.assertEqual(g(30, 15_000, 100_000, False), "C")
        self.assertEqual(g(15, 25_000, 100_000, False), "C")
        self.assertEqual(g(2, None, None, False), "D")

    def test_no_new_sample_in_90_days(self):
        key = (cell(POINT_A, 9), 1, 1)
        _, out = stats([listing(age=90) for _ in range(30)])
        self.assertEqual(out[key]["quality_grade"], "A")
        _, out = stats([listing(age=91) for _ in range(30)])
        self.assertEqual(out[key]["quality_grade"], "C")


class MomentumTests(unittest.TestCase):
    def test_edges(self):
        def m(recent, prev, cut=0.0, n_recent=3, n_prev=3):
            return mz.momentum([recent] * n_recent, [prev] * n_prev, cut)

        self.assertEqual(m(97_000, 100_000), "down")
        self.assertEqual(m(97_001, 100_000), "stable")
        self.assertEqual(m(102_999, 100_000), "stable")
        self.assertEqual(m(103_000, 100_000), "early_up")
        self.assertEqual(m(103_000, 100_000, 0.20, 10, 10), "confirmed_up")
        self.assertEqual(m(103_000, 100_000, 0.2001, 10, 10), "early_up")
        self.assertEqual(m(103_000, 100_000, 0.0, 9, 10), "early_up")
        self.assertEqual(m(103_000, 100_000, 0.0, 10, 9), "early_up")
        self.assertEqual(m(103_000, 100_000, n_recent=2), "insufficient")
        self.assertEqual(m(103_000, 100_000, n_prev=2), "insufficient")

    def test_periods_are_last_3_months_and_the_3_before(self):
        # AS_OF 2026-12-28: recent starts 2026-09-28 (91 days back).
        key = (cell(POINT_A, 9), 1, 1)
        recent = [listing(110_000, age=91) for _ in range(3)]
        previous = [listing(100_000, age=92) for _ in range(3)]
        _, out = stats(recent + previous)
        self.assertEqual(out[key]["momentum_status"], "early_up")

    def test_price_cut_rate_blocks_confirmed(self):
        key = (cell(POINT_A, 9), 1, 1)
        recent = [listing(110_000, age=10, price_cut=i < 5) for i in range(10)]
        previous = [listing(100_000, age=120) for _ in range(10)]
        _, out = stats(recent + previous)
        self.assertEqual(out[key]["price_cut_rate"], 0.25)
        self.assertEqual(out[key]["momentum_status"], "early_up")


class LifecycleTests(unittest.TestCase):
    def test_dom_absorption_and_price_cut(self):
        rows = [
            listing(age=100, closed_age=90),  # 10 days, closed before the 30-day window
            listing(age=50, closed_age=30),  # 20 days, closed on the window edge
            listing(age=40),  # open: 40 days to the run date
            listing(age=60, price_cut=True),  # open: 60 days
            # listed before the 6-month window but still on the market
            listing(age=400),
            # closed before the window: not on the market at all
            listing(age=400, closed_age=300),
        ]
        _, out = stats(rows)
        row = out[(cell(POINT_A, 9), 1, 1)]
        self.assertEqual(row["dom_median_days"], 40)  # 10, 20, 40, 60, 400
        self.assertEqual(row["absorption_rate"], 0.25)  # 1 closed / 4 on market
        self.assertEqual(row["price_cut_rate"], 0.2)
        self.assertEqual(row["sample_size"], 4)  # the 400-day ones are not price samples


class PriceCutQueryTests(unittest.TestCase):
    """`price_cut` is decided in SQL, so run that clause itself (on SQLite)."""

    def exists_clause(self):
        sql = mz._LISTINGS_SELECT
        start = sql.index("EXISTS (")
        depth = 0
        for end in range(sql.index("(", start), len(sql)):
            depth += {"(": 1, ")": -1}.get(sql[end], 0)
            if depth == 0:
                return sql[start:end + 1].replace("%(since)s", ":since")

    def test_only_a_reduction_within_6_months_of_the_run_counts(self):
        conn = FakeConn(lambda sql, params: [])
        mz.run_batch(conn, AS_OF)
        (params,) = [p for _, sql, p in conn.log if sql and "FROM public.listings" in sql]
        since = params["since"]
        self.assertEqual(since, datetime(2026, 6, 28, tzinfo=mz.BANGKOK))

        # listing id -> (old price, new price, changed at)
        history = {
            "cut": (100, 90, since + timedelta(days=30)),
            "cut on the first day": (100, 90, since),
            "cut too long ago": (100, 90, since - timedelta(seconds=1)),
            "raised": (90, 100, since + timedelta(days=30)),
            "first price": (None, 100, since + timedelta(days=30)),
            "never changed": None,
        }
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("ATTACH ':memory:' AS public")
        db.execute("CREATE TABLE public.listing_price_history "
                   "(listing_id TEXT, old_price REAL, new_price REAL, changed_at TEXT)")
        db.execute("CREATE TABLE l (id TEXT)")
        for listing_id, change in history.items():
            db.execute("INSERT INTO l VALUES (?)", (listing_id,))
            if change:
                old, new, at = change
                db.execute("INSERT INTO public.listing_price_history VALUES (?, ?, ?, ?)",
                           (listing_id, old, new, at.isoformat()))

        found = db.execute(f"SELECT l.id, {self.exists_clause()} FROM l",
                           {"since": since.isoformat()})
        self.assertEqual({i for i, cut in found if cut}, {"cut", "cut on the first day"})


class RunTests(unittest.TestCase):
    def db_rows(self):
        rows = []
        for i in range(12):
            listed = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc) - timedelta(days=i)
            rows.append((1, 1, Decimal(3_000_000 + i * 10_000), Decimal(30), "active",
                         listed, None, False, "11111111-1111-1111-1111-111111111111",
                         POINT_A[0], POINT_A[1], 100101, 1001, 10))
        return rows

    def run_once(self, rows):
        def respond(sql, params):
            return rows if "FROM public.listings" in sql else []

        conn = FakeConn(respond)
        mz.run_batch(conn, AS_OF)
        return conn

    def writes(self, conn, table):
        return [(e[1], p) for e in conn.log if e[0] in ("execute", "executemany")
                and f"INSERT INTO public.{table}" in e[1]
                for p in (e[2] if e[0] == "executemany" else [e[2]])]

    def test_rerun_writes_identical_rows_without_duplicates(self):
        rows = self.db_rows()
        first = self.run_once(rows)
        shuffled = rows[:]
        random.Random(7).shuffle(shuffled)
        second = self.run_once(shuffled)

        for table in ("micro_zones", "micro_zone_stats"):
            a, b = self.writes(first, table), self.writes(second, table)
            self.assertTrue(a)
            self.assertEqual(a, b)

        keys = [(p["zone_id"], p["property_type_id"], p["transaction_type_id"], p["stat_month"])
                for _, p in self.writes(first, "micro_zone_stats")]
        self.assertEqual(len(keys), len(set(keys)))
        sql = " ".join(self.writes(first, "micro_zone_stats")[0][0].split())
        self.assertIn("ON CONFLICT (zone_id, property_type_id, transaction_type_id, stat_month) DO UPDATE", sql)
        for column in mz.STAT_COLUMNS[4:]:
            self.assertIn(f"{column} = EXCLUDED.{column}", sql)
        self.assertIn("ON CONFLICT (zone_id) DO UPDATE", self.writes(first, "micro_zones")[0][0])

    def test_parents_are_written_before_children_in_one_commit(self):
        conn = self.run_once(self.db_rows())
        written = set()
        for _, params in self.writes(conn, "micro_zones"):
            self.assertTrue(params["parent_zone_id"] is None or params["parent_zone_id"] in written)
            written.add(params["zone_id"])
        stats_zones = {p["zone_id"] for _, p in self.writes(conn, "micro_zone_stats")}
        self.assertLessEqual(stats_zones, written)
        self.assertEqual(conn.log[-1][0], "commit")

    def test_dates_are_read_in_bangkok_time(self):
        # 18:00 UTC is already the next day in Bangkok.
        listed = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
        row = (1, 1, Decimal(3_000_000), Decimal(30), "closed", listed, None, False, None,
               *POINT_A, None, None, None)
        loaded = mz.to_listing(row)
        self.assertEqual(loaded.first_listed, date(2026, 12, 2))


if __name__ == "__main__":
    unittest.main()
