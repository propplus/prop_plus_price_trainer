"""The batch with BotManager posts, run through `main()` against two fake databases.

Both fakes run the statements that matter on SQLite, so the quality gate, the
upsert and the deletes under test are the real SQL. No test can reach a real
database: `os.environ` is cleared and `psycopg.connect` is replaced.
"""

import os
import re
import sqlite3
import unittest
from datetime import date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from types import SimpleNamespace
from unittest import mock

import test_micro_zone_batch as base
from src import botmgr_posts_loader as loader
from src import micro_zone_batch as mz

PROP_URL = "postgresql://batch:prop-secret@prop.test:5432/db"
BOT_URL = "postgresql://reader:bot-secret@bot.test:5432/db"
TABLES = ("posts", "post_propplus_matches", "post_price_history")
READER = "propplus_micro_zone_reader"
MONTH = "2026-12-01"

POINT_A, POINT_B = base.POINT_A, base.POINT_B
# Another h3_9 cell inside POINT_A's h3_8 cell.
NEAR_A = (13.7563, 100.5038)
FAR = (18.79, 98.98)  # another province
ADMIN = {POINT_A: (100101, 1001, 10), NEAR_A: (100101, 1001, 10), POINT_B: (200202, 2002, 10),
         FAR: (500101, 5001, 50)}


class FixedClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime.combine(base.AS_OF, time(12), tz)


def noon(age):
    return base.noon(age)


def listed(ppsm=100_000, *, area=30, tx=1, ptype=1, age=10, point=POINT_A, price=None,
           status="active", closed_at=None, price_cut=False):
    """One row of the PropPlus listings query."""
    price = ppsm * area if price is None else price
    sub, district, province = ADMIN[point]
    return (ptype, tx, Decimal(str(price)), Decimal(str(area)), status, noon(age), closed_at,
            price_cut, None, point[0], point[1], sub, district, province)


def post(ppsm=100_000, *, area=30, price=None, kind="condo", category="selling", age=10,
         point=POINT_A, match=None, status="active", extraction="completed", rai=None,
         posted_at=None):
    """One BotManager post and its match result."""
    if price is None:
        price = ppsm * area
    return {
        "property_type": kind, "post_category": category, "post_status": status,
        "extraction_status": extraction, "extracted_price": price, "area_sqm": area,
        "land_size_rai": rai, "latitude": point and point[0], "longitude": point and point[1],
        "posted_at": posted_at or noon(age), "match": match,
    }


def sqlite_params(value):
    return value.isoformat() if hasattr(value, "isoformat") else value


def to_sqlite(sql):
    return re.sub(r"%\((\w+)\)s", r":\1", re.sub(r"::\w+(\[\])?", "", sql))


class LockServer:
    """PostgreSQL's one session advisory lock."""

    holder = None


class PropDb(base.StatsDbConn):
    """PropPlus: the listings, the admin lookup and a real `micro_zone_stats`."""

    def __init__(self, events, lock=None, stats_db=None):
        super().__init__()
        if stats_db is not None:
            self.db = stats_db
        self.events = events
        self.lock = lock or LockServer()
        self.backfill_rows = []
        self.lock_lost = False
        self.broken = False
        self.on_listings_read = None
        self.respond = self.answer

    def answer(self, sql, params):
        self.events.append(("prop", " ".join(sql.split())))
        if "pg_try_advisory_lock" in sql:
            if self.lock.holder not in (None, self):
                return [(False,)]
            self.lock.holder = self
            return [(True,)]
        if "pg_advisory_unlock" in sql:
            held = self.lock.holder is self
            if held:
                self.lock.holder = None
            return [(held,)]
        if "pg_locks" in sql:
            return [(self.lock.holder is self and not self.lock_lost,)]
        if "th_subdistricts" in sql and "public.listings" not in sql:
            points = zip(params["lat"], params["lng"])
            return [(n, *ADMIN.get(point, (None, None, None)))
                    for n, point in enumerate(points, 1)]
        if "h3_res9 IS NULL" in sql:
            return [r for r in self.backfill_rows if r[0] > params[0]]
        if "FROM public.listings" in sql:
            found = list(self.listing_rows)
            if self.on_listings_read:
                self.on_listings_read()
            return found
        return []

    def cursor(self):
        return PropCursor(self)

    def __enter__(self):
        return self

    def rollback(self):
        if self.broken:
            raise mz.psycopg.OperationalError("connection lost")
        super().rollback()

    def __exit__(self, kind, *exc):
        if kind and not self.broken:
            self.rollback()
        # Closing a session releases its locks.
        if self.lock.holder is self:
            self.lock.holder = None
        return False

    def statements(self):
        return [" ".join(sql.split()) for _, sql, _ in self.log if sql]

    def writes(self):
        return [s for s in self.statements()
                if s.startswith(("INSERT", "UPDATE", "DELETE"))]

    def rows(self):
        cur = self.db.execute("SELECT * FROM public.micro_zone_stats")
        names = [c[0] for c in cur.description]
        return {tuple(r[:4]): dict(zip(names, r)) for r in cur.fetchall()}


class PropCursor(base.StatsCursor):
    def execute(self, sql, params=None):
        if "advisory" in sql or "pg_locks" in sql:
            self.conn.log.append(("execute", sql, params))
            self.result = self.conn.answer(sql, params)
        else:
            super().execute(sql, params)


def policy(table, name="micro_zone_reader_select", roles=(READER,), cmd="SELECT", qual="true",
           kind="PERMISSIVE"):
    """One row of `pg_policies`, as the check selects it."""
    return (table, name, kind, list(roles), cmd, qual)


class BotDb:
    """BotManager: three tables on SQLite plus what the permission check reads."""

    info = SimpleNamespace(port=5432)

    def __init__(self, events):
        self.events = events
        self.read_only = None
        self.closed = False
        self.log = []
        self.respond = self.answer
        self.statements = []
        self.privileges = set(TABLES)
        self.current_user = READER
        self.member_of = [READER]  # roles whose privileges `current_user` has
        self.policies = [policy(t) for t in TABLES]
        self.db = sqlite3.connect(":memory:")
        self.db.execute("ATTACH ':memory:' AS public")
        self.columns = [k for k in post() if k != "match"]
        self.db.execute(f"CREATE TABLE public.posts (id INTEGER, {', '.join(self.columns)})")
        self.db.execute("CREATE TABLE public.post_propplus_matches (post_id, match_status)")
        self.count = 0

    def add(self, *posts):
        for row in posts:
            self.count += 1
            self.db.execute(
                f"INSERT INTO public.posts VALUES ({', '.join('?' * (len(self.columns) + 1))})",
                [self.count] + [sqlite_params(row[c]) for c in self.columns])
            if row["match"]:
                self.db.execute("INSERT INTO public.post_propplus_matches VALUES (?, ?)",
                                (self.count, row["match"]))

    def answer(self, sql, params):
        flat = " ".join(sql.split())
        self.statements.append(flat)
        self.events.append(("bot", flat))
        if "has_table_privilege" in sql:
            return [(params[0].removeprefix("public.") in self.privileges,)]
        if "pg_has_role" in sql:
            return [(role,) for role in self.member_of]
        if "pg_policies" in sql:
            return self.policies
        if flat == "SELECT current_user":
            return [(self.current_user,)]
        if flat.startswith("SET "):
            return []
        cur = self.db.execute(to_sqlite(sql),
                              {k: sqlite_params(v) for k, v in (params or {}).items()})
        names = [c[0] for c in cur.description]
        return [tuple(datetime.fromisoformat(v) if name == "posted_at" else v
                      for name, v in zip(names, row)) for row in cur.fetchall()]

    def cursor(self):
        return base.FakeCursor(self)

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class BatchCase(unittest.TestCase):
    def setUp(self):
        self.fresh()

    def fresh(self):
        self.events = []
        self.prop = PropDb(self.events)
        self.bot = BotDb(self.events)
        self.connected = []

    def connect(self, url, **kwargs):
        self.connected.append(url)
        self.events.append(("connect", url))
        return {PROP_URL: self.prop, BOT_URL: self.bot}[url]

    def run_batch(self, *argv, bot=True):
        env = {"SUPABASE_DB_URL_SERVICE": PROP_URL}
        if bot:
            env["BOT_MGR_DB_URL_READONLY"] = BOT_URL
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("psycopg.connect", self.connect), \
                mock.patch.object(mz, "datetime", FixedClock):
            try:
                mz.main(list(argv))
                self.exit_code = 0
            except SystemExit as stop:
                if stop.code != 3:  # 3: stats committed, some old rows kept
                    raise
                self.exit_code = stop.code
        return self.prop.rows()

    def province(self, rows, ptype=1, tx=1):
        return rows.get(("province:10", ptype, tx, MONTH))

    def post_count(self, rows):
        return sum(r["botmgr_sample_size"] for k, r in rows.items() if k[0] == "province:10")


class QualityGateTests(BatchCase):
    def read(self, row):
        """How many posts the BotManager query hands over when the table holds `row`."""
        self.fresh()
        self.bot.add(row)
        with mock.patch("psycopg.connect", self.connect), self.assertLogs(level="WARNING"):
            return len(loader.read_posts(BOT_URL, *mz.sample_window(base.AS_OF, 6)))

    def test_the_query_itself_holds_every_gate(self):
        since, until = mz.sample_window(base.AS_OF, 6)
        self.assertEqual(self.read(post()), 1)
        self.assertEqual(self.read(post(posted_at=since)), 1)
        rejected = {
            "not active": post(status="duplicate"),
            "not extracted": post(extraction="failed"),
            "another category": post(category="buying"),
            "no price": post(price=0),
            "negative price": post(price=-1),
            "no size": post(area=None, price=1_000_000),
            "no latitude": dict(post(), latitude=None),
            "no longitude": dict(post(), longitude=None),
            "older than 6 months": post(posted_at=since - timedelta(seconds=1)),
            "after the run date": post(posted_at=until),
            "no date": dict(post(), posted_at=None),
        }
        for case, row in rejected.items():
            with self.subTest(case=case):
                self.assertEqual(self.read(row), 0)

    def test_only_posts_that_pass_every_gate_are_used(self):
        self.bot.add(*[post(match="no_match") for _ in range(5)])
        self.bot.add(
            post(status="duplicate"), post(extraction="pending"), post(category="wanted"),
            post(price=0), post(area=None, price=3_000_000), post(area=0, rai=0, price=3_000_000),
            post(point=None), post(age=200), post(kind="other"), post(kind=None),
        )
        row = self.province(self.run_batch())
        self.assertEqual((row["botmgr_sample_size"], row["sample_size"]), (5, 5))

    def test_one_missing_coordinate_is_enough_to_drop_a_post(self):
        self.bot.add(*[post() for _ in range(5)])
        for column in ("latitude", "longitude"):
            self.bot.add(dict(post(), **{column: None}))
        self.assertEqual(self.province(self.run_batch())["botmgr_sample_size"], 5)

    def test_land_size_in_rai_becomes_square_metres(self):
        self.bot.add(*[post(kind="land", area=None, rai=2, price=3_200_000) for _ in range(5)])
        self.assertEqual(self.province(self.run_batch(), ptype=3)["raw_median_ppsm"], 1_000)

    def test_area_sqm_wins_over_rai_and_zero_falls_back_to_rai(self):
        self.bot.add(*[post(kind="land", area=400, rai=2, price=400_000) for _ in range(5)])
        self.assertEqual(self.province(self.run_batch(), ptype=3)["raw_median_ppsm"], 1_000)
        self.fresh()
        self.bot.add(*[post(kind="land", area=0, rai=2, price=3_200_000) for _ in range(5)])
        self.assertEqual(self.province(self.run_batch(), ptype=3)["raw_median_ppsm"], 1_000)

    def test_townhouse_is_a_house_and_categories_map_to_transaction_types(self):
        self.bot.add(*[post(kind="townhouse", area=100) for _ in range(5)])
        self.bot.add(*[post(category="renting", price=15_000) for _ in range(5)])
        rows = self.run_batch()
        self.assertEqual(self.province(rows, ptype=2, tx=1)["botmgr_sample_size"], 5)
        self.assertEqual(self.province(rows, ptype=1, tx=2)["botmgr_sample_size"], 5)
        self.assertEqual({k[1:3] for k in rows}, {(2, 1), (1, 2)})

    def test_sanity_bounds_apply_to_posts(self):
        self.bot.add(*[post() for _ in range(5)])
        self.bot.add(post(ppsm=2_000_000))
        self.assertEqual(self.province(self.run_batch())["botmgr_sample_size"], 5)


class DedupeTests(BatchCase):
    # Land, so that one price and area is in bounds for both sale and rent.
    LISTING = dict(ptype=3, area=200, price=200_000, age=40)
    POST = dict(kind="land", area=200, price=200_000, age=40)

    def kept(self, listing_change=None, post_change=None, copies=5):
        self.fresh()
        listing = dict(self.LISTING, **(listing_change or {}))
        self.prop.listing_rows = [listed(**listing) for _ in range(3)]
        self.bot.add(*[post(**dict(self.POST, **(post_change or {}))) for _ in range(copies)])
        rows = self.run_batch()
        row = self.province(rows, ptype=3, tx=listing.get("tx", 1))
        self.assertEqual(row["propplus_sample_size"], 3, "a listing is always kept")
        return self.post_count(rows)

    def test_a_likely_duplicate_is_cut_whatever_it_looks_like(self):
        self.assertEqual(self.kept(post_change=dict(match="likely_duplicate", price=400_000,
                                                    point=POINT_B)), 0)

    def test_an_unmatched_copy_of_a_listing_is_cut_up_to_each_limit(self):
        for change in ({}, {"price": 210_000}, {"price": 190_000}, {"area": 210},
                       {"area": 190}, {"age": 10}, {"age": 70}):
            with self.subTest(change=change):
                self.assertEqual(self.kept(post_change=change), 0)

    def test_past_any_one_limit_the_post_is_kept(self):
        for change in ({"price": 210_001}, {"price": 189_999}, {"area": 210.01},
                       {"area": 189.99}, {"age": 9}, {"age": 71}, {"point": NEAR_A},
                       {"category": "renting"}):
            with self.subTest(change=change):
                self.assertEqual(self.kept(post_change=change), 5)

    def test_the_property_type_has_to_match(self):
        rent = dict(tx=2, price=20_000, ptype=3)
        unmatched = dict(category="renting", price=20_000)
        self.assertEqual(self.kept(rent, unmatched), 0)
        self.assertEqual(self.kept(rent, dict(unmatched, kind="house")), 5)

    def test_a_post_with_another_match_result_is_not_judged_by_the_fallback_rule(self):
        for match in ("no_match", "possible_match"):
            with self.subTest(match=match):
                self.assertEqual(self.kept(post_change={"match": match}), 5)

    def test_the_30_days_are_bangkok_dates(self):
        # 30 days and 13 hours after the listing as instants, but 31 dates after it.
        late = noon(9).replace(hour=1)
        self.assertEqual(self.kept(post_change={"posted_at": late}), 5)


class WeightTests(BatchCase):
    def posts(self, n, **kwargs):
        self.bot.add(*[post(match="no_match", **kwargs) for _ in range(n)])

    def test_four_posts_are_below_the_threshold(self):
        self.posts(4)
        self.assertEqual(self.run_batch(), {})

    def test_two_listings_and_two_posts_pass(self):
        self.prop.listing_rows = [listed(), listed()]
        self.posts(2, ppsm=120_000)
        row = self.province(self.run_batch())
        self.assertEqual(
            (row["sample_size"], row["propplus_sample_size"], row["botmgr_sample_size"]),
            (4, 2, 2))
        self.assertEqual(row["effective_sample_size"], 3.4)
        self.assertEqual(row["shrinkage_weight"], round(3.4 / 18.4, 4))

    def test_post_weight_moves_the_median_and_the_effective_size(self):
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.posts(4, ppsm=200_000)
        row = self.province(self.run_batch())
        self.assertEqual((row["raw_median_ppsm"], row["effective_sample_size"]), (100_000, 5.8))
        self.assertEqual(row["mad_ppsm"], 0)
        row = self.province(self.run_batch("--post-weight", "1.0"))
        self.assertEqual((row["raw_median_ppsm"], row["effective_sample_size"]), (200_000, 7))
        row = self.province(self.run_batch("--post-weight", "2"))
        self.assertEqual((row["raw_median_ppsm"], row["effective_sample_size"]), (200_000, 11))

    def test_exactly_3_effective_samples_is_enough(self):
        for weight, n in (("0.75", 4), ("0.6", 5)):
            with self.subTest(weight=weight):
                self.fresh()
                self.posts(n)
                row = self.province(self.run_batch("--post-weight", weight))
                self.assertEqual(row["effective_sample_size"], 3)

    def test_grade_counts_the_effective_size_not_the_rows(self):
        self.posts(40)  # 28 effective: short of the 30 that grade A needs
        self.assertEqual(self.province(self.run_batch())["quality_grade"], "B")
        self.posts(3)  # 30.1
        self.assertEqual(self.province(self.run_batch())["quality_grade"], "A")

    def test_momentum_uses_the_weighted_median_and_size(self):
        self.prop.listing_rows = ([listed() for _ in range(3)]
                                  + [listed(age=120) for _ in range(3)])
        self.posts(4, ppsm=200_000)  # recent: 2.8 effective against the listings' 3
        self.assertEqual(self.province(self.run_batch())["momentum_status"], "stable")
        self.fresh()
        self.posts(4, ppsm=200_000)
        self.posts(4, age=120)  # 2.8 effective in each period
        self.assertEqual(self.province(self.run_batch())["momentum_status"], "insufficient")

    def test_post_weight_must_be_a_positive_number(self):
        for bad in ("0", "-1", "nan", "inf"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit), \
                    mock.patch("sys.stderr"):
                self.run_batch("--post-weight", bad)
        self.assertEqual(self.connected, [])


def as_stored(row):
    """`effective_sample_size` as its NUMERIC(10,2) column keeps it."""
    return Decimal(str(row["effective_sample_size"])).quantize(Decimal("0.01"), ROUND_HALF_UP)


class RangeOrderTests(BatchCase):
    """The lookup RPC orders overlapping zones of one level by the stored
    `effective_sample_size`, then `zone_id`, and counts on a row with a price
    range coming before a row without one."""

    def test_a_row_without_a_range_never_ties_with_one_that_has_it(self):
        self.prop.listing_rows = [listed(point=POINT_B) for _ in range(3)]  # 3.0: a range
        self.bot.add(*[post(ppsm=130_000) for _ in range(4)])  # 2.996: none
        rows = self.run_batch("--post-weight", "0.749")
        found = [rows[(f"subdistrict:{code}", 1, 1, MONTH)] for code in (100101, 200202)]
        first, second = sorted(found, key=lambda r: (-as_stored(r), r["zone_id"]))
        self.assertEqual([first["zone_id"], second["zone_id"]],
                         ["subdistrict:200202", "subdistrict:100101"])
        self.assertIsNotNone(first["p10_ppsm"])
        self.assertIsNone(second["p10_ppsm"])

    def test_a_row_has_a_range_exactly_when_its_stored_size_reaches_3(self):
        self.prop.listing_rows = [listed() for _ in range(2)]
        self.bot.add(*[post(ppsm=130_000, point=POINT_B) for _ in range(4)])
        for weight in ("0.001", "0.7", "0.7499", "0.749999", "0.75", "0.7501", "2"):
            with self.subTest(weight=weight):
                for row in self.run_batch("--post-weight", weight).values():
                    ranged = as_stored(row) >= 3
                    self.assertEqual(row["p10_ppsm"] is not None, ranged, row)
                    self.assertEqual(row["p90_ppsm"] is not None, ranged, row)
                    # The column has nothing left to round.
                    self.assertEqual(row["effective_sample_size"], float(as_stored(row)))

    def test_float_error_does_not_cut_a_hundredth_off(self):
        self.prop.listing_rows = [listed() for _ in range(2)]
        self.bot.add(*[post(ppsm=130_000) for _ in range(3)])  # 2 + 2.1
        self.assertEqual(self.province(self.run_batch())["effective_sample_size"], 4.1)


class PermissionTests(BatchCase):
    def assert_refused(self, pattern):
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.prop.backfill_rows = [("11111111-1111-1111-1111-111111111111", *POINT_A)]
        with self.assertRaisesRegex(RuntimeError, pattern):
            self.run_batch()
        self.assertEqual(self.prop.writes(), [])
        self.assertEqual(self.prop.rows(), {})
        self.assertFalse([s for s in self.bot.statements if "FROM public.posts" in s])
        self.assertTrue(self.bot.closed)
        self.assertIsNone(self.prop.lock.holder)

    def test_a_missing_select_privilege_names_the_table(self):
        for table in TABLES:
            with self.subTest(table=table):
                self.fresh()
                self.bot.privileges.remove(table)
                self.assert_refused(rf"public\.{table}\b")

    def test_a_missing_or_unsuitable_policy_names_the_table(self):
        unsuitable = {
            "absent": None,
            "for another role": dict(roles=["authenticated"]),
            "not for SELECT": dict(cmd="ALL"),
            "another name": dict(name="service_role_read"),
            "restrictive": dict(kind="RESTRICTIVE"),
        }
        for table in TABLES:
            for case, change in unsuitable.items():
                with self.subTest(table=table, case=case):
                    self.fresh()
                    self.bot.policies = [p for p in self.bot.policies if p[0] != table]
                    if change is not None:
                        self.bot.policies.append(policy(table, **change))
                    self.assert_refused(rf"public\.{table}\b")

    def test_a_policy_shared_with_other_roles_counts(self):
        self.bot.policies = [policy(t, roles=["someone", READER]) for t in TABLES]
        self.bot.add(*[post() for _ in range(5)])
        self.assertEqual(self.province(self.run_batch())["botmgr_sample_size"], 5)

    def test_any_role_but_the_reader_is_refused(self):
        # With every grant and policy in place: RLS gives such a role 0 rows and no error.
        for role in ("propplus_location_rag_reader", "postgres", "member_of_the_reader"):
            with self.subTest(role=role):
                self.fresh()
                self.bot.current_user = role
                self.bot.member_of = [role, READER]
                self.assert_refused(rf"{role}.*{READER}")

    def test_the_wrong_role_changes_no_stored_row(self):
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.bot.add(*[post(ppsm=140_000, point=POINT_B) for _ in range(5)])
        before = self.run_batch()
        self.prop.log.clear()
        self.bot.db.execute("DELETE FROM public.posts")  # what such a role would read
        self.bot.current_user = "propplus_location_rag_reader"
        with self.assertRaisesRegex(RuntimeError, READER):
            self.run_batch("--force-delete")
        self.assertEqual(self.prop.writes(), [])
        self.assertEqual(self.prop.rows(), before)

    def test_a_reader_policy_narrower_than_true_names_the_table(self):
        # None: a policy written without USING.
        for table in TABLES:
            for qual in ("(post_status = 'active'::text)", "false", None):
                with self.subTest(table=table, qual=qual):
                    self.fresh()
                    self.bot.policies = [policy(t, qual=qual if t == table else "true")
                                         for t in TABLES]
                    self.assert_refused(rf"public\.{table}\b")

    def test_another_policy_that_narrows_the_reader_is_refused(self):
        narrow = "(user_id = auth.uid())"
        cases = {
            "restrictive for everyone": dict(roles=["public"], kind="RESTRICTIVE"),
            "restrictive FOR ALL": dict(roles=["public"], cmd="ALL", kind="RESTRICTIVE"),
            "restrictive to the reader": dict(kind="RESTRICTIVE"),
            "restrictive to a role it inherits": dict(roles=["readers"], kind="RESTRICTIVE"),
            "second reader policy": dict(),
            "reader policy FOR ALL": dict(cmd="ALL"),
        }
        for table in TABLES:
            for case, change in cases.items():
                with self.subTest(table=table, case=case):
                    self.fresh()
                    self.bot.member_of = [READER, "readers"]
                    self.bot.policies.append(
                        policy(table, name="extra", qual=narrow, **change))
                    self.assert_refused(rf"extra.*public\.{table}\b")

    def test_policies_that_cannot_narrow_the_reader_are_accepted(self):
        narrow = "(user_id = auth.uid())"
        for table in TABLES:
            self.bot.policies += [
                # BotManager's own policies: permissive ones are OR-ed with the reader's.
                policy(table, "Users can view own posts", ["public"], qual=narrow),
                policy(table, "service", ["public"], cmd="ALL", qual=narrow),
                policy(table, "matches", ["authenticated"], qual="false"),
                # Restrictive, but not on this role's SELECT.
                policy(table, "no_insert", ["public"], cmd="INSERT", qual=None,
                       kind="RESTRICTIVE"),
                policy(table, "no_update", ["public"], cmd="UPDATE", qual="false",
                       kind="RESTRICTIVE"),
                policy(table, "no_delete", ["public"], cmd="DELETE", qual="false",
                       kind="RESTRICTIVE"),
                policy(table, "not_ours", ["authenticated"], qual="false", kind="RESTRICTIVE"),
                # Restrictive, on SELECT, and hiding nothing.
                policy(table, "all_rows", ["public"], kind="RESTRICTIVE"),
                policy(table, "check_only", ["public"], cmd="ALL", qual=None,
                       kind="RESTRICTIVE"),
            ]
        self.bot.add(*[post() for _ in range(5)])
        self.assertEqual(self.province(self.run_batch())["botmgr_sample_size"], 5)


class PostLossTests(BatchCase):
    """A month that holds posts, then a run that would write none."""

    def setUp(self):
        super().setUp()
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.bot.add(*[post(ppsm=140_000) for _ in range(5)],
                     *[post(ppsm=130_000, point=POINT_B) for _ in range(5)])
        self.before = self.run_batch()
        self.prop.log.clear()
        self.prop.backfill_rows = [("11111111-1111-1111-1111-111111111111", *POINT_A)]

    def lose_posts(self, *replacements):
        self.bot.db.execute("DELETE FROM public.posts")
        self.bot.add(*replacements)

    def test_it_stops_before_anything_is_written(self):
        losses = {
            "none read": [],
            "all copies of listings": [post(match="likely_duplicate")],
            "all out of bounds": [post(ppsm=2_000_000)],
            "too few for a row": [post(point=FAR) for _ in range(2)],
        }
        for case, replacements in losses.items():
            with self.subTest(case=case):
                self.lose_posts(*replacements)
                with self.assertRaisesRegex(RuntimeError, "--force-delete"):
                    self.run_batch()
                self.assertEqual(self.prop.writes(), [])  # the h3 backfill included
                self.assertEqual(self.prop.rows(), self.before)
                self.assertIsNone(self.prop.lock.holder)

    def test_force_delete_writes_the_month_without_posts(self):
        self.lose_posts()
        rows = self.run_batch("--force-delete")
        self.assertEqual(self.exit_code, 0)
        self.assertEqual({r["botmgr_sample_size"] for r in rows.values()}, {0})
        self.assertNotIn(("district:2002", 1, 1, MONTH), rows)
        self.assertTrue([s for s in self.prop.writes() if "UPDATE public.properties" in s])

    def test_one_surviving_post_row_is_not_a_total_loss(self):
        self.lose_posts(*[post(ppsm=140_000) for _ in range(5)])
        rows = self.run_batch()
        self.assertEqual(self.province(rows)["botmgr_sample_size"], 5)

    def test_skip_posts_is_not_stopped_and_leaves_rows_with_posts(self):
        self.lose_posts()
        for argv, bot in ((("--skip-posts",), True), ((), False)):
            with self.subTest(argv=argv, bot=bot):
                rows = self.run_batch(*argv, bot=bot)
                holding = {k: r for k, r in self.before.items() if r["botmgr_sample_size"]}
                self.assertTrue(holding)
                self.assertEqual({k: rows[k] for k in holding}, holding)

    def test_a_pair_that_loses_over_half_its_post_samples_is_warned_about(self):
        def sale(n):
            return [post(ppsm=140_000, match="no_match") for _ in range(n)]

        def rent(n):
            return [post(category="renting", price=15_000, match="no_match") for _ in range(n)]

        # A province, district, subdistrict and two cell rows each count every post.
        self.lose_posts(*sale(10), *rent(12))
        self.run_batch("--force-delete")
        self.lose_posts(*sale(5), *rent(12))
        with self.assertNoLogs(level="WARNING"):
            self.run_batch()  # exactly half
        self.lose_posts(*sale(5), *rent(5))
        with self.assertLogs(level="WARNING") as logs:
            rows = self.run_batch()
        text = "\n".join(logs.output)
        self.assertRegex(text, r"property_type_id=1 transaction_type_id=2.*\b60\b.*\b25\b")
        self.assertNotIn("transaction_type_id=1", text)
        self.assertNotIn("secret", text)
        self.assertEqual(self.province(rows, tx=2)["botmgr_sample_size"], 5)  # still written


class NewMonthPostLossTests(BatchCase):
    """A run is compared with the latest month, up to its own, that has rows from posts."""

    def setUp(self):
        super().setUp()
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.bot.add(*[post(ppsm=140_000, match="no_match") for _ in range(10)])
        self.run_batch()
        self.move(MONTH, "2026-11-01")
        self.before = self.prop.rows()
        self.prop.log.clear()

    def move(self, old, new):
        self.prop.db.execute(
            "UPDATE public.micro_zone_stats SET stat_month = ? WHERE stat_month = ?", (new, old))
        self.prop.db.commit()

    def lose_posts(self, keep=0):
        self.bot.db.execute("DELETE FROM public.posts")
        self.bot.db.execute("DELETE FROM public.post_propplus_matches")
        self.bot.add(*[post(ppsm=140_000, match="no_match") for _ in range(keep)])

    def months(self):
        return {k[3] for k in self.prop.rows()}

    def assert_stopped(self):
        before = self.prop.rows()
        self.prop.log.clear()
        self.prop.backfill_rows = [("11111111-1111-1111-1111-111111111111", *POINT_A)]
        with self.assertRaisesRegex(RuntimeError, "--force-delete"):
            self.run_batch()
        self.assertEqual(self.prop.writes(), [])  # the h3 backfill included
        self.assertEqual(self.prop.rows(), before)
        self.assertIsNone(self.prop.lock.holder)

    def test_no_post_read_stops_before_anything_is_written(self):
        self.lose_posts()
        self.assert_stopped()

    def test_the_latest_month_with_posts_counts_however_far_back(self):
        self.move("2026-11-01", "2026-09-01")
        self.lose_posts()
        self.assert_stopped()

    def test_a_later_month_of_listings_alone_does_not_hide_the_posts(self):
        # October holds posts, November holds rows of listings alone.
        self.move("2026-11-01", "2026-10-01")
        self.prop.seed("h3_9:listings-only", month="2026-11-01")
        self.lose_posts()
        self.assert_stopped()

    def test_only_the_latest_month_with_posts_counts(self):
        # An older month with far more posts than November's 50.
        self.prop.seed("h3_9:older", month="2026-10-01", botmgr=1000)
        self.prop.seed("h3_9:listings-only", month="2026-11-01")
        self.lose_posts(keep=10)
        with self.assertNoLogs(level="WARNING"):
            self.run_batch()
        self.assertEqual(self.exit_code, 0)

    def test_the_latest_month_holds_posts_and_an_older_one_none(self):
        self.prop.seed("h3_9:listings-only", month="2026-10-01")
        self.lose_posts()
        self.assert_stopped()

    def test_a_month_with_rows_from_posts_is_compared_with_itself(self):
        self.move("2026-11-01", "2026-10-01")
        self.prop.seed("h3_9:with-posts", botmgr=4)  # December
        self.lose_posts()
        with self.assertRaisesRegex(RuntimeError, "2026-12-01 has rows built from posts"):
            self.run_batch()

    def test_the_months_own_rows_of_listings_alone_do_not_hide_the_posts(self):
        self.prop.seed("h3_9:listings-only")  # December
        self.lose_posts()
        self.assert_stopped()

    def test_a_later_month_is_not_looked_at(self):
        self.move("2026-11-01", "2027-01-01")
        self.lose_posts()
        self.run_batch()
        self.assertEqual(self.exit_code, 0)

    def test_an_empty_table_stops_nothing(self):
        self.prop.db.execute("DELETE FROM public.micro_zone_stats")
        self.prop.db.commit()
        self.lose_posts()
        self.run_batch()
        self.assertEqual(self.exit_code, 0)
        self.assertEqual(self.months(), {MONTH})

    def test_force_delete_writes_the_new_month_and_leaves_the_earlier_one(self):
        self.lose_posts()
        rows = self.run_batch("--force-delete")
        self.assertEqual(self.exit_code, 0)
        self.assertEqual(self.months(), {MONTH, "2026-11-01"})
        self.assertEqual({k: r for k, r in rows.items() if k[3] != MONTH}, self.before)

    def test_under_half_the_earlier_months_posts_is_warned_about_and_written(self):
        self.lose_posts(keep=4)
        with self.assertLogs(level="WARNING") as logs:
            rows = self.run_batch()
        text = "\n".join(logs.output)
        # Five rows count every post: 50 samples then, 20 now.
        self.assertRegex(text, r"property_type_id=1 transaction_type_id=1.*\b50\b.*\b20\b")
        self.assertIn("2026-11-01", text)
        self.assertEqual(self.exit_code, 0)
        self.assertEqual(self.province(rows)["botmgr_sample_size"], 4)

    def test_half_the_earlier_months_posts_is_not_warned_about(self):
        self.lose_posts(keep=5)
        with self.assertNoLogs(level="WARNING"):
            self.run_batch()

    def test_a_run_that_does_not_read_posts_is_not_stopped(self):
        self.lose_posts()
        for argv, bot in ((("--skip-posts",), True), ((), False)):
            with self.subTest(argv=argv, bot=bot):
                self.run_batch(*argv, bot=bot)
                self.assertEqual(self.exit_code, 0)
                self.assertIn(MONTH, self.months())


class SkippedMonthPostLossTests(BatchCase):
    """December reads posts, January is run with --skip-posts, February reads none."""

    def setUp(self):
        super().setUp()
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.bot.add(*[post(ppsm=140_000, match="no_match") for _ in range(10)])
        self.run_batch()
        self.run_on(date(2027, 1, 25), "--skip-posts")
        self.bot.db.execute("DELETE FROM public.posts")
        self.bot.db.execute("DELETE FROM public.post_propplus_matches")
        self.before = self.prop.rows()
        self.prop.log.clear()
        self.prop.backfill_rows = [("11111111-1111-1111-1111-111111111111", *POINT_A)]

    def run_on(self, day, *argv):
        with mock.patch.object(base, "AS_OF", day):
            return self.run_batch(*argv)

    def test_january_holds_rows_and_none_of_them_from_posts(self):
        january = [r for k, r in self.before.items() if k[3] == "2027-01-01"]
        self.assertTrue(january)
        self.assertEqual({r["botmgr_sample_size"] for r in january}, {0})

    def test_february_stops_before_anything_is_written(self):
        with self.assertRaisesRegex(RuntimeError, "2026-12-01 has rows built from posts"):
            self.run_on(date(2027, 2, 22))
        self.assertEqual(self.prop.writes(), [])  # the h3 backfill included
        self.assertEqual(self.prop.rows(), self.before)
        self.assertIsNone(self.prop.lock.holder)

    def test_a_second_run_in_january_that_reads_no_post_stops_too(self):
        with self.assertRaisesRegex(RuntimeError, "--force-delete"):
            self.run_on(date(2027, 1, 26))
        self.assertEqual(self.prop.writes(), [])
        self.assertEqual(self.prop.rows(), self.before)

    def test_forcing_one_month_through_leaves_the_next_run_stopped(self):
        # No month since December has a row from a post, so December still counts.
        self.run_on(date(2027, 2, 22), "--force-delete")
        with self.assertRaisesRegex(RuntimeError, "--force-delete"):
            self.run_on(date(2027, 3, 29))

    def test_skip_posts_by_hand_is_still_not_stopped(self):
        self.run_on(date(2027, 2, 22), "--skip-posts")
        self.assertEqual(self.exit_code, 0)
        self.assertIn("2027-02-01", {k[3] for k in self.prop.rows()})


class ZeroRowWarningTests(BatchCase):
    MESSAGE = "0 stat rows"

    def warned(self, *argv, bot=True):
        """How many warnings said that the run computed no stat row."""
        with self.assertLogs(level="INFO") as logs:
            self.run_batch(*argv, bot=bot)
        return sum(r.levelname == "WARNING" and self.MESSAGE in r.getMessage()
                   for r in logs.records)

    def test_warned_once_when_the_table_is_empty(self):
        for case, listings in (("nothing read", 0), ("too little for a row", 2)):
            for argv, bot in (((), True), (("--skip-posts",), True), ((), False)):
                with self.subTest(case=case, argv=argv, bot=bot):
                    self.fresh()
                    self.prop.listing_rows = [listed() for _ in range(listings)]
                    self.assertEqual(self.warned(*argv, bot=bot), 1)
                    self.assertEqual(self.prop.rows(), {})
                    self.assertEqual(self.exit_code, 0)

    def test_warned_once_when_the_month_has_rows_and_the_guard_still_sets_the_status(self):
        for i in range(2):
            self.prop.seed(f"h3_9:old-{i}")
            self.prop.seed(f"h3_9:old-{i}", tx=2)  # two pairs, still one warning
        self.assertEqual(self.warned(), 1)
        self.assertEqual(self.exit_code, 3)
        self.assertEqual(len(self.prop.rows()), 4)
        self.assertEqual(self.warned("--force-delete"), 1)
        self.assertEqual(self.exit_code, 0)

    def test_warned_once_when_the_run_is_then_refused(self):
        self.prop.seed("h3_9:old", botmgr=4)
        with self.assertLogs(level="WARNING") as logs, \
                self.assertRaisesRegex(RuntimeError, "--force-delete"):
            self.run_batch()
        self.assertEqual(sum(self.MESSAGE in line for line in logs.output), 1)

    def test_not_warned_when_there_are_rows(self):
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.assertEqual(self.warned(), 0)


class SkipPostsExitTests(BatchCase):
    """Runs that read no posts: exit 3 only for listing-only rows that should have gone.

    Three condo listings make 5 rows for the pair (1, 1), against 11 seeded ones: under half.
    """

    MODES = ((("--skip-posts",), True), ((), False))

    def arrange(self):
        self.fresh()
        self.prop.listing_rows = [listed() for _ in range(3)]
        for i in range(11):
            self.prop.seed(f"h3_9:posts-{i}", botmgr=4)

    def assert_clean(self, argv, bot):
        before = self.prop.rows()
        with self.assertNoLogs(level="WARNING"):
            rows = self.run_batch(*argv, bot=bot)
        self.assertEqual(self.exit_code, 0)
        self.assertEqual({k: rows[k] for k in before if before[k]["botmgr_sample_size"]},
                         {k: r for k, r in before.items() if r["botmgr_sample_size"]})

    def test_only_rows_with_posts_left_over_is_status_0(self):
        for argv, bot in self.MODES:
            with self.subTest(argv=argv, bot=bot):
                self.arrange()
                self.assert_clean(argv, bot)

    def test_listing_only_rows_that_were_all_recomputed_are_status_0(self):
        for argv, bot in self.MODES:
            with self.subTest(argv=argv, bot=bot):
                self.arrange()
                self.run_batch(*argv, bot=bot)  # writes the 5 listing-only rows
                self.assert_clean(argv, bot)

    def test_a_stale_listing_only_row_of_another_month_does_not_count(self):
        self.arrange()
        self.prop.seed("h3_9:gone", month="2026-11-01")
        self.assert_clean(("--skip-posts",), True)

    def test_one_listing_only_row_left_over_is_status_3(self):
        for argv, bot in self.MODES:
            with self.subTest(argv=argv, bot=bot):
                self.arrange()
                self.prop.seed("h3_9:gone")
                with self.assertLogs(level="WARNING"):
                    rows = self.run_batch(*argv, bot=bot)
                self.assertEqual(self.exit_code, 3)
                self.assertIn(("h3_9:gone", 1, 1, MONTH), rows)

    def test_each_pair_is_judged_and_one_left_over_is_enough(self):
        for left, clean in ((1, 2), (2, 1)):
            with self.subTest(left_over_in_transaction_type=left):
                self.arrange()
                for i in range(11):
                    self.prop.seed(f"h3_9:other-{i}", tx=2, botmgr=4)
                self.prop.seed("h3_9:gone", tx=left)
                with self.assertLogs(level="WARNING") as logs:
                    self.run_batch("--skip-posts")
                text = "\n".join(logs.output)
                self.assertEqual(self.exit_code, 3)
                self.assertIn(f"transaction_type_id={left}", text)
                self.assertNotIn(f"transaction_type_id={clean}:", text)

    def test_a_run_that_reads_posts_keeps_its_behaviour(self):
        self.arrange()
        self.bot.add(*[post(ppsm=130_000, match="no_match") for _ in range(5)])
        with self.assertLogs(level="WARNING"):
            self.run_batch()
        self.assertEqual(self.exit_code, 3)
        self.assertEqual(sum(k[0].startswith("h3_9:posts-") for k in self.prop.rows()), 11)


class EmptyInputTests(BatchCase):
    def test_an_empty_match_table_warns_and_the_fallback_rule_still_cuts(self):
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.bot.add(post(), *[post(ppsm=130_000) for _ in range(2)])
        with self.assertLogs(level="WARNING") as logs:
            row = self.province(self.run_batch())
        self.assertIn("post_propplus_matches has 0 rows", "\n".join(logs.output))
        self.assertEqual(row["botmgr_sample_size"], 2)

    def test_match_rows_without_a_likely_duplicate_do_not_warn(self):
        self.bot.add(*[post(match="no_match") for _ in range(5)])
        with self.assertNoLogs(level="WARNING"):
            rows = self.run_batch()
        self.assertEqual(self.province(rows)["botmgr_sample_size"], 5)

    def test_no_posts_at_all_finishes_with_the_listings(self):
        self.prop.listing_rows = [listed() for _ in range(3)]
        row = self.province(self.run_batch())
        self.assertEqual((row["propplus_sample_size"], row["botmgr_sample_size"]), (3, 0))
        self.assertIn(BOT_URL, self.connected)


class ConnectionTests(BatchCase):
    def setUp(self):
        super().setUp()
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.bot.add(*[post() for _ in range(5)])

    def test_without_the_url_or_with_skip_posts_botmanager_is_never_contacted(self):
        for argv, bot in (((), False), (("--skip-posts",), True)):
            with self.subTest(argv=argv, bot=bot):
                self.connected.clear()
                row = self.province(self.run_batch(*argv, bot=bot))
                self.assertEqual(self.connected, [PROP_URL])
                self.assertEqual((row["sample_size"], row["botmgr_sample_size"]), (3, 0))

    def test_an_empty_url_counts_as_unset(self):
        with mock.patch.dict(os.environ, {"SUPABASE_DB_URL_SERVICE": PROP_URL,
                                          "BOT_MGR_DB_URL_READONLY": ""}, clear=True), \
                mock.patch("psycopg.connect", self.connect):
            mz.main([])
        self.assertEqual(self.connected, [PROP_URL])

    def test_the_botmanager_session_is_read_only_before_anything_else(self):
        self.run_batch()
        self.assertEqual(self.connected, [PROP_URL, BOT_URL])
        self.assertEqual(self.bot.statements[0],
                         "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        self.assertIs(self.bot.read_only, True)
        self.assertTrue(self.bot.closed)


class LifecycleUnchangedTests(BatchCase):
    COLUMNS = ("dom_median_days", "absorption_rate", "price_cut_rate")

    def test_posts_change_no_lifecycle_value(self):
        self.prop.listing_rows = [
            listed(age=100, status="closed", closed_at=noon(5)),
            listed(age=50, price_cut=True),
            listed(age=40),
            listed(age=20),
        ]
        before = self.run_batch(bot=False)
        self.bot.add(*[post(ppsm=130_000, age=age) for age in (1, 2, 3, 150, 160)])
        after = self.run_batch()
        self.assertEqual(self.province(after)["botmgr_sample_size"], 5)
        for key, row in before.items():
            self.assertEqual([after[key][c] for c in self.COLUMNS],
                             [row[c] for c in self.COLUMNS])

    def test_a_row_built_from_posts_alone_has_none(self):
        self.bot.add(*[post() for _ in range(5)])
        row = self.province(self.run_batch())
        self.assertEqual([row[c] for c in self.COLUMNS], [None, None, None])


class LastSampleTests(BatchCase):
    def newest(self):
        return datetime.fromisoformat(self.province(self.run_batch())["last_sample_at"])

    def test_the_newest_of_listings_and_posts(self):
        self.prop.listing_rows = [listed(age=60) for _ in range(3)]
        self.bot.add(*[post(ppsm=130_000, age=5) for _ in range(2)])
        self.assertEqual(self.newest(), noon(5))
        self.prop.listing_rows.append(listed(age=2))
        self.assertEqual(self.newest(), noon(2))

    def test_a_post_that_was_filtered_out_does_not_date_the_row(self):
        self.prop.listing_rows = [listed(age=20) for _ in range(3)]
        self.bot.add(post(age=1),  # a copy of a listing
                     post(ppsm=2_000_000, age=1),  # out of bounds
                     post(ppsm=130_000, age=1, match="likely_duplicate"))
        self.assertEqual(self.newest(), noon(20))

    def test_every_row_is_dated_and_an_old_one_is_downgraded(self):
        self.bot.add(*[post(age=100) for _ in range(50)])
        rows = self.run_batch()
        self.assertEqual({r["quality_grade"] for r in rows.values()}, {"C"})
        self.assertEqual({r["last_sample_at"] for r in rows.values()}, {noon(100).isoformat()})
        self.bot.add(post(age=90))
        self.assertEqual({r["quality_grade"] for r in self.run_batch().values()}, {"A"})


class LockTests(BatchCase):
    def setUp(self):
        super().setUp()
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.bot.add(*[post(ppsm=130_000) for _ in range(5)])

    def test_the_lock_comes_before_the_first_read_in_every_mode(self):
        for argv, bot in (((), True), (("--skip-posts",), True), ((), False)):
            with self.subTest(argv=argv, bot=bot):
                self.events.clear()
                self.run_batch(*argv, bot=bot)
                statements = [e for e in self.events if e[0] != "connect"]
                self.assertEqual(statements[0][0], "prop")
                self.assertIn("pg_try_advisory_lock", statements[0][1])

    def test_it_is_held_past_the_backfill_commits_until_the_stats_are_committed(self):
        self.prop.backfill_rows = [("11111111-1111-1111-1111-111111111111", *POINT_A)]
        self.prop.seed("h3_9:gone")  # so that the run has something to delete
        self.run_batch()
        trail = [(kind, " ".join((sql or "").split())) for kind, sql, _ in self.prop.log]
        def at(text):
            return next(i for i, (_, sql) in enumerate(trail) if text in sql)
        unlock = at("pg_advisory_unlock")
        self.assertGreater(unlock, at("DELETE FROM public.micro_zone_stats"))
        self.assertIn(("commit", ""), trail[at("DELETE FROM public.micro_zone_stats"):unlock])
        self.assertIsNone(self.prop.lock.holder)

    def test_an_overlapping_run_reads_and_writes_nothing_and_revives_no_row(self):
        gone = [listed(point=POINT_B) for _ in range(3)]
        self.prop.listing_rows += gone
        self.run_batch("--skip-posts")
        refused = []

        def second_run():
            # The listings behind POINT_B vanish while the first run is under way.
            other = PropDb([], lock=self.prop.lock, stats_db=self.prop.db)
            other.listing_rows = [listed() for _ in range(3)]
            first, self.prop = self.prop, other
            try:
                self.run_batch("--skip-posts", "--force-delete")
            except RuntimeError as error:
                refused.append((error, other))
            finally:
                self.prop = first

        self.prop.on_listings_read = second_run
        self.run_batch("--skip-posts")
        self.prop.on_listings_read = None

        self.assertEqual(len(refused), 1)
        error, other = refused[0]
        self.assertIn("lock", str(error))
        self.assertEqual(len(other.statements()), 1, other.statements())
        # The next run, with the lock free, drops POINT_B and it stays dropped.
        self.prop.listing_rows = [listed() for _ in range(3)]
        rows = self.run_batch("--skip-posts", "--force-delete")
        self.assertNotIn("district:2002", {k[0] for k in rows})

    def test_an_error_releases_the_lock_after_rolling_back(self):
        for bot in (True, False):
            with self.subTest(bot=bot):
                self.fresh()

                def fail():
                    raise ValueError("read failed")

                self.prop.on_listings_read = fail
                with self.assertRaisesRegex(ValueError, "read failed"):
                    self.run_batch(bot=bot)
                kinds = [kind if not sql else sql for kind, sql, _ in self.prop.log]
                unlock = next(i for i, s in enumerate(kinds) if "pg_advisory_unlock" in s)
                self.assertIn("rollback", kinds[:unlock])
                self.assertIsNone(self.prop.lock.holder)

    def test_a_failed_release_does_not_hide_the_first_error(self):
        def fail():
            self.prop.broken = True
            raise ValueError("read failed")

        self.prop.on_listings_read = fail
        with self.assertRaisesRegex(ValueError, "read failed"), self.assertLogs(level="WARNING"):
            self.run_batch()

    def test_a_transaction_pooler_connection_is_refused(self):
        self.prop.info = SimpleNamespace(port=6543)
        with self.assertRaisesRegex(RuntimeError, "6543"):
            self.run_batch()
        self.assertEqual(self.prop.statements(), [])
        self.assertEqual(self.bot.statements, [])

    def test_nothing_is_written_if_the_session_lost_the_lock(self):
        self.prop.lock_lost = True
        with self.assertRaisesRegex(RuntimeError, "lock"):
            self.run_batch()
        self.assertEqual([s for s in self.prop.writes() if "micro_zone" in s], [])


class StaleRowTests(BatchCase):
    def setUp(self):
        super().setUp()
        self.prop.listing_rows = [listed() for _ in range(3)]
        self.bot.add(*[post(ppsm=130_000, point=POINT_B) for _ in range(5)])

    def keys(self):
        return set(self.prop.rows())

    def test_a_zone_left_with_posts_only_is_recomputed_from_posts(self):
        self.prop.listing_rows += [listed(point=POINT_B) for _ in range(3)]
        before = self.run_batch()
        key = ("district:2002", 1, 1, MONTH)
        self.assertEqual(before[key]["propplus_sample_size"], 3)
        self.prop.listing_rows = [listed() for _ in range(3)]
        row = self.run_batch()[key]
        self.assertEqual((row["propplus_sample_size"], row["botmgr_sample_size"]), (0, 5))
        self.assertEqual(row["raw_median_ppsm"], 130_000)

    def test_rows_with_no_result_from_either_source_are_deleted_even_with_posts(self):
        self.prop.seed("h3_9:gone", botmgr=4)
        self.prop.seed("h3_9:older", month="2026-11-01", botmgr=4)
        self.run_batch()
        self.assertNotIn(("h3_9:gone", 1, 1, MONTH), self.keys())
        self.assertIn(("h3_9:older", 1, 1, "2026-11-01"), self.keys())

    def test_a_run_without_posts_neither_deletes_nor_overwrites_rows_that_hold_them(self):
        self.prop.listing_rows += [listed(point=POINT_B) for _ in range(3)]
        full = self.run_batch()
        self.prop.seed("h3_9:gone", botmgr=4)
        self.prop.listing_rows = [listed(ppsm=90_000) for _ in range(3)]
        for argv, bot in ((("--skip-posts",), True), ((), False)):
            with self.subTest(argv=argv, bot=bot):
                rows = self.run_batch(*argv, "--force-delete", bot=bot)
                self.assertIn(("h3_9:gone", 1, 1, MONTH), rows)
                holding_posts = {k: r for k, r in full.items() if r["botmgr_sample_size"]}
                self.assertTrue(holding_posts)
                for key, row in holding_posts.items():
                    self.assertEqual(rows[key], row)
                # A row built from listings alone is still recomputed.
                key = (base.cell(POINT_A, 9), 1, 1, MONTH)
                self.assertEqual(rows[key]["raw_median_ppsm"], 90_000)


class ProtectionTests(BatchCase):
    """A run of 3 condo listings at one point writes 5 rows for the pair (1, 1)."""

    def setUp(self):
        super().setUp()
        self.prop.listing_rows = [listed() for _ in range(3)]

    def seed(self, n, ptype=1, tx=1, **kwargs):
        for i in range(n):
            self.prop.seed(f"h3_9:old{ptype}{tx}-{i}", ptype=ptype, tx=tx, **kwargs)

    def old(self, rows, ptype=1, tx=1):
        return sum(k[0].startswith("h3_9:old") and k[1:3] == (ptype, tx) and k[3] == MONTH
                   for k in rows)

    def test_below_half_keeps_the_pairs_rows_and_warns_without_secrets(self):
        for argv, bot in (((), True), (("--skip-posts",), True), ((), False)):
            with self.subTest(argv=argv, bot=bot):
                self.fresh()
                self.prop.listing_rows = [listed() for _ in range(3)]
                self.seed(11)
                with self.assertLogs(level="WARNING") as logs:
                    rows = self.run_batch(*argv, bot=bot)
                self.assertEqual(self.old(rows), 11)
                self.assertEqual(len(rows), 16)  # the 5 new rows are still written
                self.assertEqual(self.exit_code, 3)
                text = "\n".join(logs.output)
                self.assertRegex(text, r"property_type_id=1 transaction_type_id=1.*\b5\b.*\b11\b")
                self.assertNotIn("secret", text)

    def test_exactly_half_deletes(self):
        self.seed(10)
        self.assertEqual(self.old(self.run_batch()), 0)
        self.assertEqual(self.exit_code, 0)

    def test_kept_rows_exit_3_after_the_commit_and_the_unlock(self):
        self.seed(11)
        self.seed(4, tx=2)
        with self.assertRaises(SystemExit) as stopped, \
                mock.patch.dict(os.environ, {"SUPABASE_DB_URL_SERVICE": PROP_URL}, clear=True), \
                mock.patch("psycopg.connect", self.connect), \
                mock.patch.object(mz, "datetime", FixedClock), \
                self.assertLogs(level="WARNING"):
            mz.main([])
        self.assertEqual(stopped.exception.code, 3)
        self.assertEqual(mz.EXIT_OLD_ROWS_KEPT, 3)
        trail = [sql or kind for kind, sql, _ in self.prop.log]
        last_write = max(i for i, sql in enumerate(trail) if "micro_zone_stats" in sql)
        self.assertIn("commit", trail[last_write:])
        self.assertNotIn("rollback", trail[last_write:trail.index("commit", last_write)])
        self.assertIsNone(self.prop.lock.holder)
        self.assertIn(("province:10", 1, 1, MONTH), self.prop.rows())

    def test_the_count_is_taken_before_this_runs_rows_are_added(self):
        self.seed(9)
        self.assertEqual(self.old(self.run_batch()), 0)
        self.seed(6)  # 11 rows now stored against 5 new
        self.assertEqual(self.old(self.run_batch()), 6)

    def test_a_pair_that_vanished_is_kept_while_the_others_are_cleaned(self):
        self.seed(1)
        self.seed(4, tx=2)
        self.seed(3, ptype=2)
        self.seed(2, tx=2, month="2026-11-01")
        with self.assertLogs(level="WARNING") as logs:
            rows = self.run_batch()
        self.assertEqual((self.old(rows), self.old(rows, tx=2), self.old(rows, ptype=2)),
                         (0, 4, 3))
        text = "\n".join(logs.output)
        self.assertRegex(text, r"property_type_id=1 transaction_type_id=2.*\b0\b.*\b4\b")
        self.assertRegex(text, r"property_type_id=2 transaction_type_id=1.*\b0\b.*\b3\b")
        self.assertNotIn("property_type_id=1 transaction_type_id=1", text)

    def test_force_delete_overrides_the_protection(self):
        self.seed(11)
        self.seed(4, tx=2)
        rows = self.run_batch("--force-delete")
        self.assertEqual((self.old(rows), self.old(rows, tx=2), len(rows)), (0, 0, 5))
        self.assertEqual(self.exit_code, 0)

    def test_an_empty_result_keeps_the_month_unless_forced(self):
        self.prop.listing_rows = []
        self.seed(2)
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.old(self.run_batch()), 2)
        self.assertEqual(self.exit_code, 3)
        self.assertEqual(self.run_batch("--force-delete"), {})
        self.assertEqual(self.exit_code, 0)


if __name__ == "__main__":
    unittest.main()
