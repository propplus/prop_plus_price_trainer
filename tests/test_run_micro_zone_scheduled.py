"""The scheduled runner, run for real against a stub command. No batch is started.

The script is copied into a temporary folder and run there, so it can only read
the `.env` a test writes, never this checkout's. The environment is replaced, so
no database URL reaches it either. `uv` is the real one, offline, because it is
what reads the env file.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run-micro-zone-scheduled.sh"
UV = shutil.which("uv") or os.environ.get("UV")

VAR = "BOT_MGR_DB_URL_READONLY"
POSTS_URL = "postgresql://reader:posts-secret@bot.invalid:5432/db?sslmode=require&x=1"

# Records each call's directory, arguments and posts URL, then ends with STUB_STATUS.
RECORD = """printf '%s|%s\\n' "$(pwd -P)" "$*" >> "$STUB_CALLS"
printf '%s' "${BOT_MGR_DB_URL_READONLY-<unset>}" > "$STUB_CALLS.url"
exit "$STUB_STATUS"
"""
# In front of the real uv: the runner's own `uv run sh ...` goes through to it,
# the batch's call is recorded.
STUB_UV = '[ "$2" = sh ] && exec "$REAL_UV" "$@"\n' + RECORD


class RunnerCase(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(UV, "these tests need uv: it is what reads the env file")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.calls = self.folder / "calls"
        self.repo = self.folder / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        self.script = self.repo / "scripts" / SCRIPT.name
        shutil.copy2(SCRIPT, self.script)
        self.bin = self.folder / "bin"
        self.bin.mkdir()
        (self.bin / "uv").symlink_to(UV)

    def stub(self, name="batch", body=RECORD):
        path = self.folder / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        return str(path)

    def env_file(self, text, name=".env"):
        (self.repo / name).write_text(text)

    def run_script(self, *command, status=0, bash=("bash",), url=POSTS_URL, extra=None):
        """`url` is the posts URL in the runner's environment; None leaves it unset."""
        self.calls.unlink(missing_ok=True)
        env = {
            "PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.folder),
            "STUB_CALLS": str(self.calls), "STUB_STATUS": str(status), "REAL_UV": UV,
            "UV_NO_CONFIG": "1", "UV_OFFLINE": "1", "UV_PYTHON_DOWNLOADS": "never",
            "UV_PYTHON": sys.executable, "UV_CACHE_DIR": str(self.folder / "uv-cache"),
            **(extra or {}),
        }
        if url is not None:
            env[VAR] = url
        return subprocess.run(
            [*bash, str(self.script), *command],
            env=env, cwd=self.folder, capture_output=True, text=True, timeout=60,
        )

    def called(self):
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def given_url(self):
        return Path(f"{self.calls}.url").read_text()

    def assert_refused(self, done, status):
        self.assertEqual(done.returncode, status, done.stderr)
        self.assertEqual(self.called(), [])
        self.assertIn(f"FAILED (exit {status})", done.stderr)
        self.assertIn("the batch was not started", done.stderr)

    def assert_url_not_printed(self, done):
        output = done.stdout + done.stderr
        self.assertNotIn("posts-secret", output)
        self.assertNotIn("hush", output)  # on the lines uv cannot parse


class ScheduledRunTests(RunnerCase):
    def test_status_0_passes(self):
        done = self.run_script(self.stub(), status=0)
        self.assertEqual(done.returncode, 0)
        self.assertIn("OK", done.stderr)
        self.assertNotIn("FAILED", done.stderr)

    def test_status_3_is_recorded_as_committed_with_old_rows_and_stays_3(self):
        done = self.run_script(self.stub(), status=3)
        self.assertEqual(done.returncode, 3)
        self.assertRegex(done.stderr, r"COMMITTED.*old rows.*exit 3")
        self.assertNotIn("FAILED", done.stderr)

    def test_any_other_status_is_a_failure_and_is_passed_on(self):
        for status in (1, 2, 4, 137):
            with self.subTest(status=status):
                done = self.run_script(self.stub(), status=status)
                self.assertEqual(done.returncode, status)
                self.assertIn(f"FAILED (exit {status})", done.stderr)
                self.assertNotIn("COMMITTED", done.stderr)

    def test_a_missing_command_is_a_failure(self):
        done = self.run_script(str(self.folder / "absent"))
        # 127 in a current shell; the bash 3.2 that macOS ships may say 126.
        self.assertIn(done.returncode, (126, 127))
        self.assertIn(f"FAILED (exit {done.returncode})", done.stderr)

    def test_one_call_and_no_force_delete_whatever_the_status_also_under_set_e(self):
        for bash in (("bash",), ("bash", "-e")):
            for status in (0, 1, 2, 3):
                with self.subTest(bash=bash, status=status):
                    done = self.run_script(
                        self.stub(), "--window-months", "9", status=status, bash=bash)
                    self.assertEqual(done.returncode, status)
                    self.assertEqual(self.called(), [f"{self.repo}|--window-months 9"])
                    # The status is still reported: `set -e` did not end the script early.
                    self.assertIn("micro-zone", done.stderr)

    def test_with_no_argument_it_runs_the_batch_once_from_the_repo(self):
        (self.bin / "uv").unlink()
        self.stub("bin/uv", STUB_UV)
        for status in (0, 1, 3):
            with self.subTest(status=status):
                done = self.run_script(status=status)
                self.assertEqual(done.returncode, status, done.stderr)
                self.assertEqual(
                    self.called(), [f"{self.repo}|run python -m src.micro_zone_batch"])

    def test_it_can_be_started_directly(self):
        self.assertTrue(os.access(SCRIPT, os.X_OK))


class PostsUrlTests(RunnerCase):
    """No run without the posts URL, as the batch itself would get it."""

    def test_without_the_url_the_batch_is_not_started(self):
        done = self.run_script(self.stub(), url=None)
        self.assert_refused(done, 1)
        self.assertIn(f"{VAR} is missing or empty", done.stderr)

    def test_an_empty_variable_is_not_filled_from_the_env_file(self):
        # A variable that is set wins over the file even when empty: the batch gets "".
        for text in (None, f"{VAR}={POSTS_URL}\n"):
            with self.subTest(env_file=text is not None):
                if text:
                    self.env_file(text)
                done = self.run_script(self.stub(), url="")
                self.assert_refused(done, 1)
                self.assert_url_not_printed(done)

    def test_a_url_in_the_env_file_reaches_the_command(self):
        forms = {
            "plain": f"{VAR}={POSTS_URL}\n",
            "double quotes": f'{VAR}="{POSTS_URL}"\n',
            "single quotes": f"{VAR}='{POSTS_URL}'\n",
            "export": f"export {VAR}={POSTS_URL}\n",
            "trailing comment": f"{VAR}={POSTS_URL} # the reader\n",
            "CRLF": f"{VAR}={POSTS_URL}\r\nOTHER=1\r\n",
        }
        for case, text in forms.items():
            with self.subTest(case=case):
                self.env_file(text)
                done = self.run_script(self.stub(), url=None)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(self.given_url(), POSTS_URL)
                self.assert_url_not_printed(done)

    def test_a_batch_started_through_uv_reads_the_same_value(self):
        self.env_file(f"export {VAR}='{POSTS_URL}'\n")
        # The line `micro_zone_batch.main` uses to choose the URL.
        read = (f"import os, sys; got = os.environ.get('{VAR}') or None; "
                "sys.exit(0 if got == sys.argv[1] else 9)")
        done = self.run_script("uv", "run", "python", "-c", read, POSTS_URL, url=None)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_an_env_file_that_leaves_the_url_empty_is_refused(self):
        forms = {
            "nothing after =": f"{VAR}=\n",
            "double quotes": f'{VAR}=""\n',
            "single quotes": f"{VAR}=''\n",
            "only a comment": f"{VAR}= # {POSTS_URL}\n",
            "commented out": f"# {VAR}={POSTS_URL}\n",
            "export": f"export {VAR}=\n",
            "another name": f"{VAR}_OLD={POSTS_URL}\n",
        }
        for case, text in forms.items():
            with self.subTest(case=case):
                self.env_file(text)
                done = self.run_script(self.stub(), url=None)
                self.assert_refused(done, 1)
                self.assertIn("missing or empty", done.stderr)
                self.assert_url_not_printed(done)

    def test_the_environment_wins_over_the_env_file(self):
        self.env_file(f"{VAR}=\n")
        done = self.run_script(self.stub())
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.given_url(), POSTS_URL)
        self.assert_url_not_printed(done)

    def test_a_copy_of_the_example_env_file_works_once_the_url_is_filled_in(self):
        example = (ROOT / ".env.example").read_text()
        self.env_file(example)
        self.assert_refused(self.run_script(self.stub(), url=None), 1)
        self.env_file(example.replace(f"{VAR}=\n", f"{VAR}={POSTS_URL}\n"))
        done = self.run_script(self.stub(), url=None)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.given_url(), POSTS_URL)

    def test_an_env_file_that_cannot_be_read_in_full_is_refused_without_quoting_it(self):
        bad = "OTHER=two words hush\n"
        good = f"{VAR}={POSTS_URL}\n"
        forms = {"before the URL": bad + good, "after the URL": good + bad,
                 "open quote": good + 'OTHER="hush\n'}
        for case, text in forms.items():
            with self.subTest(case=case):
                self.env_file(text)
                for url in (None, POSTS_URL):
                    done = self.run_script(self.stub(), url=url)
                    self.assert_refused(done, 1)
                    self.assertIn("env file", done.stderr)
                    self.assert_url_not_printed(done)

    def test_tracing_the_script_does_not_print_the_url(self):
        # `bash -x`, and xtrace inherited through SHELLOPTS, which child shells take too.
        traced = {"bash -x": {"bash": ("bash", "-x")},
                  "SHELLOPTS": {"extra": {"SHELLOPTS": "xtrace"}}}
        unparsable = f"{VAR}={POSTS_URL.replace('@', ' x@')}\n"
        for way, options in traced.items():
            with self.subTest(way=way, case="a URL line uv cannot parse"):
                self.env_file(unparsable)
                done = self.run_script(self.stub(), url=None, **options)
                self.assertRegex(done.stderr, r"(?m)^\++ set ")  # tracing was on
                self.assert_url_not_printed(done)
                self.assert_refused(done, 1)
            for source, text, url in (("env file", f"{VAR}='{POSTS_URL}'\n", None),
                                      ("environment", "", POSTS_URL)):
                with self.subTest(way=way, case=f"URL from the {source}"):
                    self.env_file(text)
                    done = self.run_script(self.stub(), url=url, **options)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertEqual(self.given_url(), POSTS_URL)
                    self.assert_url_not_printed(done)

    def test_a_uv_that_cannot_run_starts_no_batch(self):
        done = self.run_script(self.stub(), extra={"UV_PYTHON": str(self.folder / "no-python")})
        self.assert_refused(done, 1)
        self.assertIn("uv run failed", done.stderr)
        self.assert_url_not_printed(done)

    def test_an_env_file_named_by_the_scheduler_is_the_one_read(self):
        self.env_file(f"{VAR}={POSTS_URL}\n", name="scheduler.env")
        done = self.run_script(self.stub(), url=None, extra={"UV_ENV_FILE": "scheduler.env"})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.given_url(), POSTS_URL)
        done = self.run_script(self.stub(), url=None, extra={"UV_ENV_FILE": "absent.env"})
        self.assert_refused(done, 1)

    def test_an_empty_uv_env_file_variable_means_the_repo_env_file_if_there_is_one(self):
        # Without a file: uv itself fails on an empty UV_ENV_FILE.
        done = self.run_script(self.stub(), extra={"UV_ENV_FILE": ""})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.env_file(f"{VAR}={POSTS_URL}\n")
        done = self.run_script(self.stub(), url=None, extra={"UV_ENV_FILE": ""})
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_an_env_file_uv_is_told_to_ignore_does_not_count(self):
        self.env_file(f"{VAR}={POSTS_URL}\n")
        done = self.run_script(self.stub(), url=None, extra={"UV_NO_ENV_FILE": "1"})
        self.assert_refused(done, 1)


class ManualFlagTests(RunnerCase):
    """--force-delete and --skip-posts are for a person, never for a schedule."""

    def test_both_flags_and_every_abbreviation_of_them_are_refused(self):
        # argparse takes any unambiguous prefix of a long flag.
        for flag in ("--force-delete", "--skip-posts"):
            for end in range(3, len(flag) + 1):
                for spelled in (flag[:end], f"{flag[:end]}=1"):
                    with self.subTest(spelled=spelled):
                        done = self.run_script(self.stub(), spelled)
                        self.assert_refused(done, 2)
                        self.assertIn(flag, done.stderr)

    def test_they_are_refused_anywhere_in_a_replacement_command(self):
        batch = ("uv", "run", "python", "-m", "src.micro_zone_batch")
        for command in (
            (*batch, "--skip-posts"),
            (*batch, "--window-months", "9", "--force-delete"),
            (self.stub(), "--window-months", "9", "--force"),
            ("--skip-posts",),
        ):
            with self.subTest(command=command):
                self.assert_refused(self.run_script(*command), 2)

    def test_other_flags_are_passed_on(self):
        flags = ("--window-months", "9", "--shrinkage-k=10", "--post-weight", "0.5",
                 "--backfill-batch-size", "100", "--frozen", "--")
        done = self.run_script(self.stub(), *flags)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.called(), [f"{self.repo}|{' '.join(flags)}"])


if __name__ == "__main__":
    unittest.main()
