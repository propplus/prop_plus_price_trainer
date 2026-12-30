"""The scheduled runner, run for real against a stub command. No batch is started.

The environment is replaced, so no database URL reaches the script, and the one
test of the default command puts a stub `uv` first on PATH.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run-micro-zone-scheduled.sh"

# Records each call's directory and arguments, then ends with STUB_STATUS.
STUB = """#!/bin/sh
printf '%s|%s\\n' "$(pwd -P)" "$*" >> "$STUB_CALLS"
exit "$STUB_STATUS"
"""


class ScheduledRunTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.calls = self.folder / "calls"

    def stub(self, name="batch"):
        path = self.folder / name
        path.write_text(STUB)
        path.chmod(0o755)
        return str(path)

    def run_script(self, *command, status=0, bash=("bash",), path="/usr/bin:/bin"):
        self.calls.unlink(missing_ok=True)
        return subprocess.run(
            [*bash, str(SCRIPT), *command],
            env={"PATH": path, "STUB_CALLS": str(self.calls), "STUB_STATUS": str(status)},
            cwd=self.folder, capture_output=True, text=True, timeout=30,
        )

    def called(self):
        return self.calls.read_text().splitlines()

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
        # 127 in a current bash; the 3.2 that macOS ships says 1.
        self.assertIn(done.returncode, (1, 126, 127))
        self.assertIn(f"FAILED (exit {done.returncode})", done.stderr)

    def test_one_call_and_no_force_delete_whatever_the_status_also_under_set_e(self):
        for bash in (("bash",), ("bash", "-e")):
            for status in (0, 1, 2, 3):
                with self.subTest(bash=bash, status=status):
                    done = self.run_script(
                        self.stub(), "--window-months", "9", status=status, bash=bash)
                    self.assertEqual(done.returncode, status)
                    self.assertEqual(self.called(), [f"{ROOT}|--window-months 9"])
                    # The status is still reported: `set -e` did not end the script early.
                    self.assertIn("micro-zone", done.stderr)

    def test_with_no_argument_it_runs_the_batch_once_from_the_repo(self):
        self.stub("uv")
        for status in (0, 1, 3):
            with self.subTest(status=status):
                done = self.run_script(status=status, path=f"{self.folder}:/usr/bin:/bin")
                self.assertEqual(done.returncode, status)
                self.assertEqual(self.called(), [f"{ROOT}|run python -m src.micro_zone_batch"])

    def test_it_can_be_started_directly(self):
        self.assertTrue(os.access(SCRIPT, os.X_OK))


if __name__ == "__main__":
    unittest.main()
