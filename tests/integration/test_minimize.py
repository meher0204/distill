from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from distill.cli import main
from distill.runner import run_experiment
from tests.integration.test_docker_replay import docker_available


@unittest.skipUnless(docker_available(), "Docker engine is unavailable")
class DockerMinimizeIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.history = self.root / "history.txt"
        self.output = self.root / "reduced.txt"
        self.cache = self.root / "cache.sqlite3"
        self.logs = self.root / "logs"

    def run_minimize(self, verification: str, output: Path | None = None) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        arguments = [
            "minimize", "--history", str(self.history), "--verify", verification,
            "--output", str(output or self.output), "--yes", "--network", "disabled",
            "--timeout", "30", "--image", "debian:bookworm-slim",
            "--cache-path", str(self.cache), "--log-dir", str(self.logs),
        ]
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_reduces_history_and_publishes_output(self) -> None:
        self.history.write_text(
            "touch /tmp/distill-required\ntrue\nprintf noise > /tmp/distill-noise\n",
            encoding="utf-8",
        )
        code, output, error = self.run_minimize("test -f /tmp/distill-required")
        self.assertEqual(code, 0, error)
        self.assertTrue(self.output.exists())
        self.assertIn("COMPLETE 1-MINIMAL", output)
        self.assertIn("Output:", output)
        self.assertNotIn("distill-noise", self.output.read_text(encoding="utf-8"))

    def test_history_already_1_minimal(self) -> None:
        self.history.write_text("mkdir -p /tmp/distill-dir\ntouch /tmp/distill-dir/file\n", encoding="utf-8")
        code, output, error = self.run_minimize("test -f /tmp/distill-dir/file")
        self.assertEqual(code, 0, error)
        self.assertEqual(self.output.read_text(encoding="utf-8"), self.history.read_text(encoding="utf-8"))
        self.assertIn("COMPLETE 1-MINIMAL", output)

    def test_empty_candidate_can_pass(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        code, output, error = self.run_minimize("true")
        self.assertEqual(code, 0, error)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "")
        self.assertIn("Reduced command count: 0", output)

    def test_original_baseline_failure_stops_without_output(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        code, _, error = self.run_minimize("false")
        self.assertEqual(code, 1)
        self.assertIn("ORIGINAL HISTORY FAILED VERIFICATION", error)
        self.assertFalse(self.output.exists())

    def test_eligible_candidate_cache_reuse_is_reported(self) -> None:
        history = "touch /tmp/distill-cache-required\ntrue\n"
        oracle = "test -f /tmp/distill-cache-required"
        # Precompute and cache the exact empty candidate's verified failure.
        seed = run_experiment(
            history="", verification_command=oracle, timeout_seconds=30,
            network_enabled=False, image="debian:bookworm-slim", log_dir=self.logs,
            cache_path=self.cache,
        )
        self.assertFalse(seed.passed)
        self.assertTrue(seed.verified)
        self.assertTrue(seed.cleanup_succeeded)
        self.assertFalse(seed.cache_hit)
        self.history.write_text(history, encoding="utf-8")
        code, output, error = self.run_minimize(oracle)
        self.assertEqual(code, 0, error)
        self.assertIn("Cache hits: 1", output)

    def test_output_publication_and_existing_destination_protection(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        code, _, error = self.run_minimize("true")
        self.assertEqual(code, 0, error)
        existing = self.root / "existing.txt"
        existing.write_text("preserve me", encoding="utf-8")
        code, _, error = self.run_minimize("true", existing)
        self.assertEqual(code, 2)
        self.assertIn("already exists", error)
        self.assertEqual(existing.read_text(encoding="utf-8"), "preserve me")


if __name__ == "__main__":
    unittest.main()
