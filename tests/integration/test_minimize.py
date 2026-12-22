from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from distill.cli import main
from distill.replay import ReplayResult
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

    def run_minimize(
        self,
        verification: str,
        output: Path | None = None,
        *,
        timeout: int = 30,
        image: str = "debian:bookworm-slim",
        max_output_bytes: int = 16 * 1024,
    ) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        arguments = [
            "minimize", "--history", str(self.history), "--verify", verification,
            "--output", str(output or self.output), "--yes", "--network", "disabled",
            "--timeout", str(timeout), "--image", image,
            "--max-output-bytes", str(max_output_bytes),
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
            cache_path=self.cache, max_output_bytes=16 * 1024,
        )
        self.assertFalse(seed.passed)
        self.assertTrue(seed.verified)
        self.assertTrue(seed.cleanup_succeeded)
        self.assertFalse(seed.cache_hit)
        self.history.write_text(history, encoding="utf-8")
        code, output, error = self.run_minimize(oracle)
        self.assertEqual(code, 0, error)
        self.assertIn(
            "Diagnostic summary: callbacks=3, cache_hits=1, memo_reuses=1, "
            "verified_passes=1, verified_oracle_failures=2, inconclusive=0",
            output,
        )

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

    def test_directory_dependency_keeps_setup_for_relative_commands(self) -> None:
        self.history.write_text(
            "cd /var/tmp\n"
            "mkdir -p distill-week4-directory\n"
            "cd distill-week4-directory\n"
            "touch marker\n"
            "printf noise > /var/tmp/distill-week4-directory-noise\n",
            encoding="utf-8",
        )
        code, output, error = self.run_minimize(
            "test -f /var/tmp/distill-week4-directory/marker"
        )
        self.assertEqual(code, 0, error)
        reduced = self.output.read_text(encoding="utf-8")
        self.assertIn("cd /var/tmp\n", reduced)
        self.assertIn("cd distill-week4-directory\n", reduced)
        self.assertIn("touch marker\n", reduced)
        self.assertNotIn("directory-noise", reduced)
        self.assertIn("COMPLETE 1-MINIMAL", output)

    def test_redundant_cd_tmp_is_removed_from_default_working_directory(self) -> None:
        self.history.write_text(
            "cd /tmp\n"
            "mkdir -p distill-week4-default-directory\n"
            "cd distill-week4-default-directory\n"
            "touch marker\n",
            encoding="utf-8",
        )
        code, _, error = self.run_minimize(
            "test -f /tmp/distill-week4-default-directory/marker"
        )
        self.assertEqual(code, 0, error)
        reduced = self.output.read_text(encoding="utf-8")
        self.assertNotIn("cd /tmp\n", reduced)
        self.assertIn("cd distill-week4-default-directory\n", reduced)
        self.assertIn("touch marker\n", reduced)

    def test_variable_export_dynamic_cd_and_relative_command_pass_in_docker(self) -> None:
        self.history.write_text(
            "mkdir -p /tmp/distill-week4-variable\n"
            "PROJECT_DIR=/tmp/distill-week4-variable\n"
            "export PROJECT_DIR\n"
            'cd "$PROJECT_DIR"\n'
            "mkdir -p build\n"
            "touch build/marker\n"
            "true\n",
            encoding="utf-8",
        )
        code, output, error = self.run_minimize(
            "test -f /tmp/distill-week4-variable/build/marker"
        )
        self.assertEqual(code, 0, error)
        reduced = self.output.read_text(encoding="utf-8")
        self.assertIn("PROJECT_DIR=/tmp/distill-week4-variable\n", reduced)
        self.assertIn('cd "$PROJECT_DIR"\n', reduced)
        self.assertIn("touch build/marker\n", reduced)
        self.assertIn("COMPLETE 1-MINIMAL", output)

    def test_bare_cd_retains_required_home_definition(self) -> None:
        self.history.write_text(
            "mkdir -p /tmp/distill-week4-home\n"
            "export HOME=/tmp/distill-week4-home\n"
            "cd\n"
            "mkdir -p output\n"
            "touch output/marker\n"
            "true\n",
            encoding="utf-8",
        )
        code, _, error = self.run_minimize("test -f /tmp/distill-week4-home/output/marker")
        self.assertEqual(code, 0, error)
        reduced = self.output.read_text(encoding="utf-8")
        self.assertIn("export HOME=/tmp/distill-week4-home\n", reduced)
        self.assertIn("cd\n", reduced)
        self.assertIn("touch output/marker\n", reduced)

    def test_cdpath_definition_is_retained_for_relative_directory_change(self) -> None:
        self.history.write_text(
            "mkdir -p /tmp/distill-week4-cdpath/project\n"
            "CDPATH=/tmp/distill-week4-cdpath\n"
            "export CDPATH\n"
            "cd project\n"
            "mkdir -p output\n"
            "touch output/marker\n"
            "true\n",
            encoding="utf-8",
        )
        code, _, error = self.run_minimize(
            "test -f /tmp/distill-week4-cdpath/project/output/marker"
        )
        self.assertEqual(code, 0, error)
        reduced = self.output.read_text(encoding="utf-8")
        self.assertIn("CDPATH=/tmp/distill-week4-cdpath\n", reduced)
        self.assertIn("cd project\n", reduced)
        self.assertIn("touch output/marker\n", reduced)

    def test_independent_command_is_removed(self) -> None:
        self.history.write_text(
            "touch /tmp/distill-week4-independent-required\n"
            "printf noise > /tmp/distill-week4-independent-noise\n"
            "true\n",
            encoding="utf-8",
        )
        code, _, error = self.run_minimize(
            "test -f /tmp/distill-week4-independent-required"
        )
        self.assertEqual(code, 0, error)
        reduced = self.output.read_text(encoding="utf-8")
        self.assertIn("independent-required", reduced)
        self.assertNotIn("independent-noise", reduced)

    def test_opaque_special_parameter_is_decided_by_real_oracle(self) -> None:
        self.history.write_text(
            "false\n"
            "printf '%s' \"$?\" > /tmp/distill-week4-status\n"
            "true\n",
            encoding="utf-8",
        )
        code, _, error = self.run_minimize(
            'test "$(cat /tmp/distill-week4-status)" = 1'
        )
        self.assertEqual(code, 0, error)
        reduced = self.output.read_text(encoding="utf-8")
        self.assertIn("false\n", reduced)
        self.assertIn('printf \'%s\' "$?"', reduced)
        self.assertNotIn("true\n", reduced)

    def test_final_sweep_removes_safe_record_from_a_dependency_group(self) -> None:
        self.history.write_text(
            "export DISTILL_WEEK4_FLAG=ready\n"
            "printf '%s' \"$DISTILL_WEEK4_FLAG\" > /tmp/distill-week4-unused\n"
            "printf '%s' \"$DISTILL_WEEK4_FLAG\" > /tmp/distill-week4-required\n"
            "true\n",
            encoding="utf-8",
        )
        code, _, error = self.run_minimize(
            "test \"$(cat /tmp/distill-week4-required)\" = ready"
        )
        self.assertEqual(code, 0, error)
        reduced = self.output.read_text(encoding="utf-8")
        self.assertIn("export DISTILL_WEEK4_FLAG=ready\n", reduced)
        self.assertIn("distill-week4-required", reduced)
        self.assertNotIn("distill-week4-unused", reduced)

    def test_published_output_preserves_blank_lines_order_and_crlf(self) -> None:
        self.history.write_bytes(
            b"cd /var/tmp\r\n\r\n"
            b"mkdir -p distill-week4-crlf\r\n"
            b"cd distill-week4-crlf\r\n"
            b"touch marker\r\n"
            b"true\r\n"
        )
        code, _, error = self.run_minimize(
            "test -f /var/tmp/distill-week4-crlf/marker"
        )
        self.assertEqual(code, 0, error)
        reduced = self.output.read_bytes()
        self.assertEqual(
            reduced,
            b"cd /var/tmp\r\n\r\n"
            b"mkdir -p distill-week4-crlf\r\n"
            b"cd distill-week4-crlf\r\n"
            b"touch marker\r\n",
        )
        self.assertNotIn(b"\n", reduced.replace(b"\r\n", b""))

    def test_timeout_baseline_does_not_publish_output(self) -> None:
        self.history.write_text("sleep 60\n", encoding="utf-8")
        code, _, error = self.run_minimize("true", timeout=2)
        self.assertEqual(code, 2, error)
        self.assertIn("INCOMPLETE BASELINE", error)
        self.assertFalse(self.output.exists())

    def test_missing_offline_image_is_an_infrastructure_failure_without_output(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        missing_image = f"debian:distill-missing-{uuid.uuid4().hex}"
        code, _, error = self.run_minimize("true", image=missing_image)
        self.assertEqual(code, 2, error)
        self.assertIn("INCOMPLETE BASELINE", error)
        self.assertFalse(self.output.exists())

    def test_output_limited_baseline_does_not_publish_output(self) -> None:
        self.history.write_text("yes x\n", encoding="utf-8")
        code, _, error = self.run_minimize("true", max_output_bytes=2048)
        self.assertEqual(code, 2, error)
        self.assertIn("INCOMPLETE BASELINE", error)
        self.assertFalse(self.output.exists())

    def test_unconfirmed_candidate_cleanup_does_not_publish_output(self) -> None:
        self.history.write_text("touch /tmp/distill-week4-cleanup\n", encoding="utf-8")
        real_run = run_experiment
        call_count = 0

        def run_then_unconfirmed_candidate(**options) -> ReplayResult:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return real_run(**options)
            return ReplayResult(
                passed=False,
                exit_code=None,
                timed_out=False,
                log_path=self.logs / "simulated-cleanup-uncertain.log",
                duration_seconds=0.1,
                cleanup_succeeded=False,
                error="Container cleanup failed or was unconfirmed.",
                verified=False,
            )

        arguments = [
            "minimize", "--history", str(self.history), "--verify",
            "test -f /tmp/distill-week4-cleanup", "--output", str(self.output),
            "--yes", "--network", "disabled", "--timeout", "30",
            "--image", "debian:bookworm-slim", "--cache-path", str(self.cache),
            "--log-dir", str(self.logs),
        ]
        with patch("distill.cli.run_experiment", side_effect=run_then_unconfirmed_candidate):
            code = main(arguments)
        self.assertEqual(code, 2)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
