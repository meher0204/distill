from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from distill.replay import replay


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(
            ["docker", "info"], capture_output=True, timeout=8, check=False
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@unittest.skipUnless(docker_available(), "Docker engine is unavailable")
class DockerReplayIntegrationTests(unittest.TestCase):
    def run_history(self, history: str, oracle: str, **options):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        replay_options = {
            "history": history,
            "verification_command": oracle,
            "timeout_seconds": 30,
            "network_enabled": False,
            "image": "debian:bookworm-slim",
            "log_dir": Path(directory.name),
            "max_output_bytes": 16 * 1024,
            "max_log_bytes": 64 * 1024,
        }
        replay_options.update(options)
        return replay(**replay_options)

    def test_cd_export_and_source_state_reach_oracle(self) -> None:
        result = self.run_history(
            "cd /tmp\nexport DISTILL_STATE=ready\nprintf 'DISTILL_SOURCE=ready\\n' > /tmp/state.env\nsource /tmp/state.env\nexport DISTILL_SOURCE\n",
            'test "$PWD" = /tmp && test "$DISTILL_STATE" = ready && test "$DISTILL_SOURCE" = ready',
        )
        self.assertTrue(result.passed, result.error or result.log_path.read_text(encoding="utf-8"))
        self.assertEqual(result.exit_code, 0)

    def test_exit_trap_cannot_turn_failing_oracle_into_pass(self) -> None:
        result = self.run_history("trap 'exit 0' EXIT\nreadonly distill_oracle_status=0\n", "false")
        self.assertFalse(result.passed)
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Verification command failed with exit code 1", result.error)

    def test_large_output_stops_at_configured_limit(self) -> None:
        result = self.run_history("yes x\n", "true", max_output_bytes=2048)
        self.assertTrue(result.output_limited)
        self.assertFalse(result.passed)

    def test_timeout_stops_replay_and_confirms_cleanup(self) -> None:
        result = self.run_history("sleep 60\n", "true", timeout_seconds=2)
        self.assertTrue(result.timed_out)
        self.assertFalse(result.passed)
        self.assertTrue(result.cleanup_succeeded, result.error)


if __name__ == "__main__":
    unittest.main()
