from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from distill import cli
from distill.replay import ReplayResult


class CliTests(unittest.TestCase):
    def test_non_interactive_execution_requires_yes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory) / "history.txt"
            history.write_text("echo hello\n", encoding="utf-8")
            with patch("distill.cli.sys.stdin.isatty", return_value=False), patch("distill.cli.replay") as run_replay:
                result = cli.main(["replay", "--history", str(history), "--verify", "true"])
        self.assertEqual(result, 2)
        run_replay.assert_not_called()

    def test_yes_confirms_and_passes_limits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory) / "history.txt"
            history.write_text("echo hello\n", encoding="utf-8")
            expected = ReplayResult(True, 0, False, Path("run.log"), 0.1, cleanup_succeeded=True)
            with patch("distill.cli.replay", return_value=expected) as run_replay:
                result = cli.main(
                    [
                        "replay", "--history", str(history), "--verify", "true", "--yes",
                        "--max-output-bytes", "1024", "--max-log-bytes", "4096",
                    ]
                )
        self.assertEqual(result, 0)
        self.assertEqual(run_replay.call_args.kwargs["max_output_bytes"], 1024)
        self.assertEqual(run_replay.call_args.kwargs["max_log_bytes"], 4096)

    def test_invalid_limits_and_user_are_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            cli.main(["replay", "--history", "x", "--verify", "true", "--max-output-bytes", "0"])
        with self.assertRaises(SystemExit):
            cli.main(["replay", "--history", "x", "--verify", "true", "--container-user", "root"])


if __name__ == "__main__":
    unittest.main()
