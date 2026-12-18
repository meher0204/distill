from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

from distill import cli
from distill.cache import CacheError
from distill.replay import ReplayResult


class CliTests(unittest.TestCase):
    def test_non_interactive_execution_requires_yes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory) / "history.txt"
            history.write_text("echo hello\n", encoding="utf-8")
            with patch("distill.cli.sys.stdin.isatty", return_value=False), patch("distill.cli.run_experiment") as run_replay:
                result = cli.main(["replay", "--history", str(history), "--verify", "true"])
        self.assertEqual(result, 2)
        run_replay.assert_not_called()

    def test_yes_confirms_and_passes_limits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory) / "history.txt"
            history.write_text("echo hello\n", encoding="utf-8")
            expected = ReplayResult(True, 0, False, Path("run.log"), 0.1, cleanup_succeeded=True)
            with patch("distill.cli.run_experiment", return_value=expected) as run_replay:
                result = cli.main(
                    [
                        "replay", "--history", str(history), "--verify", "true", "--yes",
                        "--max-output-bytes", "1024", "--max-log-bytes", "4096",
                    ]
                )
        self.assertEqual(result, 0)
        self.assertEqual(run_replay.call_args.kwargs["max_output_bytes"], 1024)
        self.assertEqual(run_replay.call_args.kwargs["max_log_bytes"], 4096)
        self.assertTrue(run_replay.call_args.kwargs["cache_enabled"])

    def test_invalid_limits_and_user_are_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            cli.main(["replay", "--history", "x", "--verify", "true", "--max-output-bytes", "0"])
        with self.assertRaises(SystemExit):
            cli.main(["replay", "--history", "x", "--verify", "true", "--container-user", "root"])

    def test_cache_clear_reports_number_removed(self) -> None:
        with patch("distill.cli.ResultCache") as cache_type:
            cache_type.return_value.clear.return_value = 3
            result = cli.main(["cache", "clear", "--cache-path", "cache.sqlite3"])
        self.assertEqual(result, 0)
        cache_type.assert_called_once()

    def test_cache_clear_reports_cache_errors(self) -> None:
        with patch("distill.cli.ResultCache", side_effect=CacheError("invalid cache")):
            result = cli.main(["cache", "clear", "--cache-path", "cache.sqlite3"])
        self.assertEqual(result, 2)


class MinimizeCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.history = self.root / "history.txt"
        self.output = self.root / "reduced.txt"

    def tearDown(self) -> None:
        self.directory.cleanup()

    @staticmethod
    def passing_result(*, cache_hit: bool = False) -> ReplayResult:
        return ReplayResult(
            passed=True,
            exit_code=0,
            timed_out=False,
            log_path=Path("run.log"),
            duration_seconds=0.1,
            cleanup_succeeded=True,
            verified=True,
            cache_hit=cache_hit,
        )

    def invoke(self, *extra: str) -> int:
        return cli.main([
            "minimize", "--history", str(self.history), "--verify", "true",
            "--output", str(self.output), "--yes", "--network", "disabled",
            "--cache-path", str(self.root / "cache.sqlite3"), *extra,
        ])

    def test_parser_documents_default_experiment_limit(self) -> None:
        args = cli._parser().parse_args([
            "minimize", "--history", "in", "--verify", "true", "--output", "out"
        ])
        self.assertEqual(args.max_experiments, 1000)
        self.assertIn("default: 1000", cli._parser().format_help() + " " +
                      cli._parser()._subparsers._group_actions[0].choices["minimize"].format_help())

    def test_invalid_experiment_limit_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            cli.main([
                "minimize", "--history", "in", "--verify", "true", "--output", "out",
                "--max-experiments", "-1",
            ])

    def test_baseline_is_fresh_and_bypasses_cache(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        with patch("distill.cli.run_experiment", return_value=self.passing_result()) as runner:
            self.assertEqual(self.invoke(), 0)
        self.assertFalse(runner.call_args_list[0].kwargs["cache_enabled"])
        self.assertEqual(len(runner.call_args_list), 2)
        self.assertTrue(runner.call_args_list[1].kwargs["cache_enabled"])

    def test_cached_baseline_cannot_qualify_as_original_verification(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        with patch("distill.cli.run_experiment", return_value=self.passing_result(cache_hit=True)) as runner:
            result = self.invoke()
        self.assertEqual(result, 2)
        runner.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_candidate_execution_uses_cache_and_counts_cache_hit(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        with patch("distill.cli.run_experiment", side_effect=[
            self.passing_result(), self.passing_result(cache_hit=True)
        ]) as runner, redirect_stdout(StringIO()) as stdout:
            result = self.invoke()
        self.assertEqual(result, 0)
        self.assertTrue(runner.call_args_list[1].kwargs["cache_enabled"])
        self.assertIn("Cache hits: 1", stdout.getvalue())

    def test_network_enabled_candidates_still_request_runner_cache_policy(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        with patch("distill.cli.run_experiment", side_effect=[
            self.passing_result(), self.passing_result()
        ]) as runner:
            self.assertEqual(self.invoke("--network", "enabled"), 0)
        self.assertTrue(runner.call_args_list[1].kwargs["network_enabled"])
        self.assertTrue(runner.call_args_list[1].kwargs["cache_enabled"])

    def test_noninteractive_confirmation_refuses_without_yes(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        with patch("distill.cli.sys.stdin.isatty", return_value=False), patch(
            "distill.cli.run_experiment"
        ) as runner:
            result = cli.main([
                "minimize", "--history", str(self.history), "--verify", "true",
                "--output", str(self.output),
            ])
        self.assertEqual(result, 2)
        runner.assert_not_called()

    def test_experiment_limit_never_publishes_output(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        with patch("distill.cli.run_experiment", return_value=self.passing_result()), redirect_stderr(StringIO()) as stderr:
            result = self.invoke("--max-experiments", "0")
        self.assertEqual(result, 2)
        self.assertFalse(self.output.exists())
        self.assertIn("EXPERIMENT LIMIT REACHED", stderr.getvalue())

    def test_existing_destination_is_protected_before_execution(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        self.output.write_text("keep\n", encoding="utf-8")
        with patch("distill.cli.run_experiment") as runner:
            result = self.invoke()
        self.assertEqual(result, 2)
        runner.assert_not_called()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "keep\n")

    def test_output_resolving_to_input_is_rejected_without_modifying_history(self) -> None:
        original = "true\n"
        self.history.write_text(original, encoding="utf-8")
        with patch("distill.cli.run_experiment") as runner:
            result = cli.main([
                "minimize", "--history", str(self.history), "--verify", "true",
                "--output", str(self.history.parent / "." / self.history.name), "--yes",
            ])
        self.assertEqual(result, 2)
        runner.assert_not_called()
        self.assertEqual(self.history.read_text(encoding="utf-8"), original)

    def test_read_minimize_history_preserves_crlf_endings(self) -> None:
        original = b"true\r\n\r\nprintf done\r\n"
        self.history.write_bytes(original)
        history, command_count = cli._read_minimize_history(self.history)
        self.assertEqual(history, original.decode("utf-8"))
        self.assertEqual(command_count, 2)

    def test_atomic_publication_preserves_text_and_creates_new_file(self) -> None:
        text = "\r\n  true\r\n"
        cli._publish_output_exclusive(self.output, text)
        self.assertEqual(self.output.read_bytes(), text.encode("utf-8"))
        self.assertEqual(list(self.root.glob(".reduced.txt.distill-*")), [])

    def test_atomic_publication_failure_does_not_replace_destination(self) -> None:
        self.output.write_text("existing", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            cli._publish_output_exclusive(self.output, "new")
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing")
        self.assertEqual(list(self.root.glob(".reduced.txt.distill-*")), [])

    def test_cli_reports_publication_failure_without_claiming_saved_output(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        with patch("distill.cli.run_experiment", side_effect=[
            self.passing_result(), self.passing_result()
        ]), patch("distill.cli._publish_output_exclusive", side_effect=OSError("disk full")), redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
            result = self.invoke()
        self.assertEqual(result, 2)
        self.assertIn("OUTPUT PUBLICATION FAILED", stderr.getvalue())
        self.assertNotIn("Output:", stdout.getvalue())

    def test_incomplete_candidate_never_publishes_output(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        incomplete = ReplayResult(
            passed=False, exit_code=None, timed_out=True, log_path=Path("run.log"),
            duration_seconds=1, cleanup_succeeded=True, verified=False,
        )
        with patch("distill.cli.run_experiment", side_effect=[self.passing_result(), incomplete]):
            result = self.invoke()
        self.assertEqual(result, 2)
        self.assertFalse(self.output.exists())

    def test_failed_baseline_stops_before_candidate_and_output(self) -> None:
        self.history.write_text("true\n", encoding="utf-8")
        failed = ReplayResult(
            passed=False, exit_code=1, timed_out=False, log_path=Path("run.log"),
            duration_seconds=1, cleanup_succeeded=True, error="Verification command failed with exit code 1",
            verified=True,
        )
        with patch("distill.cli.run_experiment", return_value=failed) as runner:
            result = self.invoke()
        self.assertEqual(result, 1)
        runner.assert_called_once()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
