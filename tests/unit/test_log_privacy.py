from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from distill.cache import ResultCache
from distill.replay import (
    BoundedLog,
    ReplayError,
    _run_docker_streaming,
    _terminate_process_group,
    open_private_log,
    replay,
)
from distill.runner import ImageIdentity, run_experiment


class PrivateLogTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.image = ImageIdentity("debian:bookworm-slim", "sha256:image", "linux/arm64")

    @staticmethod
    def mode(path: Path) -> int:
        return path.stat().st_mode & 0o777

    def docker_responses(self, *, removal_failure=None):
        """Simulate the run, ownership inspection and ID-based removal sequence."""
        container_id = "a" * 64
        identity = None

        def respond(arguments, **kwargs):
            nonlocal identity
            if arguments[1] == "run":
                identity = arguments[arguments.index("--label") + 1].split("=", 1)[1]
                return subprocess.CompletedProcess(arguments, 0, container_id + "\n", "")
            if arguments[1] == "inspect":
                self.assertIsNotNone(identity)
                self.assertEqual(arguments[-1], container_id)
                return subprocess.CompletedProcess(arguments, 0, f"{container_id} {identity}\n", "")
            if arguments[1:3] == ["rm", "--force"]:
                self.assertIsNotNone(identity)
                self.assertEqual(arguments[-1], container_id)
                return removal_failure or subprocess.CompletedProcess(arguments, 0, container_id + "\n", "")
            self.fail(f"Unexpected Docker command: {arguments[1]}")

        return respond

    @staticmethod
    def successful_stream(arguments, *, timeout, input_text, log, max_output_bytes):
        marker = next(line for line in input_text.splitlines() if "DISTILL_ORACLE_RESULT_" in line)
        marker_id = marker.split("DISTILL_ORACLE_RESULT_", 1)[1].split("=", 1)[0]
        log.write_output(f"output\nDISTILL_ORACLE_RESULT_{marker_id}=0\n".encode(), max_output_bytes)
        return 0

    def experiment(self, log_dir: Path):
        return run_experiment(
            history="export SECRET=value\n", verification_command="true", timeout_seconds=30,
            network_enabled=False, image="debian:bookworm-slim", log_dir=log_dir,
            cache_path=self.root / "cache.sqlite3",
        )

    @staticmethod
    def fail_footer_write():
        original_write = BoundedLog.write

        def write(log, text, *, reserve_footer=True):
            if not reserve_footer:
                raise ReplayError("footer disk full")
            return original_write(log, text, reserve_footer=reserve_footer)

        return patch.object(BoundedLog, "write", autospec=True, side_effect=write)

    def test_fresh_and_cached_logs_are_private_under_both_umasks(self) -> None:
        for mask in (0o022, 0o777):
            with self.subTest(mask=oct(mask)):
                log_dir = self.root / f"logs-{mask:o}" / "nested" / "logs"
                previous = os.umask(mask)
                try:
                    with patch("distill.runner.resolve_image", return_value=self.image), patch(
                        "distill.replay._run_docker", side_effect=self.docker_responses()
                    ), patch("distill.replay._run_docker_streaming", side_effect=self.successful_stream) as stream:
                        fresh = self.experiment(log_dir)
                        cached = self.experiment(log_dir)
                finally:
                    os.umask(previous)
                self.assertTrue(fresh.passed, fresh.error)
                self.assertTrue(cached.cache_hit)
                stream.assert_called_once()
                for directory in (log_dir.parent.parent, log_dir.parent, log_dir):
                    self.assertEqual(self.mode(directory), 0o700)
                for path in (fresh.log_path, cached.log_path):
                    self.assertEqual(self.mode(path), 0o600)
                contents = fresh.log_path.read_text(encoding="utf-8")
                for text in ("export SECRET=value", "Verification command:\ntrue", "output", "Result: PASS", "Cleanup succeeded: True"):
                    self.assertIn(text, contents)
                self.assertIn("CACHED PASS", cached.log_path.read_text(encoding="utf-8"))
                ResultCache(self.root / "cache.sqlite3").clear()

    def test_existing_directory_permissions_are_unchanged(self) -> None:
        directory = self.root / "shared"
        directory.mkdir()
        directory.chmod(0o755)
        with open_private_log(directory / "new.log"):
            pass
        self.assertEqual(self.mode(directory), 0o755)
        self.assertEqual(self.mode(directory / "new.log"), 0o600)

    def test_existing_file_and_symlinks_are_never_overwritten(self) -> None:
        target = self.root / "target"
        target.write_text("keep", encoding="utf-8")
        target.chmod(0o644)
        link = self.root / "link"
        link.symlink_to(target)
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "missing")
        for path in (target, link, dangling):
            with self.subTest(path=path), self.assertRaises(ReplayError):
                open_private_log(path)
        self.assertEqual(target.read_text(encoding="utf-8"), "keep")
        self.assertEqual(self.mode(target), 0o644)
        self.assertFalse((self.root / "missing").exists())

    def test_symlinked_log_directory_is_rejected(self) -> None:
        actual = self.root / "actual"
        actual.mkdir()
        link = self.root / "link"
        link.symlink_to(actual, target_is_directory=True)
        with self.assertRaisesRegex(ReplayError, "symbolic link"):
            open_private_log(link / "new.log")
        self.assertEqual(list(actual.iterdir()), [])

    def test_failed_fchmod_closes_descriptor(self) -> None:
        real_close = os.close
        with patch("distill.replay.os.fchmod", side_effect=OSError("permission denied")), patch(
            "distill.replay.os.close", wraps=real_close
        ) as close:
            with self.assertRaisesRegex(ReplayError, "Could not create private log"):
                open_private_log(self.root / "new.log")
        close.assert_called_once()
        with self.assertRaises(OSError):
            os.fstat(close.call_args.args[0])

    def test_log_initialization_failure_stops_before_docker(self) -> None:
        with patch("distill.replay.open_private_log", side_effect=ReplayError("log unavailable")), patch(
            "distill.replay._run_docker"
        ) as docker:
            with self.assertRaisesRegex(ReplayError, "log unavailable"):
                replay(history="true\n", verification_command="true", timeout_seconds=30,
                       network_enabled=False, image="debian", log_dir=self.root)
        docker.assert_not_called()

    def test_header_limit_uses_original_descriptor_for_failure_log(self) -> None:
        with patch("distill.replay.open_private_log", wraps=open_private_log) as create, patch(
            "distill.replay._run_docker"
        ) as docker:
            result = replay(history="x" * 3000, verification_command="true", timeout_seconds=30,
                            network_enabled=False, image="debian", log_dir=self.root, max_log_bytes=4096)
        self.assertFalse(result.passed)
        self.assertIn("failed before execution", result.log_path.read_text(encoding="utf-8"))
        create.assert_called_once()
        docker.assert_not_called()

    def test_flush_and_close_errors_are_reported(self) -> None:
        file = Mock()
        file.closed = False
        file.flush.side_effect = OSError("flush failed")
        with patch("distill.replay.open_private_log", return_value=file):
            log = BoundedLog(self.root / "log", 8192)
            with self.assertRaisesRegex(ReplayError, "flush failed"):
                log.finish("footer")
        file.close.assert_called_once()

        file = Mock()
        file.closed = False
        file.close.side_effect = OSError("close failed")
        with patch("distill.replay.open_private_log", return_value=file):
            log = BoundedLog(self.root / "log", 8192)
            with self.assertRaisesRegex(ReplayError, "close failed"):
                log.finish("footer")

    def test_footer_write_and_close_failures_are_both_reported(self) -> None:
        file = Mock()
        file.closed = False
        file.write.side_effect = OSError("write failed")
        file.close.side_effect = OSError("close failed")
        with patch("distill.replay.open_private_log", return_value=file):
            log = BoundedLog(self.root / "log", 8192)
            with self.assertRaises(ReplayError) as raised:
                log.finish("footer")
        file.close.assert_called_once()
        self.assertIn("write failed", str(raised.exception))
        self.assertIn("close failed", str(raised.exception))

    def test_cached_log_failure_does_not_return_cached_pass(self) -> None:
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.replay._run_docker", side_effect=self.docker_responses()
        ), patch("distill.replay._run_docker_streaming", side_effect=self.successful_stream):
            self.assertTrue(self.experiment(self.root / "logs").passed)
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.runner.open_private_log", side_effect=ReplayError("log unavailable")
        ), patch("distill.runner.replay") as execute:
            with self.assertRaisesRegex(ReplayError, "log unavailable"):
                self.experiment(self.root / "logs")
        execute.assert_not_called()

    def test_streaming_write_failure_terminates_client(self) -> None:
        log = Mock(spec=BoundedLog)
        log.write_output.side_effect = ReplayError("disk full")
        with patch("distill.replay._terminate_process_group", wraps=_terminate_process_group) as terminate:
            with self.assertRaisesRegex(ReplayError, "disk full"):
                _run_docker_streaming(
                    [sys.executable, "-c", "import os,time; os.write(1,b'x'); time.sleep(30)"],
                    timeout=5, input_text="", log=log, max_output_bytes=4096,
                )
        terminate.assert_called_once()
        self.assertIsNotNone(terminate.call_args.args[0].poll())

    def test_streaming_failure_cleans_container_and_is_not_cached(self) -> None:
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.replay._run_docker", side_effect=self.docker_responses()
        ) as docker, patch("distill.replay._run_docker_streaming", side_effect=ReplayError("disk full")):
            result = self.experiment(self.root / "logs")
        self.assertFalse(result.passed)
        self.assertFalse(result.verified)
        self.assertTrue(result.cleanup_succeeded)
        self.assertIn("disk full", result.error)
        self.assertEqual(docker.call_args_list[-1].args[0][:3], ["docker", "rm", "--force"])
        self.assertEqual(ResultCache(self.root / "cache.sqlite3").count(), 0)

    def test_streaming_cleanup_and_footer_failures_are_all_reported(self) -> None:
        cleanup_failure = subprocess.CompletedProcess(["docker", "rm"], 1, "", "daemon unavailable")
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.replay._run_docker", side_effect=self.docker_responses(removal_failure=cleanup_failure)
        ) as docker, patch("distill.replay._run_docker_streaming", side_effect=ReplayError("stream disk full")), \
            self.fail_footer_write():
            result = self.experiment(self.root / "logs")
        self.assertFalse(result.passed)
        self.assertFalse(result.verified)
        self.assertFalse(result.cleanup_succeeded)
        for message in ("stream disk full", "Container cleanup failed", "daemon unavailable", "footer disk full"):
            self.assertIn(message, result.error)
        self.assertEqual(docker.call_args_list[-1].args[0][:3], ["docker", "rm", "--force"])
        self.assertEqual(ResultCache(self.root / "cache.sqlite3").count(), 0)

    def test_footer_failure_cannot_pass_or_be_cached(self) -> None:
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.replay._run_docker", side_effect=self.docker_responses()
        ), patch("distill.replay._run_docker_streaming", side_effect=self.successful_stream), self.fail_footer_write():
            result = self.experiment(self.root / "logs")
        self.assertFalse(result.passed)
        self.assertFalse(result.verified)
        self.assertTrue(result.cleanup_succeeded)
        self.assertIn("footer disk full", result.error)
        self.assertEqual(ResultCache(self.root / "cache.sqlite3").count(), 0)


if __name__ == "__main__":
    unittest.main()
