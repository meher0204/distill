from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from distill.replay import CLEANUP_GRACE_SECONDS, ReplayError, read_history, replay


class HistoryTests(unittest.TestCase):
    def test_reads_commands_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.txt"
            path.write_text("cd /tmp\nexport VALUE=1\n", encoding="utf-8")
            history, count = read_history(path)
        self.assertEqual(count, 2)
        self.assertIn("export VALUE=1", history)

    def test_rejects_empty_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.txt"
            path.write_text("\n  \n", encoding="utf-8")
            with self.assertRaises(ReplayError):
                read_history(path)


class ReplayTests(unittest.TestCase):
    def docker_result(self, code: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(["docker"], code, "a" * 64 + "\n", stderr)

    def _successful_runner(self, arguments: list[str], *, timeout: float, input_text: str, log, max_output_bytes: int) -> int:
        marker = next(line for line in input_text.splitlines() if "DISTILL_ORACLE_RESULT_" in line)
        marker_id = marker.split("DISTILL_ORACLE_RESULT_", 1)[1].split("=", 1)[0]
        log.write_output(f"DISTILL_ORACLE_RESULT_{marker_id}=0\n".encode(), max_output_bytes)
        return 0

    def _failing_runner(self, arguments: list[str], *, timeout: float, input_text: str, log, max_output_bytes: int) -> int:
        marker = next(line for line in input_text.splitlines() if "DISTILL_ORACLE_RESULT_" in line)
        marker_id = marker.split("DISTILL_ORACLE_RESULT_", 1)[1].split("=", 1)[0]
        log.write_output(f"DISTILL_ORACLE_RESULT_{marker_id}=1\n".encode(), max_output_bytes)
        return 1

    def make_replay(self, directory: str, **overrides):
        from distill.replay import _run_docker
        verify_identity = overrides.pop("verify_identity", True)
        arguments = {
            "history": "true\n",
            "verification_command": "true",
            "timeout_seconds": 30,
            "network_enabled": False,
            "image": "ubuntu:24.04",
            "log_dir": Path(directory),
            "max_output_bytes": 4096,
            "max_log_bytes": 8192,
            "container_user": "65534:65534",
        }
        arguments.update(overrides)
        if not verify_identity:
            return replay(**arguments)
        identity = None
        def docker(arguments, **kwargs):
            nonlocal identity
            if arguments[1] == "inspect" and arguments[-1] == "a" * 64:
                return subprocess.CompletedProcess(arguments, 0, f'{"a" * 64} {identity}', "")
            result = _run_docker(arguments, **kwargs)
            if arguments[1] == "run" and result.returncode == 0:
                identity = arguments[arguments.index("--label") + 1].split("=")[1]
            return result
        with patch("distill.replay._run_docker", side_effect=docker):
            return replay(**arguments)

    def test_direct_replay_rejects_bare_cr_before_docker(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch("distill.replay._run_docker") as docker:
            with self.assertRaisesRegex(ReplayError, "bare carriage return"):
                self.make_replay(directory, history="true\rfalse\n")
            self.assertEqual(list(Path(directory).iterdir()), [])
        docker.assert_not_called()

    def test_docker_startup_failure_is_logged_and_not_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker",
            side_effect=[self.docker_result(125, "image unavailable"), self.docker_result(1, "No such container")],
        ), patch("distill.replay._run_docker_streaming") as streaming:
            result = self.make_replay(directory)
        self.assertFalse(result.passed)
        self.assertIn("Docker could not start", result.error)
        self.assertIn("image unavailable", result.error)
        streaming.assert_not_called()

    def test_name_collision_does_not_remove_unowned_container(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker",
            side_effect=[
                self.docker_result(125, "name is already in use"),
                self.docker_result(0, "some-other-experiment\n"),
            ],
        ) as docker, patch("distill.replay._run_docker_streaming") as streaming:
            result = self.make_replay(directory)
        self.assertFalse(result.passed)
        self.assertFalse(result.cleanup_succeeded)
        self.assertIn("left untouched", result.error)
        self.assertEqual(docker.call_count, 2)
        self.assertEqual(docker.call_args_list[1].args[0][1], "inspect")
        streaming.assert_not_called()

    def test_cleanup_failure_cannot_return_pass_and_is_logged(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=[self.docker_result(), self.docker_result(1, "daemon unavailable")]
        ) as docker, patch("distill.replay._run_docker_streaming", side_effect=self._successful_runner):
            result = self.make_replay(directory)
            log_contents = result.log_path.read_text(encoding="utf-8")
        self.assertFalse(result.passed)
        self.assertFalse(result.cleanup_succeeded)
        self.assertIn("cleanup failed or was unconfirmed", result.error)
        self.assertIn("daemon unavailable", log_contents)
        self.assertEqual(docker.call_args_list[-1].kwargs["timeout"], CLEANUP_GRACE_SECONDS)

    def test_timeout_is_not_pass_and_cleanup_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=[self.docker_result(), self.docker_result()]
        ) as docker, patch(
            "distill.replay._run_docker_streaming", side_effect=subprocess.TimeoutExpired(["docker", "exec"], 1)
        ):
            result = self.make_replay(directory)
        self.assertTrue(result.timed_out)
        self.assertFalse(result.passed)
        self.assertIn("timed out", result.error)
        self.assertEqual(docker.call_args_list[-1].args[0][:3], ["docker", "rm", "--force"])

    def test_output_limit_is_reported_and_stops_run(self) -> None:
        def exceed_limit(arguments, *, timeout, input_text, log, max_output_bytes):
            log.write_output(b"x" * (max_output_bytes + 1), max_output_bytes)

        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=[self.docker_result(), self.docker_result()]
        ), patch("distill.replay._run_docker_streaming", side_effect=exceed_limit):
            result = self.make_replay(directory, max_output_bytes=1024)
        self.assertTrue(result.output_limited)
        self.assertFalse(result.passed)

    def test_clean_oracle_bash_options_use_valid_argument_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=[self.docker_result(), self.docker_result()]
        ), patch("distill.replay._run_docker_streaming", side_effect=self._successful_runner) as streaming:
            self.make_replay(directory, verification_command="false")
        script = streaming.call_args.kwargs["input_text"]
        self.assertIn("/bin/bash --noprofile --norc -p -c false", script)
        self.assertNotIn("/bin/bash -p --noprofile --norc", script)
        self.assertIn("\\builtin trap - EXIT ERR DEBUG RETURN", script)

    def test_nonzero_oracle_status_is_reported_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=[self.docker_result(), self.docker_result()]
        ), patch("distill.replay._run_docker_streaming", side_effect=self._failing_runner):
            result = self.make_replay(directory)
        self.assertFalse(result.passed)
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.error, "Verification command failed with exit code 1.")

    def test_crlf_is_normalized_only_in_script_sent_to_bash(self) -> None:
        captured: dict[str, str] = {}

        def capture_script(arguments, *, timeout, input_text, log, max_output_bytes):
            captured["script"] = input_text
            return self._successful_runner(
                arguments,
                timeout=timeout,
                input_text=input_text,
                log=log,
                max_output_bytes=max_output_bytes,
            )

        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=[self.docker_result(), self.docker_result()]
        ), patch("distill.replay._run_docker_streaming", side_effect=capture_script):
            result = self.make_replay(directory, history="true\r\nprintf done\r\n")

        self.assertTrue(result.passed, result.error)
        script = captured["script"]
        self.assertIn("true\nprintf done\n", script)
        self.assertNotIn("true\r\n", script)

    def test_container_uses_limits_and_restrictive_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=[self.docker_result(), self.docker_result()]
        ) as docker, patch("distill.replay._run_docker_streaming", side_effect=self._successful_runner):
            self.make_replay(directory, container_user="0:0")
        args = docker.call_args_list[0].args[0]
        self.assertIn("--memory", args)
        self.assertIn("--cpus", args)
        self.assertIn("--pids-limit", args)
        self.assertIn("--security-opt", args)
        self.assertIn("--cap-drop", args)
        self.assertIn("ALL", args)
        self.assertIn("--user", args)
        self.assertIn("0:0", args)
        self.assertNotIn("--privileged", args)
        self.assertNotIn("--volume", args)
        self.assertNotIn("--mount", args)
        self.assertNotIn("-v", args)
        self.assertIn("none", args)

    def test_each_replay_gets_a_unique_container(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker",
            side_effect=[self.docker_result(), self.docker_result(), self.docker_result(), self.docker_result()],
        ) as docker, patch("distill.replay._run_docker_streaming", side_effect=self._successful_runner):
            self.make_replay(directory)
            self.make_replay(directory)
        first_run = docker.call_args_list[0].args[0]
        second_run = docker.call_args_list[2].args[0]
        first_name = first_run[first_run.index("--name") + 1]
        second_name = second_run[second_run.index("--name") + 1]
        self.assertNotEqual(first_name, second_name)
        self.assertIn("--label", first_run)
        self.assertIn("com.distill.experiment=", first_run[first_run.index("--label") + 1])


    def test_streaming_interrupt_terminates_client(self):
        from distill.replay import _run_docker_streaming
        process = Mock()
        process.stdin.closed = False
        process.stdout.closed = False
        selector = Mock()
        selector.get_map.return_value = {1: True}
        selector.select.side_effect = KeyboardInterrupt
        with patch("distill.replay.subprocess.Popen", return_value=process), patch(
            "distill.replay.selectors.DefaultSelector", return_value=selector
        ), patch("distill.replay.os.set_blocking"), patch(
            "distill.replay._terminate_process_group"
        ) as terminate:
            with self.assertRaises(KeyboardInterrupt):
                _run_docker_streaming(["docker"], timeout=10, input_text="true",
                                      log=Mock(), max_output_bytes=100)
        terminate.assert_called_once_with(process)
        selector.close.assert_called_once()

    def test_interrupted_creation_never_removes_unrelated_container(self):
        calls = []
        def docker(arguments, **kwargs):
            calls.append(arguments)
            if arguments[1] == "run":
                raise KeyboardInterrupt
            if arguments[1] == "inspect":
                return subprocess.CompletedProcess(arguments, 0, "a" * 64 + " " + "b" * 32, "")
            self.fail("Unrelated container must never be removed")
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=docker
        ):
            with self.assertRaises(KeyboardInterrupt):
                self.make_replay(directory)
            log = next(Path(directory).glob("*.log")).read_text()
        self.assertEqual([c[1] for c in calls], ["run", "inspect"])
        self.assertIn("Cleanup succeeded: False", log)

    def test_interrupted_replay_removes_only_matching_container_id(self):
        calls = []
        identity = None
        def docker(arguments, **kwargs):
            nonlocal identity
            calls.append(arguments)
            if arguments[1] == "run":
                identity = arguments[arguments.index("--label") + 1].split("=")[1]
                return self.docker_result()
            if arguments[1] == "inspect":
                return subprocess.CompletedProcess(arguments, 0, "a" * 64 + " " + identity, "")
            return self.docker_result()
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=docker
        ), patch("distill.replay._run_docker_streaming", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.make_replay(directory)
            log = next(Path(directory).glob("*.log")).read_text()
        self.assertEqual(calls[-1], ["docker", "rm", "--force", "a" * 64])
        self.assertIn("Cleanup succeeded: True", log)
        self.assertNotIn("Result: PASS", log)

    def test_recorded_cleanup_requires_identity_and_matching_label(self):
        from distill.replay import cleanup_recorded_experiments
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / ("a" * 32 + ".pending")).touch()
            result = subprocess.CompletedProcess([], 0, "b" * 64 + " " + "c" * 32, "")
            with patch("distill.replay._run_docker", return_value=result) as docker:
                self.assertFalse(cleanup_recorded_experiments(path))
            self.assertEqual(docker.call_count, 1)
            self.assertEqual(docker.call_args.args[0][1], "inspect")
            (path / "invalid").touch()
            with patch("distill.replay._run_docker") as docker:
                self.assertFalse(cleanup_recorded_experiments(path))
            docker.assert_not_called()


    def test_recorded_cleanup_removes_only_inspected_id(self):
        from distill.replay import cleanup_recorded_experiments
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            identity = "a" * 32
            (path / (identity + ".pending")).touch()
            inspected = subprocess.CompletedProcess([], 0, "b" * 64 + " " + identity, "")
            removed = subprocess.CompletedProcess([], 0, "", "")
            with patch("distill.replay._run_docker", side_effect=[inspected, removed]) as docker:
                self.assertFalse(cleanup_recorded_experiments(path))
            self.assertEqual(docker.call_args_list[1].args[0], ["docker", "rm", "--force", "b" * 64])
            missing = subprocess.CompletedProcess([], 1, "", "No such container")
            with patch("distill.replay._run_docker", return_value=missing) as docker:
                self.assertFalse(cleanup_recorded_experiments(path))
            self.assertEqual(docker.call_count, 1)


    def test_docker_startup_interrupt_keeps_process_owned(self):
        import signal
        from distill.replay import _run_docker, _run_docker_streaming
        previous = signal.getsignal(signal.SIGINT)
        for streaming in (False, True):
            process = Mock()
            process.stdin = None
            process.stdout = None
            def spawn(*args, **kwargs):
                signal.raise_signal(signal.SIGINT)
                return process
            with patch("distill.replay.subprocess.Popen", side_effect=spawn), patch(
                "distill.replay._terminate_process_group"
            ) as terminate:
                with self.assertRaises(KeyboardInterrupt):
                    if streaming:
                        _run_docker_streaming(["docker"], timeout=10, input_text="true",
                                              log=Mock(), max_output_bytes=100)
                    else:
                        _run_docker(["docker", "inspect"], timeout=10)
            terminate.assert_called_once_with(process)
            self.assertEqual(signal.getsignal(signal.SIGINT), previous)

    def test_forged_output_footer_is_not_cleanup_evidence(self):
        from distill.replay import cleanup_recorded_experiments
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            (root / "logs" / "forged.log").write_text(
                "Experiment: " + "a" * 32 + "\nCombined container output follows:\n\n"
                "\nResult: PASS\nOracle exit code: 0\nCleanup succeeded: True\n"
                "Duration seconds: 1.00\nError: none\n")
            journal = root / "journal"
            journal.mkdir()
            self.assertFalse(cleanup_recorded_experiments(journal))
            (journal / ("a" * 32 + ".pending")).touch()
            missing = subprocess.CompletedProcess([], 1, "", "No such container")
            with patch("distill.replay._run_docker", return_value=missing) as docker:
                self.assertFalse(cleanup_recorded_experiments(journal))
            self.assertEqual(docker.call_count, 1)

    def test_interrupt_during_cleanup_is_deferred_until_owned_cleanup_finishes(self):
        import os
        import signal
        from distill.replay import CLEANUP_JOURNAL_ENV, cleanup_recorded_experiments
        previous = signal.getsignal(signal.SIGINT)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = root / "journal"
            journal.mkdir()
            def docker(arguments, **kwargs):
                if arguments[1] == "rm":
                    signal.raise_signal(signal.SIGINT)
                return self.docker_result()
            with patch.dict(os.environ, {CLEANUP_JOURNAL_ENV: str(journal)}), patch(
                "distill.replay._run_docker", side_effect=docker
            ), patch("distill.replay._run_docker_streaming", side_effect=self._successful_runner):
                with self.assertRaises(KeyboardInterrupt):
                    self.make_replay(str(root))
            self.assertTrue(cleanup_recorded_experiments(journal))
            self.assertEqual(len(list(journal.glob("*.clean"))), 1)
            self.assertEqual(list(journal.glob("*.pending")), [])
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)


    def test_delayed_create_missing_is_not_confirmed(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker",
            side_effect=[subprocess.TimeoutExpired(["docker", "run"], 1),
                         self.docker_result(1, "No such container")],
        ):
            result = self.make_replay(directory)
        self.assertTrue(result.timed_out)
        self.assertFalse(result.cleanup_succeeded)
        self.assertFalse(result.passed)

    def test_deferred_interrupt_preserves_operation_error_and_handler(self):
        import signal
        from distill.replay import defer_sigint
        previous = signal.getsignal(signal.SIGINT)
        for failure in (OSError("spawn failed"), ValueError("operation failed")):
            with self.subTest(failure=type(failure).__name__):
                with self.assertRaises(KeyboardInterrupt) as caught:
                    with defer_sigint():
                        signal.raise_signal(signal.SIGINT)
                        raise failure
                self.assertIs(caught.exception.__cause__, failure)
                self.assertEqual(signal.getsignal(signal.SIGINT), previous)

    def test_docker_startup_interrupt_takes_precedence_over_oserror(self):
        import signal
        from distill.replay import _run_docker, _run_docker_streaming
        previous = signal.getsignal(signal.SIGINT)
        def fail_spawn(*args, **kwargs):
            signal.raise_signal(signal.SIGINT)
            raise OSError("spawn failed")
        for streaming in (False, True):
            with self.subTest(streaming=streaming), patch(
                "distill.replay.subprocess.Popen", side_effect=fail_spawn
            ):
                with self.assertRaises(KeyboardInterrupt) as caught:
                    if streaming:
                        _run_docker_streaming(["docker"], timeout=10, input_text="true",
                                              log=Mock(), max_output_bytes=100)
                    else:
                        _run_docker(["docker", "inspect"], timeout=10)
                self.assertIsInstance(caught.exception.__cause__, OSError)
                self.assertEqual(signal.getsignal(signal.SIGINT), previous)

    def test_reaping_timeout_is_explicit_and_bounded(self):
        from distill.replay import ProcessReapError, _terminate_process_group
        for missing in (False, True):
            process = Mock(pid=123)
            process.poll.return_value = 0
            process.wait.side_effect = subprocess.TimeoutExpired("docker", 2)
            with self.subTest(missing=missing), patch(
                "distill.replay.os.killpg",
                side_effect=ProcessLookupError if missing else None,
            ):
                with self.assertRaisesRegex(ProcessReapError, "reaping could not be confirmed"):
                    _terminate_process_group(process)
            process.wait.assert_called_once_with(timeout=2)

    def test_cleanup_uses_original_id_after_rename(self):
        calls = []
        identity = None
        original_id = "a" * 64
        def docker(arguments, **kwargs):
            nonlocal identity
            calls.append(arguments)
            if arguments[1] == "run":
                identity = arguments[arguments.index("--label") + 1].split("=")[1]
                return self.docker_result()
            if arguments[1] == "inspect":
                self.assertEqual(arguments[-1], original_id)
                return subprocess.CompletedProcess(arguments, 0, f"{original_id} {identity}", "")
            if arguments[1] == "rm":
                self.assertEqual(arguments[-1], original_id)
                return self.docker_result()
            self.fail("Unexpected Docker command")
        with tempfile.TemporaryDirectory() as directory, patch(
            "distill.replay._run_docker", side_effect=docker
        ), patch("distill.replay._run_docker_streaming", side_effect=self._successful_runner) as streaming:
            result = self.make_replay(directory, verify_identity=False)
        self.assertTrue(result.passed)
        self.assertEqual(streaming.call_args.args[0][3], original_id)
        self.assertEqual([call[1] for call in calls], ["run", "inspect", "rm"])

    def test_cleanup_ownership_mismatch_keeps_journal_pending(self):
        import os
        from distill.replay import CLEANUP_JOURNAL_ENV
        calls = []
        def docker(arguments, **kwargs):
            calls.append(arguments)
            if arguments[1] == "run":
                return self.docker_result()
            if arguments[1] == "inspect":
                return subprocess.CompletedProcess(arguments, 0, "a" * 64 + " " + "b" * 32, "")
            self.fail("An unverified container must not be removed")
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "journal"
            journal.mkdir()
            with patch.dict(os.environ, {CLEANUP_JOURNAL_ENV: str(journal)}), patch(
                "distill.replay._run_docker", side_effect=docker
            ), patch("distill.replay._run_docker_streaming", side_effect=self._successful_runner):
                result = self.make_replay(directory, verify_identity=False)
            self.assertFalse(result.passed)
            self.assertFalse(result.cleanup_succeeded)
            self.assertEqual(len(list(journal.glob("*.pending"))), 1)
            self.assertEqual(list(journal.glob("*.clean")), [])
        self.assertEqual([call[1] for call in calls], ["run", "inspect"])

    def test_unconfirmed_client_reaping_cannot_mark_journal_clean(self):
        import os
        from distill.replay import CLEANUP_JOURNAL_ENV, ProcessReapError
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "journal"
            journal.mkdir()
            with patch.dict(os.environ, {CLEANUP_JOURNAL_ENV: str(journal)}), patch(
                "distill.replay._run_docker", return_value=self.docker_result()
            ), patch("distill.replay._run_docker_streaming",
                     side_effect=ProcessReapError("Process reaping could not be confirmed")):
                result = self.make_replay(directory)
            self.assertFalse(result.passed)
            self.assertFalse(result.verified)
            self.assertFalse(result.cleanup_succeeded)
            self.assertIn("reaping could not be confirmed", result.error)
            self.assertEqual(len(list(journal.glob("*.pending"))), 1)
            self.assertEqual(list(journal.glob("*.clean")), [])


if __name__ == "__main__":
    unittest.main()
