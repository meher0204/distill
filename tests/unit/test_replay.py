from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
        return subprocess.CompletedProcess(["docker"], code, "container-id\n", stderr)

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


if __name__ == "__main__":
    unittest.main()
