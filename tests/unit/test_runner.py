from __future__ import annotations

import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from distill.cache import ResultCache
from distill.fingerprint import configuration_fingerprint, prefix_hashes, result_cache_key
from distill.replay import ReplayError, ReplayResult
from distill.runner import ImageIdentity, _configuration, resolve_image, run_experiment


class CachedRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.image = ImageIdentity("debian:bookworm-slim", "sha256:image-id", "linux/arm64")

    def success(self) -> ReplayResult:
        return ReplayResult(
            True,
            0,
            False,
            self.root / "run.log",
            0.25,
            cleanup_succeeded=True,
            verified=True,
        )

    def fail(self) -> ReplayResult:
        return ReplayResult(
            False,
            1,
            False,
            self.root / "run.log",
            0.25,
            cleanup_succeeded=True,
            error="Verification command failed with exit code 1.",
            verified=True,
        )

    def run_once(self, *, oracle: str = "true", network_enabled: bool = False):
        return run_experiment(
            history="touch /tmp/item\n",
            verification_command=oracle,
            timeout_seconds=30,
            network_enabled=network_enabled,
            image="debian:bookworm-slim",
            log_dir=self.root / "logs",
            cache_path=self.root / ".distill" / "cache.sqlite3",
        )

    def test_exact_verified_success_is_reused_and_logged_as_cache_hit(self) -> None:
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.runner.replay", return_value=self.success()
        ) as execute:
            first = self.run_once()
            second = self.run_once()
        self.assertTrue(first.passed)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.passed)
        self.assertTrue(second.cache_hit)
        self.assertEqual(execute.call_count, 1)
        self.assertIn("CACHED PASS", second.log_path.read_text(encoding="utf-8"))

    def test_old_runner_version_cache_entry_is_not_reused(self) -> None:
        history = "touch /tmp/item\n"
        oracle = "true"
        timeout_seconds = 30
        max_output_bytes = 10 * 1024 * 1024
        max_log_bytes = 12 * 1024 * 1024
        cache_path = self.root / ".distill" / "cache.sqlite3"
        old_config = replace(
            _configuration(
                image=self.image,
                network_enabled=False,
                container_user="65534:65534",
                timeout_seconds=timeout_seconds,
                max_output_bytes=max_output_bytes,
                max_log_bytes=max_log_bytes,
            ),
            runner_version="week2-v1",
        )
        commands = history.split("\n")
        old_key = result_cache_key(commands, oracle, old_config, exact_history=history)
        old_fingerprint = configuration_fingerprint(old_config)
        self.assertTrue(
            ResultCache(cache_path).put(
                cache_key=old_key,
                status="PASS",
                exit_code=0,
                image_id=self.image.image_id,
                config_fingerprint=old_fingerprint,
                runner_version=old_config.runner_version,
                network_mode="none",
                verified=True,
                cleanup_succeeded=True,
                prefix_hashes=prefix_hashes(commands, old_config),
            )
        )

        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.runner.replay", return_value=self.success()
        ) as execute:
            result = run_experiment(
                history=history,
                verification_command=oracle,
                timeout_seconds=timeout_seconds,
                network_enabled=False,
                image="debian:bookworm-slim",
                log_dir=self.root / "logs",
                cache_path=cache_path,
                max_output_bytes=max_output_bytes,
                max_log_bytes=max_log_bytes,
            )

        self.assertTrue(result.passed)
        self.assertFalse(result.cache_hit)
        self.assertEqual(result.config_fingerprint, configuration_fingerprint(replace(
            old_config, runner_version="week4-crlf-v1"
        )))
        execute.assert_called_once()

    def test_verified_oracle_failure_is_reused_as_failure(self) -> None:
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.runner.replay", return_value=self.fail()
        ) as execute:
            first = self.run_once(oracle="false")
            second = self.run_once(oracle="false")
        self.assertFalse(first.passed)
        self.assertFalse(second.passed)
        self.assertEqual(second.exit_code, 1)
        self.assertTrue(second.cache_hit)
        self.assertIn("CACHED FAIL", second.log_path.read_text(encoding="utf-8"))
        self.assertEqual(execute.call_count, 1)

    def test_oracle_and_image_changes_invalidate_cache(self) -> None:
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.runner.replay", return_value=self.success()
        ) as execute:
            self.run_once(oracle="true")
            self.run_once(oracle="test -f /tmp/item")
        self.assertEqual(execute.call_count, 2)

        other_image = ImageIdentity("debian:bookworm-slim", "sha256:other-image", "linux/arm64")
        with patch("distill.runner.resolve_image", side_effect=[self.image, other_image]), patch(
            "distill.runner.replay", return_value=self.success()
        ) as image_execute:
            self.run_once(oracle="make test")
            self.run_once(oracle="make test")
        self.assertEqual(image_execute.call_count, 2)

    def test_unicode_line_separator_histories_do_not_share_cached_results(self) -> None:
        first_history = "true\nfalse\n"
        second_history = "true\vfalse\n"
        self.assertEqual(first_history.splitlines(), second_history.splitlines())
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.runner.replay", return_value=self.success()
        ) as execute:
            first = run_experiment(
                history=first_history,
                verification_command="true",
                timeout_seconds=30,
                network_enabled=False,
                image="debian:bookworm-slim",
                log_dir=self.root / "logs",
                cache_path=self.root / ".distill" / "cache.sqlite3",
            )
            second = run_experiment(
                history=second_history,
                verification_command="true",
                timeout_seconds=30,
                network_enabled=False,
                image="debian:bookworm-slim",
                log_dir=self.root / "logs",
                cache_path=self.root / ".distill" / "cache.sqlite3",
            )
        self.assertFalse(first.cache_hit)
        self.assertFalse(second.cache_hit)
        self.assertEqual(execute.call_count, 2)

    def test_bare_cr_is_rejected_before_image_or_cache_access(self) -> None:
        with patch("distill.runner.resolve_image") as resolve, patch(
            "distill.runner.ResultCache"
        ) as cache, patch("distill.runner.replay") as execute:
            with self.assertRaisesRegex(ReplayError, "bare carriage return"):
                run_experiment(
                    history="true\rfalse\n", verification_command="true", timeout_seconds=30,
                    network_enabled=False, image="debian:bookworm-slim", log_dir=self.root / "logs",
                    cache_path=self.root / "cache.sqlite3",
                )
        resolve.assert_not_called()
        cache.assert_not_called()
        execute.assert_not_called()

    def test_exact_crlf_history_remains_distinct_in_cache(self) -> None:
        histories = ("true\r\n", "true\n")
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.runner.replay", return_value=self.success()
        ) as execute:
            results = [run_experiment(
                history=history, verification_command="true", timeout_seconds=30,
                network_enabled=False, image="debian:bookworm-slim", log_dir=self.root / "logs",
                cache_path=self.root / ".distill" / "cache.sqlite3",
            ) for history in histories]
        self.assertTrue(all(not result.cache_hit for result in results))
        self.assertEqual([call.kwargs["history"] for call in execute.call_args_list], list(histories))

    def test_network_enabled_bypasses_cache_and_does_not_initialize_sqlite(self) -> None:
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.runner.ResultCache"
        ) as cache_type, patch("distill.runner.replay", return_value=self.success()) as execute:
            result = self.run_once(network_enabled=True)
        self.assertFalse(result.cache_hit)
        self.assertIn("network access is enabled", result.cache_message)
        cache_type.assert_not_called()
        execute.assert_called_once()

    def test_incomplete_or_unclean_runs_are_not_cached(self) -> None:
        incomplete = ReplayResult(False, None, True, self.root / "run.log", 1.0, cleanup_succeeded=True)
        with patch("distill.runner.resolve_image", return_value=self.image), patch(
            "distill.runner.replay", return_value=incomplete
        ) as execute:
            first = self.run_once(oracle="sleep 60")
            second = self.run_once(oracle="sleep 60")
        self.assertFalse(first.passed)
        self.assertFalse(second.cache_hit)
        self.assertEqual(execute.call_count, 2)


class ImageResolutionTests(unittest.TestCase):
    def test_resolves_immutable_image_id_and_platform(self) -> None:
        inspected = subprocess.CompletedProcess(
            ["docker", "image", "inspect"], 0, "sha256:abc|linux|arm64\n", ""
        )
        with patch("distill.runner._run_docker", return_value=inspected):
            image = resolve_image("debian:bookworm-slim", network_enabled=False, timeout_seconds=30)
        self.assertEqual(image.image_id, "sha256:abc")
        self.assertEqual(image.platform, "linux/arm64")

    def test_offline_mode_does_not_pull_missing_image(self) -> None:
        missing = subprocess.CompletedProcess(["docker", "image", "inspect"], 1, "", "not present")
        with patch("distill.runner._run_docker", return_value=missing) as docker:
            with self.assertRaises(ReplayError):
                resolve_image("debian:bookworm-slim", network_enabled=False, timeout_seconds=30)
        docker.assert_called_once()

    def test_network_mode_pulls_missing_image_then_resolves_it(self) -> None:
        missing = subprocess.CompletedProcess(["docker", "image", "inspect"], 1, "", "not present")
        pulled = subprocess.CompletedProcess(["docker", "pull"], 0, "pulled", "")
        inspected = subprocess.CompletedProcess(["docker", "image", "inspect"], 0, "sha256:new|linux|arm64", "")
        with patch("distill.runner._run_docker", side_effect=[missing, pulled, inspected]) as docker:
            image = resolve_image("debian:bookworm-slim", network_enabled=True, timeout_seconds=30)
        self.assertEqual(image.image_id, "sha256:new")
        self.assertEqual(docker.call_count, 3)


if __name__ == "__main__":
    unittest.main()
