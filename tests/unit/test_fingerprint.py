from __future__ import annotations

import unittest
from dataclasses import replace

from distill.fingerprint import (
    ExperimentConfig,
    configuration_fingerprint,
    prefix_hashes,
    result_cache_key,
)


def config(**overrides) -> ExperimentConfig:
    values = {
        "image_id": "sha256:base-image",
        "platform": "linux/arm64",
        "network_mode": "none",
        "container_user": "65534:65534",
        "working_directory": "/tmp",
        "environment": (("HOME", "/tmp"),),
        "memory_limit": "1g",
        "cpu_limit": "2",
        "pids_limit": 256,
        "timeout_seconds": 300,
        "max_output_bytes": 10_000,
        "max_log_bytes": 12_000,
    }
    values.update(overrides)
    return ExperimentConfig(**values)


class FingerprintTests(unittest.TestCase):
    def test_configuration_fingerprint_is_stable_and_environment_order_independent(self) -> None:
        left = config(environment=(("HOME", "/tmp"), ("LANG", "C.UTF-8")))
        right = config(environment=(("LANG", "C.UTF-8"), ("HOME", "/tmp")))
        self.assertEqual(configuration_fingerprint(left), configuration_fingerprint(right))

    def test_execution_inputs_change_configuration_fingerprint(self) -> None:
        original = config()
        for changes in (
            {"image_id": "sha256:other"},
            {"platform": "linux/amd64"},
            {"network_mode": "bridge"},
            {"container_user": "0:0"},
            {"working_directory": "/workspace"},
            {"environment": (("HOME", "/root"),)},
            {"memory_limit": "2g"},
            {"cpu_limit": "1"},
            {"pids_limit": 128},
            {"timeout_seconds": 60},
            {"max_output_bytes": 100},
            {"max_log_bytes": 200},
            {"security_profile": "cap-drop=NET_RAW"},
        ):
            with self.subTest(changes=changes):
                self.assertNotEqual(configuration_fingerprint(original), configuration_fingerprint(replace(original, **changes)))

    def test_week4_crlf_runner_version_invalidates_week2_fingerprint_and_key(self) -> None:
        old_config = config(runner_version="week2-v1")
        current_config = replace(old_config, runner_version="week4-crlf-v1")
        self.assertNotEqual(
            configuration_fingerprint(old_config),
            configuration_fingerprint(current_config),
        )
        self.assertNotEqual(
            result_cache_key(["true"], "true", old_config),
            result_cache_key(["true"], "true", current_config),
        )

    def test_prefix_hashes_chain_and_reuse_identical_prefixes(self) -> None:
        shared_a = prefix_hashes(["mkdir build", "cd build"], config())
        shared_b = prefix_hashes(["mkdir build", "cd build", "make"], config())
        self.assertEqual(shared_a, shared_b[:2])
        self.assertNotEqual(shared_b[1], shared_b[2])

    def test_framing_distinguishes_ambiguous_command_boundaries(self) -> None:
        self.assertNotEqual(prefix_hashes(["ab", "c"], config()), prefix_hashes(["a", "bc"], config()))

    def test_result_key_includes_oracle_and_sequence(self) -> None:
        base = result_cache_key(["make"], "make test", config())
        self.assertNotEqual(base, result_cache_key(["make"], "pytest", config()))
        self.assertNotEqual(base, result_cache_key(["make", "make install"], "make test", config()))

    def test_exact_history_prevents_splitlines_separator_collisions(self) -> None:
        # Python treats vertical tab and newline as line breaks, but only the
        # newline separates Bash commands in the history stream.
        first = "printf first\nprintf second\n"
        second = "printf first\vprintf second\n"
        self.assertEqual(first.splitlines(), second.splitlines())
        self.assertNotEqual(
            result_cache_key(first.splitlines(), "true", config(), exact_history=first),
            result_cache_key(first.splitlines(), "true", config(), exact_history=second),
        )

    def test_identical_exact_history_and_configuration_have_identical_keys(self) -> None:
        history = "printf 'one\u2028two'\n"
        first = result_cache_key(
            history.split("\n"), "test -f output", config(), exact_history=history
        )
        second = result_cache_key(
            history.split("\n"), "test -f output", config(), exact_history=history
        )
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
