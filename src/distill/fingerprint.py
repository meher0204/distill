from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Sequence


@dataclass(frozen=True)
class ExperimentConfig:
    image_id: str
    platform: str
    network_mode: str
    container_user: str
    working_directory: str
    environment: tuple[tuple[str, str], ...]
    memory_limit: str
    cpu_limit: str
    pids_limit: int
    timeout_seconds: int
    max_output_bytes: int
    max_log_bytes: int
    security_profile: str = "cap-drop=ALL;no-new-privileges"
    runner_version: str = "week4-crlf-v1"


def _canonical_config(config: ExperimentConfig) -> bytes:
    values = asdict(config)
    values["environment"] = sorted([list(pair) for pair in config.environment])
    return json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def configuration_fingerprint(config: ExperimentConfig) -> str:
    return hashlib.sha256(b"distill-config-v1\0" + _canonical_config(config)).hexdigest()


def prefix_hashes(commands: Sequence[str], config: ExperimentConfig) -> tuple[str, ...]:
    previous = bytes.fromhex(configuration_fingerprint(config))
    hashes: list[str] = []
    for command in commands:
        command_bytes = command.encode("utf-8")
        framed_length = len(command_bytes).to_bytes(8, "big")
        previous = hashlib.sha256(
            b"distill-prefix-v1\0" + previous + framed_length + command_bytes
        ).digest()
        hashes.append(previous.hex())
    return tuple(hashes)


def result_cache_key(
    commands: Sequence[str],
    verification_command: str,
    config: ExperimentConfig,
    *,
    exact_history: str | None = None,
) -> str:
    prefixes = prefix_hashes(commands, config)
    sequence_hash = bytes.fromhex(prefixes[-1]) if prefixes else bytes.fromhex(configuration_fingerprint(config))
    verification_bytes = verification_command.encode("utf-8")
    # The command sequence supports prefix reuse; exact_history binds the key to
    # the precise text fed to Bash, including Unicode characters that Python's
    # str.splitlines() might interpret as line separators.
    history_bytes = ("\n".join(commands) if exact_history is None else exact_history).encode("utf-8")
    return hashlib.sha256(
        b"distill-result-v1\0"
        + sequence_hash
        + len(verification_bytes).to_bytes(8, "big")
        + verification_bytes
        + len(history_bytes).to_bytes(8, "big")
        + history_bytes
    ).hexdigest()
