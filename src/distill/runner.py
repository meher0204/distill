from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from distill.cache import CacheEntry, CacheError, DEFAULT_CACHE_PATH, ResultCache
from distill.fingerprint import ExperimentConfig, configuration_fingerprint, result_cache_key
from distill.fingerprint import prefix_hashes
from distill.history import HistoryFormatError, validate_history_newlines
from distill.replay import (
    DEFAULT_CONTAINER_ENVIRONMENT,
    DEFAULT_CPU_LIMIT,
    DEFAULT_MAX_LOG_BYTES,
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MEMORY_LIMIT,
    DEFAULT_PIDS_LIMIT,
    DEFAULT_WORKING_DIRECTORY,
    ReplayError,
    ReplayResult,
    _run_docker,
    open_private_log,
    replay,
)


@dataclass(frozen=True)
class ImageIdentity:
    reference: str
    image_id: str
    platform: str


def resolve_image(reference: str, *, network_enabled: bool, timeout_seconds: int) -> ImageIdentity:
    inspect_args = [
        "docker",
        "image",
        "inspect",
        "--format",
        "{{.Id}}|{{.Os}}|{{.Architecture}}",
        reference,
    ]
    try:
        inspected = _run_docker(inspect_args, timeout=timeout_seconds)
        if inspected.returncode != 0:
            if not network_enabled:
                raise ReplayError(
                    f"Image {reference!r} is not available locally and network access is disabled."
                )
            pulled = _run_docker(["docker", "pull", reference], timeout=timeout_seconds)
            if pulled.returncode != 0:
                detail = pulled.stderr.strip() or pulled.stdout.strip() or f"exit code {pulled.returncode}"
                raise ReplayError(f"Could not pull image {reference!r}: {detail[:512]}")
            inspected = _run_docker(inspect_args, timeout=timeout_seconds)
        if inspected.returncode != 0:
            raise ReplayError(f"Could not inspect Docker image {reference!r}.")
    except FileNotFoundError as error:
        raise ReplayError("Docker executable was not found. Install Docker and ensure it is on PATH.") from error
    except OSError as error:
        raise ReplayError(f"Docker image inspection failed: {error}") from error
    except subprocess.TimeoutExpired as error:
        raise ReplayError(f"Timed out resolving Docker image {reference!r}.") from error

    try:
        image_id, operating_system, architecture = inspected.stdout.strip().split("|", 2)
    except ValueError as error:
        raise ReplayError(f"Docker returned an invalid identity for image {reference!r}.") from error
    if not image_id.startswith("sha256:") or not operating_system or not architecture:
        raise ReplayError(f"Docker returned an incomplete identity for image {reference!r}.")
    return ImageIdentity(reference, image_id, f"{operating_system}/{architecture}")


def _configuration(
    *,
    image: ImageIdentity,
    network_enabled: bool,
    container_user: str,
    timeout_seconds: int,
    max_output_bytes: int,
    max_log_bytes: int,
) -> ExperimentConfig:
    return ExperimentConfig(
        image_id=image.image_id,
        platform=image.platform,
        network_mode="bridge" if network_enabled else "none",
        container_user=container_user,
        working_directory=DEFAULT_WORKING_DIRECTORY,
        environment=DEFAULT_CONTAINER_ENVIRONMENT,
        memory_limit=DEFAULT_MEMORY_LIMIT,
        cpu_limit=DEFAULT_CPU_LIMIT,
        pids_limit=DEFAULT_PIDS_LIMIT,
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
        max_log_bytes=max_log_bytes,
        security_profile=(
            "cap-drop=ALL;cap-add=CHOWN,DAC_OVERRIDE,FOWNER,FSETID,SETGID,SETUID,SETFCAP,SYS_CHROOT;no-new-privileges"
            if container_user == "0:0"
            else "cap-drop=ALL;no-new-privileges"
        ),
    )


def _cached_result(
    entry: CacheEntry,
    *,
    cache_key: str,
    config_fingerprint: str,
    log_dir: Path,
) -> ReplayResult:
    cache_hit_id = uuid.uuid4().hex[:12]
    log_path = log_dir / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-cache-{cache_hit_id}.log"
    passed = entry.status == "PASS"
    result_label = "CACHED PASS" if passed else "CACHED FAIL"
    error = None if passed else f"Cached verified oracle failure with exit code {entry.exit_code}."
    content = "\n".join(
        [
            f"Result: {result_label}",
            "Execution: skipped; prior complete verification reused.",
            f"Cache key: {cache_key}",
            f"Verified at: {entry.verified_at}",
            f"Image ID: {entry.image_id}",
            f"Configuration fingerprint: {config_fingerprint}",
            f"Oracle exit code: {entry.exit_code}",
            f"Cleanup succeeded: {entry.cleanup_succeeded}",
            "",
        ]
    )
    try:
        with open_private_log(log_path) as log_file:
            log_file.write(content.encode("utf-8"))
            log_file.flush()
    except OSError as error:
        raise ReplayError(f"Could not write cached experiment log: {error}") from error
    return ReplayResult(
        passed=passed,
        exit_code=entry.exit_code,
        timed_out=False,
        log_path=log_path,
        duration_seconds=0.0,
        cleanup_succeeded=True,
        error=error,
        verified=entry.verified,
        cache_hit=True,
        cache_message=f"hit: {entry.status} verified at {entry.verified_at}",
        image_id=entry.image_id,
        config_fingerprint=config_fingerprint,
    )


def run_experiment(
    *,
    history: str,
    verification_command: str,
    timeout_seconds: int,
    network_enabled: bool,
    image: str,
    log_dir: Path,
    cache_enabled: bool = True,
    cache_path: Path = DEFAULT_CACHE_PATH,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
    container_user: str = "65534:65534",
) -> ReplayResult:
    try:
        validate_history_newlines(history)
    except HistoryFormatError as error:
        raise ReplayError(str(error)) from error
    resolved = resolve_image(image, network_enabled=network_enabled, timeout_seconds=timeout_seconds)
    config = _configuration(
        image=resolved,
        network_enabled=network_enabled,
        container_user=container_user,
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
        max_log_bytes=max_log_bytes,
    )
    config_hash = configuration_fingerprint(config)
    # Bash treats newline as the command separator here. Keep these inputs for
    # prefix hashes, while binding the exact history text into the final key.
    commands = history.split("\n")
    cache_key = result_cache_key(
        commands, verification_command, config, exact_history=history
    )

    cache: ResultCache | None = None
    cache_message: str
    if not cache_enabled:
        cache_message = "disabled by user"
    elif network_enabled:
        cache_message = "bypassed because network access is enabled"
    else:
        try:
            cache = ResultCache(cache_path)
            entry = cache.get(cache_key)
            if entry is not None:
                if entry.image_id == resolved.image_id and entry.config_fingerprint == config_hash:
                    return _cached_result(
                        entry,
                        cache_key=cache_key,
                        config_fingerprint=config_hash,
                        log_dir=log_dir,
                    )
            cache_message = "miss"
        except CacheError as error:
            cache = None
            cache_message = f"bypassed because cache could not be used: {error}"

    result = replay(
        history=history,
        verification_command=verification_command,
        timeout_seconds=timeout_seconds,
        network_enabled=network_enabled,
        image=resolved.image_id,
        image_display=image,
        platform=resolved.platform,
        log_dir=log_dir,
        max_output_bytes=max_output_bytes,
        max_log_bytes=max_log_bytes,
        container_user=container_user,
        cache_message=cache_message,
    )
    result = replace(
        result,
        image_id=resolved.image_id,
        config_fingerprint=config_hash,
        cache_message=cache_message,
    )

    if cache is None:
        return result

    status = None
    if result.passed:
        status = "PASS"
    elif result.verified and result.exit_code is not None and result.exit_code != 0 and result.error:
        if result.error.startswith("Verification command failed with exit code "):
            status = "FAIL"
    if status is None:
        return replace(result, cache_message=f"miss; result was not eligible for caching")

    try:
        stored = cache.put(
            cache_key=cache_key,
            status=status,
            exit_code=result.exit_code,
            image_id=resolved.image_id,
            config_fingerprint=config_hash,
            runner_version=config.runner_version,
            network_mode=config.network_mode,
            verified=result.verified,
            cleanup_succeeded=result.cleanup_succeeded,
            prefix_hashes=prefix_hashes(commands, config),
        )
    except CacheError as error:
        return replace(result, cache_message=f"cache write failed; result ran normally: {error}")
    message = f"miss; stored verified {status}" if stored else "miss; result was not eligible for caching"
    return replace(result, cache_message=message)
