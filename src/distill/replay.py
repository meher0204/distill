from __future__ import annotations

import os
import selectors
import shlex
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from distill.history import (
    HistoryFormatError,
    parse_history_records,
    read_history_text,
    validate_history_newlines,
)


DEFAULT_IMAGE = "debian:bookworm-slim"
DEFAULT_MAX_OUTPUT_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_LOG_BYTES = 12 * 1024 * 1024
DEFAULT_MEMORY_LIMIT = "1g"
DEFAULT_CPU_LIMIT = "2"
DEFAULT_PIDS_LIMIT = 256
DEFAULT_WORKING_DIRECTORY = "/tmp"
DEFAULT_CONTAINER_ENVIRONMENT = (("HOME", "/tmp"),)
CLEANUP_GRACE_SECONDS = 10
LOG_FOOTER_RESERVE = 2048


@dataclass(frozen=True)
class ReplayResult:
    passed: bool
    exit_code: int | None
    timed_out: bool
    log_path: Path
    duration_seconds: float
    output_limited: bool = False
    cleanup_succeeded: bool = False
    error: str | None = None
    verified: bool = False
    cache_hit: bool = False
    cache_message: str | None = None
    image_id: str | None = None
    config_fingerprint: str | None = None


class ReplayError(RuntimeError):
    pass


class OutputLimitExceeded(RuntimeError):
    pass


def _ensure_log_directory(path: Path, *, requested: bool = True) -> None:
    """Create missing directories privately without changing existing ones.

    Existing ancestor symlinks are allowed. A directory entry can still be
    replaced by an actor with write access to its parent between path operations.
    """
    try:
        path.mkdir(mode=0o700)
    except FileNotFoundError:
        if path.parent == path:
            raise
        _ensure_log_directory(path.parent, requested=False)
        _ensure_log_directory(path, requested=requested)
    except FileExistsError:
        if requested and path.is_symlink():
            raise ReplayError(f"Log directory must not be a symbolic link: {path}")
        if not path.is_dir():
            raise ReplayError(f"Log directory is not a directory: {path}")
    else:
        # mkdir is filtered by umask. Correct only directories created here.
        if os.chmod in os.supports_follow_symlinks:
            os.chmod(path, 0o700, follow_symlinks=False)
        else:
            os.chmod(path, 0o700)


def open_private_log(path: Path) -> BinaryIO:
    """Create a new private log, rejecting an existing destination."""
    descriptor: int | None = None
    try:
        _ensure_log_directory(path.parent)
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        os.fchmod(descriptor, 0o600)
        log_file = os.fdopen(descriptor, "w+b")
        descriptor = None
        return log_file
    except (OSError, NotImplementedError) as error:
        raise ReplayError(f"Could not create private log {path}: {error}") from error
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass


class BoundedLog:
    def __init__(self, path: Path, limit: int) -> None:
        self.file = open_private_log(path)
        self.limit = limit
        self.written = 0
        self.output_bytes = 0

    def _write_bytes(self, data: bytes) -> None:
        try:
            self.file.write(data)
            self.file.flush()
        except OSError as error:
            raise ReplayError(f"Could not write experiment log: {error}") from error

    def write(self, text: str, *, reserve_footer: bool = True) -> None:
        data = text.encode("utf-8", errors="replace")
        maximum = self.limit - (LOG_FOOTER_RESERVE if reserve_footer else 0)
        if self.written + len(data) > maximum:
            raise ReplayError("Log limit is too small for the history and experiment metadata.")
        self._write_bytes(data)
        self.written += len(data)

    def write_output(self, data: bytes, max_output_bytes: int) -> None:
        remaining_log = self.limit - LOG_FOOTER_RESERVE - self.written
        remaining_output = max_output_bytes - self.output_bytes
        allowed = min(remaining_log, remaining_output)
        if allowed > 0:
            chunk = data[:allowed]
            self._write_bytes(chunk)
            self.written += len(chunk)
            self.output_bytes += len(chunk)
        if len(data) > allowed:
            raise OutputLimitExceeded("Maximum output or log size exceeded.")

    def finish(self, text: str) -> None:
        write_error: ReplayError | None = None
        try:
            self.write(text, reserve_footer=False)
        except ReplayError as error:
            write_error = error
            raise
        finally:
            try:
                self.close()
            except ReplayError as close_error:
                if write_error is not None:
                    raise ReplayError(f"{write_error}; {close_error}") from write_error
                raise

    def close(self) -> None:
        if not self.file.closed:
            try:
                self.file.close()
            except OSError as error:
                raise ReplayError(f"Could not close experiment log: {error}") from error


def read_history(path: Path) -> tuple[str, int]:
    try:
        history = read_history_text(path)
        records = parse_history_records(history)
    except (OSError, UnicodeError, HistoryFormatError) as error:
        raise ReplayError(f"Could not read history file: {error}") from error

    command_count = sum(not record.is_blank for record in records)
    if not command_count:
        raise ReplayError("History file must contain at least one command.")
    return history, command_count


def _run_docker(arguments: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        arguments,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        start_new_session=True,
    )


def _container_ownership(container_name: str, experiment_id: str) -> str:
    """Return owned, missing, other, or unknown after checking the experiment label."""
    try:
        inspected = _run_docker(
            [
                "docker",
                "inspect",
                "--format",
                '{{ index .Config.Labels "com.distill.experiment" }}',
                container_name,
            ],
            timeout=CLEANUP_GRACE_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if inspected.returncode == 0:
        return "owned" if inspected.stdout.strip() == experiment_id else "other"
    detail = f"{inspected.stdout}\n{inspected.stderr}".lower()
    if "no such object" in detail or "no such container" in detail:
        return "missing"
    return "unknown"


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        time.sleep(0.05)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _run_docker_streaming(
    arguments: list[str],
    *,
    timeout: float,
    input_text: str,
    log: BoundedLog,
    max_output_bytes: int,
) -> int:
    process = subprocess.Popen(
        arguments,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    input_bytes = memoryview(input_text.encode("utf-8"))
    input_offset = 0
    selector = selectors.DefaultSelector()
    os.set_blocking(process.stdin.fileno(), False)
    os.set_blocking(process.stdout.fileno(), False)
    selector.register(process.stdout, selectors.EVENT_READ, "output")
    if input_bytes:
        selector.register(process.stdin, selectors.EVENT_WRITE, "input")
    else:
        process.stdin.close()
    deadline = time.monotonic() + timeout

    try:
        while selector.get_map() or process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate_process_group(process)
                raise subprocess.TimeoutExpired(arguments, timeout)
            events = selector.select(min(remaining, 0.2))
            for key, _ in events:
                if key.data == "input":
                    try:
                        written = os.write(key.fd, input_bytes[input_offset : input_offset + 65536])
                        input_offset += written
                    except BrokenPipeError:
                        input_offset = len(input_bytes)
                    if input_offset >= len(input_bytes):
                        selector.unregister(key.fileobj)
                        process.stdin.close()
                else:
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    log.write_output(chunk, max_output_bytes)
        return process.wait()
    except (OutputLimitExceeded, subprocess.TimeoutExpired, ReplayError, OSError):
        _terminate_process_group(process)
        raise
    finally:
        selector.close()
        for stream in (process.stdin, process.stdout):
            if stream is not None and not stream.closed:
                stream.close()


def replay(
    *,
    history: str,
    verification_command: str,
    timeout_seconds: int,
    network_enabled: bool,
    image: str,
    log_dir: Path,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
    container_user: str = "65534:65534",
    image_display: str | None = None,
    platform: str | None = None,
    cache_message: str | None = None,
) -> ReplayResult:
    try:
        validate_history_newlines(history)
    except HistoryFormatError as error:
        raise ReplayError(str(error)) from error
    experiment_id = uuid.uuid4().hex
    container_name = f"distill-{experiment_id[:12]}"
    log_path = log_dir / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{experiment_id[:12]}.log"
    network = "bridge" if network_enabled else "none"
    start_time = time.monotonic()
    log = BoundedLog(log_path, max_log_bytes)
    header = "\n".join(
        [
            f"Experiment: {experiment_id}",
            f"Started (UTC): {datetime.now(timezone.utc).isoformat()}",
            f"Image: {image_display or image}",
            f"Resolved image: {image}",
            f"Platform: {platform or 'Docker default'}",
            f"Network: {network}",
            f"Timeout seconds: {timeout_seconds}",
            f"Max output bytes: {max_output_bytes}",
            f"Max log bytes: {max_log_bytes}",
            f"Container user: {container_user}",
            f"Cache: {cache_message or 'not used'}",
            "History:",
            history.rstrip("\n"),
            "Verification command:",
            verification_command,
            "Combined container output follows:\n",
        ]
    ) + "\n"
    try:
        log.write(header)
    except ReplayError as log_error:
        try:
            log.write(f"Experiment {experiment_id} failed before execution: {log_error}\n", reserve_footer=False)
        finally:
            log.close()
        return ReplayResult(False, None, False, log_path, 0.0, error=str(log_error))

    timed_out = False
    output_limited = False
    exit_code: int | None = None
    oracle_completed = False
    container_creation_attempted = False
    container_created = False
    error: str | None = None
    cleanup_succeeded = False
    footer = ""

    try:
        container_creation_attempted = True
        create_result = _run_docker(
            [
                "docker",
                "run",
                "--detach",
                "--rm",
                "--name",
                container_name,
                "--label",
                f"com.distill.experiment={experiment_id}",
                *( ["--platform", platform] if platform else [] ),
                "--network",
                network,
                "--memory",
                DEFAULT_MEMORY_LIMIT,
                "--cpus",
                DEFAULT_CPU_LIMIT,
                "--pids-limit",
                str(DEFAULT_PIDS_LIMIT),
                "--security-opt",
                "no-new-privileges",
                "--cap-drop",
                "ALL",
                *(
                    [
                        "--cap-add", "CHOWN",
                        "--cap-add", "DAC_OVERRIDE",
                        "--cap-add", "FOWNER",
                        "--cap-add", "FSETID",
                        "--cap-add", "SETGID",
                        "--cap-add", "SETUID",
                        "--cap-add", "SETFCAP",
                        "--cap-add", "SYS_CHROOT",
                    ]
                    if container_user == "0:0"
                    else []
                ),
                "--user",
                container_user,
                "--workdir",
                DEFAULT_WORKING_DIRECTORY,
                "--env",
                "HOME=/tmp",
                image,
                "sleep",
                "infinity",
            ],
            timeout=timeout_seconds,
        )
        if create_result.returncode != 0:
            error = f"Docker could not start the experiment container: {create_result.stderr.strip()[:512]}"
        else:
            container_created = True
            verification = shlex.quote(verification_command)
            execution_history = history.replace("\r\n", "\n")
            script = (
                "\\builtin set +e\n"
                + execution_history
                + ("\n" if not execution_history.endswith("\n") else "")
                + "\\builtin trap - EXIT ERR DEBUG RETURN\n"
                + "\\builtin set +e\n"
                + f"if /usr/bin/env -u BASH_ENV -u ENV -u SHELLOPTS -u BASHOPTS /bin/bash --noprofile --norc -p -c {verification}; then\n"
                + f"  /usr/bin/printf '\\nDISTILL_ORACLE_RESULT_{experiment_id}=0\\n'\n"
                + "else\n"
                + f"  /usr/bin/printf '\\nDISTILL_ORACLE_RESULT_{experiment_id}=%s\\n' \"$?\"\n"
                + "fi\n"
            )
            remaining = timeout_seconds - (time.monotonic() - start_time)
            if remaining <= 0:
                timed_out = True
                error = "Experiment timed out before replay began."
            else:
                try:
                    exit_code = _run_docker_streaming(
                        [
                            "docker",
                            "exec",
                            "-i",
                            container_name,
                            "/bin/bash",
                            "--noprofile",
                            "--norc",
                        ],
                        timeout=remaining,
                        input_text=script,
                        log=log,
                        max_output_bytes=max_output_bytes,
                    )
                    marker = f"DISTILL_ORACLE_RESULT_{experiment_id}=".encode()
                    try:
                        log.file.flush()
                        log.file.seek(0)
                        log_contents = log.file.read()
                        log.file.seek(0, os.SEEK_END)
                    except OSError as log_error:
                        raise ReplayError(f"Could not read experiment log: {log_error}") from log_error
                    marker_lines = [line for line in log_contents.splitlines() if line.startswith(marker)]
                    if marker_lines:
                        try:
                            oracle_status = int(marker_lines[-1][len(marker) :])
                            oracle_completed = 0 <= oracle_status <= 255
                            exit_code = oracle_status
                            if oracle_status != 0:
                                error = f"Verification command failed with exit code {oracle_status}."
                        except ValueError:
                            oracle_completed = False
                    if not oracle_completed:
                        error = "Verification result was not recorded; the history may have interrupted the runner."
                except subprocess.TimeoutExpired:
                    timed_out = True
                    error = "Experiment timed out during replay or verification."
                except OutputLimitExceeded as limit_error:
                    output_limited = True
                    error = str(limit_error)
    except FileNotFoundError:
        error = "Docker executable was not found. Install Docker and ensure it is on PATH."
    except OSError as process_error:
        error = f"Docker execution failed: {process_error}"
    except subprocess.TimeoutExpired:
        timed_out = True
        error = "Experiment timed out while starting the Docker container."
    except ReplayError as log_error:
        error = str(log_error)
    finally:
        if container_created:
            try:
                cleanup = _run_docker(
                    ["docker", "rm", "--force", container_name],
                    timeout=CLEANUP_GRACE_SECONDS,
                )
                cleanup_succeeded = cleanup.returncode == 0
                if not cleanup_succeeded:
                    detail = (cleanup.stderr.strip() or cleanup.stdout.strip() or f"exit code {cleanup.returncode}")[:512]
                    cleanup_message = f"Container cleanup failed or was unconfirmed: {detail}"
                    error = f"{error}; {cleanup_message}" if error else cleanup_message
            except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                cleanup_message = f"Container cleanup failed or was unconfirmed: {cleanup_error}"
                error = f"{error}; {cleanup_message}" if error else cleanup_message
        elif container_creation_attempted:
            ownership = _container_ownership(container_name, experiment_id)
            if ownership == "owned":
                try:
                    cleanup = _run_docker(
                        ["docker", "rm", "--force", container_name],
                        timeout=CLEANUP_GRACE_SECONDS,
                    )
                    cleanup_succeeded = cleanup.returncode == 0
                    if not cleanup_succeeded:
                        detail = (cleanup.stderr.strip() or cleanup.stdout.strip() or f"exit code {cleanup.returncode}")[:512]
                        cleanup_message = f"Container cleanup failed or was unconfirmed: {detail}"
                        error = f"{error}; {cleanup_message}" if error else cleanup_message
                except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                    cleanup_message = f"Container cleanup failed or was unconfirmed: {cleanup_error}"
                    error = f"{error}; {cleanup_message}" if error else cleanup_message
            elif ownership == "missing":
                cleanup_succeeded = True
            elif ownership == "other":
                cleanup_message = "Generated container name belongs to another resource; it was left untouched."
                error = f"{error}; {cleanup_message}" if error else cleanup_message
            else:
                cleanup_message = "Container ownership could not be confirmed; cleanup was not attempted."
                error = f"{error}; {cleanup_message}" if error else cleanup_message

    duration = time.monotonic() - start_time
    passed = (
        not timed_out
        and not output_limited
        and oracle_completed
        and exit_code == 0
        and cleanup_succeeded
        and error is None
    )
    result_name = "PASS" if passed else "TIMEOUT" if timed_out else "OUTPUT_LIMIT" if output_limited else "FAIL"
    footer = "\n" + "\n".join(
        [
            f"Result: {result_name}",
            f"Oracle exit code: {exit_code if exit_code is not None else 'not available'}",
            f"Cleanup succeeded: {cleanup_succeeded}",
            f"Duration seconds: {duration:.2f}",
            f"Error: {error or 'none'}",
        ]
    ) + "\n"
    try:
        log.finish(footer)
    except ReplayError as log_error:
        log_message = f"Could not finish experiment log: {log_error}"
        error = f"{error}; {log_message}" if error else log_message
        passed = False
        oracle_completed = False
    return ReplayResult(
        passed,
        exit_code,
        timed_out,
        log_path,
        duration,
        output_limited,
        cleanup_succeeded,
        error,
        verified=oracle_completed,
        image_id=image,
        cache_message=cache_message,
    )
