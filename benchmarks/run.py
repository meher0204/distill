"""Run serial Distill benchmark measurements. Never execute fixture text on the host."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT / "src"))
    from dataset import BenchmarkCase, DEFAULT_DATASET, load_dataset
else:
    from .dataset import BenchmarkCase, DEFAULT_DATASET, load_dataset

from distill import __version__
from distill.cache import SCHEMA_VERSION
from distill.history import parse_history_records
from distill.replay import (
    DEFAULT_CPU_LIMIT, DEFAULT_MAX_LOG_BYTES, DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MEMORY_LIMIT, DEFAULT_PIDS_LIMIT, DEFAULT_WORKING_DIRECTORY,
    CLEANUP_JOURNAL_ENV, ProcessReapError, cleanup_recorded_experiments, defer_sigint, interrupt_scope,
    run_owned_command,
)

CONTAINER_USER = "65534:65534"
IMAGE_PATTERN = r"(?:debian|ubuntu)(?::[A-Za-z0-9][A-Za-z0-9_.-]*)?"
COUNT_FIELDS = (
    "candidate_callback_count", "cache_hit_count", "memo_reuse_count",
    "verified_pass_count", "verified_oracle_failure_count", "inconclusive_count",
)


class BenchmarkError(RuntimeError):
    """A benchmark prerequisite or measurement could not be validated."""


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def positive_seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def select_cases(cases: tuple[BenchmarkCase, ...], selection: str | None) -> tuple[BenchmarkCase, ...]:
    if selection is None:
        return cases
    ids = [part.strip() for part in selection.split(",")]
    if not all(ids) or len(set(ids)) != len(ids):
        raise BenchmarkError("Case selection must contain distinct, nonempty identifiers.")
    by_id = {case.id: case for case in cases}
    unknown = [case_id for case_id in ids if case_id not in by_id]
    if unknown:
        raise BenchmarkError(f"Unknown case identifiers: {', '.join(unknown)}.")
    return tuple(by_id[case_id] for case_id in ids)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", help="comma-separated case IDs (default: all)")
    parser.add_argument("--repetitions", type=positive_int, default=1)
    parser.add_argument("--image", default="debian:bookworm-slim")
    parser.add_argument("--output-dir", type=Path, required=True, help="new result directory")
    parser.add_argument("--outer-timeout", type=positive_seconds, default=900,
                        help="maximum seconds per minimize CLI invocation")
    parser.add_argument("--max-experiments", type=nonnegative_int, default=1000)
    return parser


def configuration_order(repetition: int) -> tuple[str, ...]:
    return ("A", "B", "C") if repetition % 2 else ("B", "C", "A")


def _safe_version(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_:-]{0,99}", value):
        raise BenchmarkError("Invalid environment version metadata.")
    return value


def _command_output(arguments: list[str]) -> str:
    try:
        result = run_owned_command(arguments, cwd=ROOT, timeout=20)
    except (OSError, subprocess.TimeoutExpired, UnicodeError, ProcessReapError) as error:
        raise BenchmarkError("Environment inspection command failed.") from error
    if result.returncode:
        raise BenchmarkError("Environment inspection command failed.")
    return result.stdout.strip()


@dataclass(frozen=True)
class ImageIdentity:
    image_id: str
    platform: str


def inspect_image(image: str) -> ImageIdentity:
    try:
        text = _command_output(["docker", "image", "inspect", "--format",
                                "{{.Id}}|{{.Os}}/{{.Architecture}}", image])
    except BenchmarkError as error:
        raise BenchmarkError("Selected Docker image is unavailable locally or the engine is unavailable.") from error
    parts = text.split("|")
    if (len(parts) != 2 or not re.fullmatch(r"sha256:[0-9a-f]{64}", parts[0])
            or not re.fullmatch(r"linux/[a-zA-Z0-9_]+", parts[1])):
        raise BenchmarkError("Docker returned an invalid image identity or platform.")
    return ImageIdentity(*parts)


def environment_metadata(image: str) -> dict:
    try:
        try:
            versions = json.loads(_command_output(["docker", "version", "--format", "{{json .}}"]))
        except BenchmarkError as error:
            raise BenchmarkError("Docker client or engine is unavailable.") from error
        client = _safe_version(versions["Client"]["Version"])
        server = _safe_version(versions["Server"]["Version"])
        commit = _command_output(["git", "rev-parse", "HEAD"])
        dirty = bool(_command_output(["git", "status", "--porcelain"]))
        if not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            raise BenchmarkError("Invalid Git commit metadata.")
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise BenchmarkError("Docker client or engine metadata unavailable.") from error
    identity = inspect_image(image)
    return {
        "git_commit": commit, "git_dirty": dirty, "distill_version": __version__,
        "python_version": platform.python_version(), "docker_client_version": client,
        "docker_server_version": server, "image": image, "image_id": identity.image_id,
        "image_platform": identity.platform, "host_os": platform.system(),
        "host_os_version": platform.release(), "host_architecture": platform.machine(),
        "dataset_sha256": hashlib.sha256(DEFAULT_DATASET.read_bytes()).hexdigest(),
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def cli_arguments(case: BenchmarkCase, config: str, history: Path, work: Path,
                  cache: Path, args: argparse.Namespace) -> list[str]:
    return [
        sys.executable, "-m", "distill", "minimize",
        "--history", str(history), "--verify", case.oracle,
        "--output", str(work / "reduced.txt"), "--report", str(work / "report.json"),
        "--log-dir", str(work / "logs"), "--cache", "disabled" if config == "A" else "enabled",
        "--cache-path", str(work / "unused-cache.sqlite3" if config == "A" else cache),
        "--image", args.image, "--network", "disabled", "--yes",
        "--container-user", CONTAINER_USER, "--timeout", str(case.timeout_seconds),
        "--max-output-bytes", str(DEFAULT_MAX_OUTPUT_BYTES),
        "--max-log-bytes", str(DEFAULT_MAX_LOG_BYTES),
        "--max-experiments", str(args.max_experiments),
    ]


@dataclass(frozen=True)
class Invocation:
    exit_code: int | None
    seconds: float
    outer_timeout: bool
    cleanup_confirmed: bool | None


class BenchmarkInterrupted(KeyboardInterrupt):
    def __init__(self, cleanup_confirmed: bool, seconds: float, started: bool = True):
        super().__init__()
        self.cleanup_confirmed = cleanup_confirmed
        self.seconds = seconds
        self.started = started


CLI_INTERRUPT_GRACE_SECONDS = 35


def private_directory(path: Path, *, exclusive: bool = False) -> None:
    """Create missing components privately; never chmod an existing directory."""
    try:
        path.mkdir(mode=0o700)
    except FileNotFoundError:
        if path.parent == path:
            raise
        private_directory(path.parent)
        private_directory(path, exclusive=exclusive)
    except FileExistsError:
        if exclusive or path.is_symlink() or not path.is_dir():
            raise
    else:
        if os.chmod in os.supports_follow_symlinks:
            os.chmod(path, 0o700, follow_symlinks=False)
        else:
            os.chmod(path, 0o700)


def private_file(path: Path, mode: str = "xb"):
    """Open a new private file exclusively, correcting restrictive umasks."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fd_mode = mode.replace("x", "w")
        stream = os.fdopen(descriptor, fd_mode, **({} if "b" in fd_mode else {"encoding": "utf-8"}))
    except BaseException:
        os.close(descriptor)
        raise
    return stream


@interrupt_scope()
def execute_cli(arguments: list[str], work: Path, outer_timeout: float) -> Invocation:
    """Keep raw CLI output in the private workspace, never in public results."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    journal = work / "cleanup-journal"
    private_directory(journal, exclusive=True)
    env[CLEANUP_JOURNAL_ENV] = str(journal)
    start = time.perf_counter()
    with private_file(work / "stdout.txt") as stdout, private_file(work / "stderr.txt") as stderr:
        process = None
        try:
            with defer_sigint():
                process = subprocess.Popen(arguments, cwd=ROOT, env=env, shell=False,
                                           stdout=stdout, stderr=stderr, start_new_session=True)
            code = process.wait(timeout=outer_timeout)
            return Invocation(code, time.perf_counter() - start, False, None)
        except subprocess.TimeoutExpired:
            try:
                confirmed = _stop_cli(process, work) if process is not None else False
            except KeyboardInterrupt as error:
                raise BenchmarkInterrupted(False, time.perf_counter() - start,
                                           process is not None) from error
            return Invocation(None, time.perf_counter() - start, True, confirmed)
        except KeyboardInterrupt as error:
            confirmed = _stop_cli(process, work) if process is not None else False
            raise BenchmarkInterrupted(confirmed, time.perf_counter() - start, process is not None) from error
        except OSError:
            if process is None:
                return Invocation(None, time.perf_counter() - start, False, False)
            _stop_cli(process, work)
            raise
        except BaseException:
            if process is not None:
                _stop_cli(process, work)
            raise


@defer_sigint(raise_pending=False)
def _stop_cli(process: subprocess.Popen, work: Path) -> bool:
    """Let Python unwind first. Escalation leaves creation state uncertain."""
    graceful = False
    try:
        process.send_signal(signal.SIGINT)
        code = process.wait(timeout=CLI_INTERRUPT_GRACE_SECONDS)
        graceful = code in (0, -signal.SIGINT, 128 + signal.SIGINT)
    except ProcessLookupError:
        graceful = False
    except subprocess.TimeoutExpired:
        terminated = False
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=2)
            terminated = True
        except ProcessLookupError:
            terminated = True
        except subprocess.TimeoutExpired:
            pass
        if not terminated:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
    cleaned = cleanup_recorded_experiments(work / "cleanup-journal")
    return graceful and cleaned


def _private_text(path: Path, limit: int = 128 * 1024) -> str:
    try:
        with path.open("rb") as stream:
            return stream.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return ""


def has_warm_cache(path: Path) -> bool:
    """Check that B produced a readable database with reusable offline results."""
    if not path.is_file() or path.is_symlink():
        return False
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                return False
            row = connection.execute(
                """SELECT 1 FROM results WHERE network_mode = 'none'
                   AND verified = 1 AND cleanup_succeeded = 1
                   AND ((status = 'PASS' AND exit_code = 0)
                     OR (status = 'FAIL' AND exit_code != 0)) LIMIT 1"""
            ).fetchone()
            return row is not None
    except (OSError, sqlite3.Error, ValueError):
        return False


@dataclass(frozen=True)
class LogFooter:
    result: str
    cleanup: bool
    error: str
    output: str


_FOOTER = re.compile(
    r"\nResult: (PASS|FAIL|TIMEOUT|OUTPUT_LIMIT)\n"
    r"Oracle exit code: (?:[0-9]+|not available)\n"
    r"Cleanup succeeded: (True|False)\n"
    r"Duration seconds: [0-9]+\.[0-9]+\nError: ([^\n]*)\n\Z"
)


def log_footer(path: Path) -> LogFooter | None:
    # Read the complete bounded Distill log. A partial read cannot prove cleanup.
    try:
        with path.open("rb") as stream:
            data = stream.read(DEFAULT_MAX_LOG_BYTES + 1)
        if len(data) > DEFAULT_MAX_LOG_BYTES:
            return None
        content = data.decode("utf-8", errors="strict")
    except (OSError, UnicodeError):
        return None
    match = _FOOTER.search(content)
    if not match:
        return None
    _, separator, output = content[:match.start()].partition("Combined container output follows:\n\n")
    if not separator:
        return None
    return LogFooter(match[1], match[2] == "True", match[3], output)


def timeout_evidence(work: Path) -> tuple[bool, bool | None]:
    """Read the final footer and require the marker in container output."""
    logs = list((work / "logs").glob("*.log"))
    if len(logs) != 1:
        return False, None
    footer = log_footer(logs[0])
    if footer is None:
        return False, None
    return (footer.result == "TIMEOUT"
            and footer.error == "Experiment timed out during replay or verification."
            and "bench_oracle_started" in footer.output.splitlines()), footer.cleanup


def _result_line(work: Path) -> str | None:
    # Distill writes its result label to stderr. Ignore echoed arguments and
    # free-form reasons, which may contain arbitrary command text.
    lines = _private_text(work / "stderr.txt").splitlines()
    labels = [line for line in lines if line.startswith("Result: ")]
    return labels[0] if len(labels) == 1 else None


def cleanup_evidence(work: Path, invocation: Invocation) -> bool | None:
    if invocation.outer_timeout:
        return False
    if invocation.exit_code is None:
        return True  # Popen failed before a CLI process was created.
    if invocation.exit_code == 0:
        return True  # Distill only exits zero after verified completion.
    logs = list((work / "logs").glob("*.log"))
    stderr = _private_text(work / "stderr.txt").splitlines()
    stdout = _private_text(work / "stdout.txt").splitlines()
    label = _result_line(work)
    if not logs:
        # These exact runner messages are emitted before replay is called.
        reasons = [line.removeprefix("Reason: ") for line in stderr if line.startswith("Reason: ")]
        if label == "Result: INCOMPLETE BASELINE" and len(reasons) == 1 and (
            re.fullmatch(r"Image '[^'\n]+' is not available locally and network access is disabled\.", reasons[0])
            or reasons[0].startswith("Docker image inspection failed:")
            or reasons[0] == "Docker executable was not found. Install Docker and ensure it is on PATH."
        ):
            return True
        return None
    callbacks = [re.fullmatch(r"Diagnostic summary: callbacks=([0-9]+), .*", line) for line in stdout]
    counts = [int(match[1]) for match in callbacks if match]
    if label == "Result: INCOMPLETE EXPERIMENT":
        if len(counts) != 1 or len(logs) != counts[0] + 1:
            return None
    elif label in {"Result: INCOMPLETE BASELINE", "Result: ORIGINAL HISTORY FAILED VERIFICATION"}:
        if len(logs) != 1:
            return None
    else:
        # Other failures can occur after execution; require all logged
        # experiments to have a complete footer and a matching callback count.
        if len(counts) != 1 or len(logs) != counts[0] + 1:
            return None
    for path in logs:
        footer = log_footer(path)
        if footer is None:
            # Cache logs describe a previously verified, cleaned execution.
            content = _private_text(path)
            if not re.fullmatch(
                r"Result: CACHED (?:PASS|FAIL)\nExecution: skipped; prior complete verification reused\.\n"
                r"Cache key: [0-9a-f]+\nVerified at: [^\n]+\nImage ID: [^\n]+\n"
                r"Configuration fingerprint: [0-9a-f]+\nOracle exit code: [0-9]+\n"
                r"Cleanup succeeded: True\n", content
            ):
                return None
        elif not footer.cleanup:
            return False
    # A finalization failure can leave an apparently complete earlier footer.
    if any(line.startswith("Reason: ") and "Could not finish experiment log:" in line for line in stderr):
        return None
    return True


def _command_count(history: str) -> int:
    return sum(not record.is_blank for record in parse_history_records(history))


def parse_report(report: object, case: BenchmarkCase, reduced: str, config: str) -> dict:
    if not isinstance(report, dict) or report.get("status") != "complete_1_minimal":
        raise BenchmarkError("Report is not a complete 1-minimal result.")
    keys = ("original_command_count", "reduced_command_count", *COUNT_FIELDS)
    if any(type(report.get(key)) is not int or report[key] < 0 for key in keys):
        raise BenchmarkError("Report counters must be nonnegative integers.")
    original = _command_count(case.materialize_history())
    reduced_count = _command_count(reduced)
    callbacks = report["candidate_callback_count"]
    hits = report["cache_hit_count"]
    if (report["original_command_count"] != original
            or report["reduced_command_count"] != reduced_count or reduced_count > original
            or hits > callbacks or (config == "A" and hits != 0)
            or report["verified_pass_count"] + report["verified_oracle_failure_count"]
            + report["inconclusive_count"] != callbacks or report["inconclusive_count"] != 0):
        raise BenchmarkError("Report counters disagree with the histories or configuration.")
    return {
        "reduced_command_count": reduced_count,
        "reduction_percent": 100.0 * (original - reduced_count) / original,
        **{key: report[key] for key in COUNT_FIELDS},
        "cache_hit_rate": hits / callbacks if callbacks else None,
        "candidate_fresh_execution_attempts": callbacks - hits,
        "baseline_fresh_attempts": 1,
        "cleanup_confirmed": True,
        "distill_status": report["status"],
    }


def empty_record(case: BenchmarkCase, config: str, repetition: int) -> dict:
    history = case.materialize_history()
    return {
        "case_id": case.id, "category": case.category, "configuration": config,
        "repetition": repetition, "benchmark_status": None, "failure_reason": None,
        "original_physical_lines": len(parse_history_records(history)),
        "original_command_count": _command_count(history), "reduced_command_count": None,
        "reduction_percent": None, "minimization_seconds": None,
        **{key: None for key in COUNT_FIELDS}, "cache_hit_rate": None,
        "candidate_fresh_execution_attempts": None, "baseline_fresh_attempts": None,
        "baseline_fresh_required": True, "cli_exit_status": None, "distill_status": None,
        "cleanup_confirmed": None, "fresh_output_verified": None,
        "independent_1_minimal": None,
        "run_id": None, "original_sha256": None, "reduced_sha256": None, "report_sha256": None,
    }


def classify_invocation(case: BenchmarkCase, config: str, work: Path, invocation: Invocation) -> dict:
    if invocation.outer_timeout:
        return {"benchmark_status": "outer_timeout", "failure_reason": "outer_timeout",
                "cleanup_confirmed": False}
    if invocation.exit_code is None:
        return {"benchmark_status": "environment_failure", "failure_reason": "cli_start_failed",
                "cleanup_confirmed": True}
    output = work / "reduced.txt"
    report_path = work / "report.json"
    if invocation.exit_code == 0:
        if case.expected_status == "baseline_timeout":
            return {"benchmark_status": "unexpected_baseline_outcome",
                    "failure_reason": "expected_timeout_did_not_occur"}
        if not output.is_file() or not report_path.is_file():
            return {"benchmark_status": "publication_failure", "failure_reason": "missing_artifact"}
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            reduced = output.read_bytes().decode("utf-8")
            metrics = parse_report(report, case, reduced, config)
        except (OSError, UnicodeError, ValueError, BenchmarkError) as error:
            return {"benchmark_status": "invalid_report", "failure_reason": "invalid_report_or_history"}
        return {"benchmark_status": "complete", **metrics}

    label = _result_line(work)
    cleanup = cleanup_evidence(work, invocation)
    if case.expected_status == "baseline_timeout":
        evidence, footer_cleanup = timeout_evidence(work)
        if (evidence and footer_cleanup is True and cleanup is True
                and not output.exists() and not report_path.exists()
                and label == "Result: INCOMPLETE BASELINE"
                and "Reason: Experiment timed out during replay or verification." in
                    _private_text(work / "stderr.txt").splitlines()):
            return {"benchmark_status": "expected_timeout", "failure_reason": "baseline_timeout",
                    "baseline_fresh_attempts": 1, "cleanup_confirmed": True}
        if cleanup is not True:
            return {"benchmark_status": "incomplete_baseline", "failure_reason": "cleanup_unconfirmed",
                    "cleanup_confirmed": cleanup}
    labels = {
        "Result: OUTPUT PUBLICATION FAILED": ("publication_failure", "publication_failed"),
        "Result: REPORT PUBLICATION FAILED": ("publication_failure", "publication_failed"),
        "Result: INCOMPLETE — EXPERIMENT LIMIT REACHED": ("experiment_limit", "experiment_limit"),
        "Result: INCOMPLETE EXPERIMENT": ("incomplete_candidate", "candidate_incomplete"),
        "Result: ORIGINAL HISTORY FAILED VERIFICATION": ("baseline_failure", "baseline_oracle_failed"),
        "Result: INCOMPLETE BASELINE": ("incomplete_baseline", "baseline_incomplete"),
    }
    kind, reason = labels.get(label, ("inconclusive_failure", "unrecognized_cli_failure"))
    if label in {"Result: INCOMPLETE BASELINE", "Result: INCOMPLETE EXPERIMENT"} and cleanup is True:
        reasons = [line for line in _private_text(work / "stderr.txt").splitlines() if line.startswith("Reason: ")]
        if len(reasons) == 1 and (
            reasons[0].startswith("Reason: Docker could not start the experiment container:")
            or reasons[0].startswith("Reason: Docker execution failed:")
            or re.fullmatch(r"Reason: Image '[^'\n]+' is not available locally and network access is disabled\.", reasons[0])
            or reasons[0].startswith("Reason: Docker image inspection failed:")
            or reasons[0] == "Reason: Docker executable was not found. Install Docker and ensure it is on PATH."
        ):
            kind, reason = "environment_failure", "docker_unavailable"
    return {"benchmark_status": kind, "failure_reason": reason, "cleanup_confirmed": cleanup}


def _write_json(path: Path, value: dict) -> None:
    with private_file(path, "w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _replace_state(path: Path, state: dict) -> None:
    temporary = path.with_name(f".run-state-{uuid.uuid4().hex}.tmp")
    created = False
    try:
        with private_file(temporary, "w") as stream:
            created = True
            json.dump(state, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if created:
            temporary.unlink(missing_ok=True)


def expected_identities(cases: tuple[BenchmarkCase, ...], repetitions: int) -> list[dict]:
    return [{"case_id": case.id, "repetition": repetition, "configuration": config}
            for repetition in range(1, repetitions + 1) for case in cases
            for config in configuration_order(repetition)]


def validate_measurements(path: Path, expected: list[dict]) -> None:
    wanted = {(r["case_id"], r["repetition"], r["configuration"]) for r in expected}
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["case_id"], row["repetition"], row["configuration"])
            if key in seen or key not in wanted:
                raise BenchmarkError("Duplicate or unexpected measurement identity.")
            seen.add(key)
    if len(wanted) != len(expected) or seen != wanted:
        raise BenchmarkError("Missing measurement identities.")


def private_manifest(run_id: str, cases: tuple[BenchmarkCase, ...], repetitions: int,
                     metadata: dict) -> dict:
    entries = []
    for repetition in range(1, repetitions + 1):
        for case in cases:
            base = f"{case.id}-{repetition}"
            for config in configuration_order(repetition):
                entries.append({"case_id": case.id, "repetition": repetition,
                                "configuration": config, "history": f"{base}/history.txt",
                                "work_directory": f"{base}/{config}",
                                "cache": None if config == "A" else f"{base}/cache.sqlite3",
                                "oracle": case.oracle, "timeout_seconds": case.timeout_seconds})
    return {"run_id": run_id, "settings": metadata["settings"], "image": metadata["image"],
            "image_id": metadata["image_id"], "image_platform": metadata["image_platform"],
            "dataset_sha256": metadata["dataset_sha256"], "configurations": entries}


def append_measurement(stream, record: dict) -> None:
    data = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with defer_sigint():
        offset = stream.tell()
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            # Preserve the preceding complete records on a failed write.
            stream.seek(offset)
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
            raise


def progress(position, total, case_id, repetition, config, outcome, seconds=None):
    cache = {"A": "disabled", "B": "cold", "C": "warm"}[config]
    elapsed = "" if seconds is None else f" elapsed={seconds:.1f}s"
    print(f"[{position}/{total}] {case_id} repetition={repetition} "
          f"config={config} cache={cache} {outcome}{elapsed}", file=sys.stderr, flush=True)


def run_benchmark(args: argparse.Namespace, cases: tuple[BenchmarkCase, ...],
                  metadata: dict, private_root: Path) -> bool:
    try:
        with interrupt_scope():
            return _run_benchmark(args, cases, metadata, private_root)
    except KeyboardInterrupt as error:
        with defer_sigint(raise_pending=False):
            state_path = args.output_dir / "run_state.json"
            expected = expected_identities(cases, args.repetitions)
            state = {"schema_version": 1, "run_id": metadata.get("run_id"),
                     "expected_configuration_count": len(expected),
                     "expected_configurations": expected}
            if state_path.is_file():
                try:
                    state.update(json.loads(state_path.read_text(encoding="utf-8")))
                except (ValueError, OSError):
                    pass
            confirmed = getattr(error, "cleanup_confirmed", False) is True
            state.update(status="safety_aborted", orchestration_complete=False,
                         all_outcomes_successful=False,
                         stop_reason=("interrupted_cleanup_confirmed" if confirmed
                                      else "interrupted_cleanup_unconfirmed"))
            _replace_state(state_path, state)
        raise


def _run_benchmark(args: argparse.Namespace, cases: tuple[BenchmarkCase, ...],
                   metadata: dict, private_root: Path) -> bool:
    """Run a preflighted benchmark, recording failures and skips as well as successes."""
    identity = ImageIdentity(metadata["image_id"], metadata["image_platform"])
    ok = True
    stop_reason = None
    expected = expected_identities(cases, args.repetitions)
    state = {"schema_version": 1, "run_id": metadata.get("run_id"),
             "status": "incomplete", "expected_configuration_count": len(expected),
             "expected_configurations": expected, "orchestration_complete": False,
             "all_outcomes_successful": None, "stop_reason": None}
    state_path = args.output_dir / "run_state.json"
    _replace_state(state_path, state)
    position = 0
    with private_file(args.output_dir / "measurements.jsonl", "w") as results:
        for repetition in range(1, args.repetitions + 1):
            for case in cases:
                base = private_root / f"{case.id}-{repetition}"
                private_directory(base, exclusive=True)
                history = base / "history.txt"
                with private_file(history) as stream:
                    stream.write(case.materialize_history().encode("utf-8"))
                cache = base / "cache.sqlite3"
                cold_complete = False
                for config in configuration_order(repetition):
                    position += 1
                    record = empty_record(case, config, repetition)
                    record["run_id"] = metadata["run_id"]
                    reason = stop_reason
                    if not reason and config == "C" and case.expected_status == "baseline_timeout":
                        reason = "timeout_fixture_has_no_warm_cache"
                    if not reason and config == "C" and not cold_complete:
                        reason = "cold_cache_not_available"
                    if reason:
                        record.update(benchmark_status="skipped", failure_reason=reason)
                        append_measurement(results, record)
                        progress(position, len(expected), case.id, repetition, config, "SKIPPED")
                        continue
                    progress(position, len(expected), case.id, repetition, config, "START")
                    work = base / config
                    private_directory(work, exclusive=True)
                    try:
                        observed = inspect_image(args.image)
                        if observed != identity:
                            stop_reason = "image_identity_changed"
                            raise BenchmarkError("image_identity_changed")
                    except BenchmarkError:
                        stop_reason = stop_reason or "image_identity_unconfirmed"
                        record.update(benchmark_status="environment_failure",
                                      failure_reason=stop_reason)
                        ok = False
                        append_measurement(results, record)
                        progress(position, len(expected), case.id, repetition, config, "FAILED")
                        continue
                    if config == "B" and (cache.exists() or cache.is_symlink()):
                        record.update(benchmark_status="environment_failure", failure_reason="cold_cache_exists")
                        stop_reason = "cold_cache_exists"
                        ok = False
                        append_measurement(results, record)
                        progress(position, len(expected), case.id, repetition, config, "FAILED")
                        continue
                    try:
                        invocation = execute_cli(cli_arguments(case, config, history, work, cache, args),
                                                 work, args.outer_timeout)
                    except KeyboardInterrupt as error:
                        with defer_sigint(raise_pending=False):
                            confirmed = getattr(error, "cleanup_confirmed", False) is True
                            if getattr(error, "started", False):
                                stop_reason = ("interrupted_cleanup_confirmed" if confirmed
                                               else "interrupted_cleanup_unconfirmed")
                                record.update(benchmark_status="interrupted", failure_reason=stop_reason,
                                              cleanup_confirmed=confirmed)
                                append_measurement(results, record)
                                progress(position, len(expected), case.id, repetition, config, "INTERRUPTED",
                                         getattr(error, "seconds", None))
                        raise
                    record.update(minimization_seconds=invocation.seconds,
                                  cli_exit_status=invocation.exit_code)
                    # Distill publishes these into our new private directory. Its
                    # temporary files can inherit a restrictive process umask.
                    for artifact in (work / "reduced.txt", work / "report.json"):
                        if artifact.exists() and not artifact.is_symlink():
                            os.chmod(artifact, 0o600, follow_symlinks=False)
                    record.update(classify_invocation(case, config, work, invocation))
                    if record["benchmark_status"] == "complete":
                        try:
                            paths = (history, work / "reduced.txt", work / "report.json")
                            if any(path.is_symlink() or not path.is_file() for path in paths):
                                raise OSError("Invalid artifact")
                            hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
                            record.update(zip(("original_sha256", "reduced_sha256", "report_sha256"), hashes))
                        except OSError:
                            record.update(benchmark_status="invalid_report", failure_reason="artifact_hash_failed")
                    if invocation.outer_timeout:
                        stop_reason = ("outer_timeout_cleanup_confirmed" if invocation.cleanup_confirmed
                                       else "outer_timeout_cleanup_unconfirmed")
                        record["cleanup_confirmed"] = invocation.cleanup_confirmed is True
                    elif cleanup_evidence(work, invocation) is not True:
                        stop_reason = "container_cleanup_unconfirmed"
                        record["cleanup_confirmed"] = False
                    if not stop_reason:
                        try:
                            observed = inspect_image(args.image)
                            if observed != identity:
                                stop_reason = "image_identity_changed"
                                raise BenchmarkError("image_identity_changed")
                        except BenchmarkError:
                            # Do not retain metrics from an unconfirmed image comparison.
                            stop_reason = stop_reason or "image_identity_unconfirmed"
                            record = empty_record(case, config, repetition)
                            record["run_id"] = metadata["run_id"]
                            record.update(benchmark_status="environment_failure",
                                          failure_reason=stop_reason,
                                          minimization_seconds=invocation.seconds,
                                          cli_exit_status=invocation.exit_code)
                    if config == "B":
                        cold_complete = record["benchmark_status"] == "complete" and has_warm_cache(cache)
                        if record["benchmark_status"] == "complete" and not cold_complete:
                            record.update(benchmark_status="environment_failure", failure_reason="cold_cache_missing")
                    expected_status = "expected_timeout" if case.expected_status == "baseline_timeout" else "complete"
                    if record["benchmark_status"] != expected_status:
                        ok = False
                    if record["benchmark_status"] != "complete":
                        for key in ("original_sha256", "reduced_sha256", "report_sha256"):
                            record[key] = None
                    append_measurement(results, record)
                    progress(position, len(expected), case.id, repetition, config,
                             "COMPLETE" if record["benchmark_status"] == "complete"
                             else record["benchmark_status"].upper(), invocation.seconds)
    validate_measurements(args.output_dir / "measurements.jsonl", expected)
    state.update(status="safety_aborted" if stop_reason else "completed",
                 orchestration_complete=stop_reason is None,
                 all_outcomes_successful=ok and stop_reason is None, stop_reason=stop_reason)
    _replace_state(state_path, state)
    return ok and stop_reason is None


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if not re.fullmatch(IMAGE_PATTERN, args.image):
        parser.error("--image must be a Debian or Ubuntu image name with an optional tag")
    if os.path.lexists(args.output_dir):
        parser.error("--output-dir already exists")
    try:
        cases = select_cases(load_dataset(), args.cases)
        metadata = environment_metadata(args.image)
        metadata.update(
            settings={"network": "disabled", "container_user": CONTAINER_USER,
                      "max_output_bytes": DEFAULT_MAX_OUTPUT_BYTES, "max_log_bytes": DEFAULT_MAX_LOG_BYTES,
                      "memory_limit": DEFAULT_MEMORY_LIMIT, "cpu_limit": DEFAULT_CPU_LIMIT,
                      "pids_limit": DEFAULT_PIDS_LIMIT, "working_directory": DEFAULT_WORKING_DIRECTORY,
                      "max_experiments": args.max_experiments, "outer_timeout_seconds": args.outer_timeout,
                      "experiment_timeout_seconds_by_case": {case.id: case.timeout_seconds for case in cases}},
            selected_cases=[case.id for case in cases], repetitions=args.repetitions,
        )
        run_id = uuid.uuid4().hex
        metadata["run_id"] = run_id
        private_root = Path(tempfile.gettempdir()) / f"distill-benchmark-{run_id}"
        private_directory(args.output_dir, exclusive=True)
        private_directory(private_root, exclusive=True)
        _write_json(private_root / "manifest.json", private_manifest(run_id, cases, args.repetitions, metadata))
        print(f"Private benchmark artifacts retained at {private_root}", file=sys.stderr)
        _write_json(args.output_dir / "metadata.json", metadata)
        return 0 if run_benchmark(args, cases, metadata, private_root) else 1
    except (BenchmarkError, OSError, ValueError) as error:
        # Avoid printing subprocess output or paths from environment inspection.
        message = str(error) if isinstance(error, BenchmarkError) else type(error).__name__
        print(f"Benchmark could not run: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
