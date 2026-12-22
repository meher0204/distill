from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from distill.cache import CacheError, DEFAULT_CACHE_PATH, ResultCache
from distill.minimize import (
    CandidateOutcome,
    HistoryFormatError,
    MinimizationResult,
    MinimizationStatus,
    UnsupportedHistoryError,
    classify_candidate,
    ddmin,
    parse_history_records,
    preflight_history,
)
from distill.replay import (
    DEFAULT_IMAGE,
    DEFAULT_MAX_LOG_BYTES,
    DEFAULT_MAX_OUTPUT_BYTES,
    ReplayError,
    ReplayResult,
    read_history,
)
from distill.runner import run_experiment


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="distill", description="Replay a command history in Docker.")
    subparsers = parser.add_subparsers(dest="action", required=True)
    replay_parser = subparsers.add_parser("replay", help="run a history and verification command")
    replay_parser.add_argument("--cache", choices=("enabled", "disabled"), default="enabled", help="use exact-result cache when offline (default: enabled)")
    replay_parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH, help="SQLite result cache (default: .distill/cache.sqlite3)")
    replay_parser.add_argument("--history", required=True, type=Path, help="plain-text file with one Bash command per line")
    replay_parser.add_argument("--verify", required=True, help="user-supplied verification command (the oracle)")
    replay_parser.add_argument("--timeout", type=int, default=300, help="overall replay timeout in seconds (default: 300)")
    replay_parser.add_argument("--network", choices=("enabled", "disabled"), default="enabled", help="container network access (default: enabled)")
    replay_parser.add_argument("--image", default=DEFAULT_IMAGE, help=f"Debian or Ubuntu Docker image (default: {DEFAULT_IMAGE})")
    replay_parser.add_argument("--log-dir", type=Path, default=Path(".distill/logs"), help="experiment log directory (default: .distill/logs)")
    replay_parser.add_argument("--max-output-bytes", type=int, default=DEFAULT_MAX_OUTPUT_BYTES, help="maximum combined container output to capture")
    replay_parser.add_argument("--max-log-bytes", type=int, default=DEFAULT_MAX_LOG_BYTES, help="maximum complete experiment log size")
    replay_parser.add_argument("--container-user", default="65534:65534", help="container UID:GID (default: non-root 65534:65534; use 0:0 for system package installs)")
    replay_parser.add_argument("--yes", action="store_true", help="explicitly confirm execution without an interactive prompt")

    minimize_parser = subparsers.add_parser(
        "minimize",
        help="reduce a passing history while preserving recognized shell-state dependencies",
        description=(
            "Reduce a passing history with delta debugging. Recognized shell-state "
            "dependencies are grouped during the main reduction; candidates use the "
            "Docker runner and oracle (eligible cache results may be reused), and a "
            "final individual-record sweep establishes 1-minimality."
        ),
    )
    minimize_parser.add_argument("--history", required=True, type=Path, help="plain-text history with one command per physical line")
    minimize_parser.add_argument("--verify", required=True, help="user-supplied verification command (the oracle)")
    minimize_parser.add_argument("--output", required=True, type=Path, help="new path for the completed reduced history")
    minimize_parser.add_argument("--report", type=Path, help="new path for a JSON diagnostics report, published only after complete 1-minimality")
    minimize_parser.add_argument("--max-experiments", type=int, default=1000, help="maximum candidate runner calls, including cache hits but excluding the mandatory fresh baseline (default: 1000)")
    minimize_parser.add_argument("--cache", choices=("enabled", "disabled"), default="enabled", help="use exact-result cache for eligible offline candidates (default: enabled)")
    minimize_parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH, help="SQLite result cache (default: .distill/cache.sqlite3)")
    minimize_parser.add_argument("--timeout", type=int, default=300, help="timeout per Docker replay in seconds (default: 300)")
    minimize_parser.add_argument("--network", choices=("enabled", "disabled"), default="enabled", help="container network access (default: enabled)")
    minimize_parser.add_argument("--image", default=DEFAULT_IMAGE, help=f"Debian or Ubuntu Docker image (default: {DEFAULT_IMAGE})")
    minimize_parser.add_argument("--log-dir", type=Path, default=Path(".distill/logs"), help="experiment log directory (default: .distill/logs)")
    minimize_parser.add_argument("--max-output-bytes", type=int, default=DEFAULT_MAX_OUTPUT_BYTES, help="maximum combined container output to capture")
    minimize_parser.add_argument("--max-log-bytes", type=int, default=DEFAULT_MAX_LOG_BYTES, help="maximum complete experiment log size")
    minimize_parser.add_argument("--container-user", default="65534:65534", help="container UID:GID (default: non-root 65534:65534; use 0:0 for system package installs)")
    minimize_parser.add_argument("--yes", action="store_true", help="explicitly confirm execution without an interactive prompt")

    cache_parser = subparsers.add_parser("cache", help="manage the local experiment cache")
    cache_subparsers = cache_parser.add_subparsers(dest="cache_action", required=True)
    clear_parser = cache_subparsers.add_parser("clear", help="remove all cached experiment results")
    clear_parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH, help="SQLite result cache (default: .distill/cache.sqlite3)")
    return parser


def _confirm(args: argparse.Namespace, command_count: int) -> bool:
    network = "enabled" if args.network == "enabled" else "disabled"
    print(f"Image: {args.image}")
    print(f"Commands: {command_count}")
    print(f"Verification: {args.verify}")
    print(f"Network: {network}")
    print(f"Timeout: {args.timeout} seconds")
    print(f"Container user: {args.container_user}")
    print(f"Maximum output: {args.max_output_bytes} bytes; maximum log: {args.max_log_bytes} bytes")
    print(f"Cache: {args.cache}; database: {args.cache_path}")
    if args.yes:
        return True
    if not sys.stdin.isatty():
        print("Refusing to execute without confirmation. Re-run with --yes to confirm.", file=sys.stderr)
        return False
    try:
        answer = input("Type RUN to execute this history in Docker: ")
    except EOFError:
        return False
    return answer == "RUN"


def _valid_image(image: str) -> bool:
    return re.fullmatch(r"(?:debian|ubuntu)(?::[A-Za-z0-9][A-Za-z0-9_.-]*)?", image) is not None


def _read_minimize_history(path: Path) -> tuple[str, int]:
    """Read exact UTF-8 text without universal-newline conversion."""
    try:
        with path.open("r", encoding="utf-8", newline="") as history_file:
            history = history_file.read()
    except (OSError, UnicodeError) as error:
        raise ReplayError(f"Could not read history file: {error}") from error
    records = parse_history_records(history)
    preflight_history(records)
    command_count = sum(not record.is_blank for record in records)
    if command_count == 0:
        raise ReplayError("History file must contain at least one command.")
    return history, command_count


def _confirm_minimize(args: argparse.Namespace, command_count: int) -> bool:
    print(f"Image: {args.image}")
    print(f"Commands: {command_count}")
    print(f"Verification: {args.verify}")
    print(f"Network: {args.network}")
    print(f"Timeout per replay: {args.timeout} seconds")
    print(f"Maximum candidate experiments: {args.max_experiments}")
    print(f"Container user: {args.container_user}")
    print(f"Maximum output: {args.max_output_bytes} bytes; maximum log: {args.max_log_bytes} bytes")
    cache_description = (
        f"{args.cache} (network-enabled candidates bypass cache)"
        if args.network == "enabled"
        else args.cache
    )
    print(f"Cache: {cache_description}; database: {args.cache_path}")
    if args.yes:
        return True
    if not sys.stdin.isatty():
        print("Refusing to execute without confirmation. Re-run with --yes to confirm.", file=sys.stderr)
        return False
    try:
        answer = input("Type RUN to verify and minimize this history in Docker: ")
    except EOFError:
        return False
    return answer == "RUN"


def _publish_output_exclusive(path: Path, history: str) -> None:
    """Atomically publish a fully flushed file without replacing any path."""
    temporary_fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.distill-", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    fd_open = True
    try:
        with os.fdopen(temporary_fd, "wb") as temporary_file:
            fd_open = False
            temporary_file.write(history.encode("utf-8"))
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        # A hard-link creation is atomic and fails if the destination exists.
        os.link(temporary_path, path)
    finally:
        if fd_open:
            os.close(temporary_fd)
        try:
            temporary_path.unlink()
        except OSError:
            pass


def _diagnostic_report_json(result: MinimizationResult) -> str:
    """Serialize structured minimizer diagnostics without command/output data."""
    report = {
        "status": result.status.value,
        "stop_reason": (
            "Completed: the final individual deletion sweep established 1-minimality."
            if result.status is MinimizationStatus.COMPLETE
            else result.message
        ),
        "original_command_count": result.original_command_count,
        "reduced_command_count": result.reduced_command_count,
        "candidate_callback_count": result.candidate_experiments,
        "cache_hit_count": result.cache_hits,
        "memo_reuse_count": result.memo_reuses,
        "verified_pass_count": result.verified_passes,
        "verified_oracle_failure_count": result.verified_oracle_failures,
        "inconclusive_count": result.inconclusive_outcomes,
        "candidate_events": [
            {
                "sequence": event.sequence,
                "phase": event.phase.value,
                "candidate_line_numbers": list(event.candidate_line_numbers),
                "proposed_removal_line_numbers": list(event.proposed_removal_line_numbers),
                "outcome": event.outcome.value,
                "exit_code": event.exit_code,
                "cache_hit": event.cache_hit,
                "memo_reused": event.memo_reused,
                "dependency_groups": [
                    {
                        "line_numbers": list(group.line_numbers),
                        "reasons": list(group.reasons),
                    }
                    for group in event.dependency_groups
                ],
            }
            for event in result.diagnostics
        ],
    }
    return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _print_diagnostic_summary(
    *,
    candidate_callbacks: int = 0,
    cache_hits: int = 0,
    memo_reuses: int = 0,
    verified_passes: int = 0,
    verified_oracle_failures: int = 0,
    inconclusive: int = 0,
) -> None:
    print(
        "Diagnostic summary: "
        f"callbacks={candidate_callbacks}, cache_hits={cache_hits}, "
        f"memo_reuses={memo_reuses}, verified_passes={verified_passes}, "
        f"verified_oracle_failures={verified_oracle_failures}, "
        f"inconclusive={inconclusive}"
    )


def _minimize(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.timeout < 1:
        parser.error("--timeout must be at least 1 second")
    if args.max_experiments < 0:
        parser.error("--max-experiments must be nonnegative")
    if args.max_output_bytes < 1:
        parser.error("--max-output-bytes must be at least 1")
    if args.max_log_bytes < 4096:
        parser.error("--max-log-bytes must be at least 4096")
    if re.fullmatch(r"\d+:\d+", args.container_user) is None:
        parser.error("--container-user must be a UID:GID pair, such as 65534:65534 or 0:0")
    if not args.verify.strip():
        parser.error("--verify must not be empty")
    if not _valid_image(args.image):
        parser.error("--image must be an official Debian or Ubuntu image name, optionally with a tag")

    try:
        history, command_count = _read_minimize_history(args.history)
    except (ReplayError, HistoryFormatError, UnsupportedHistoryError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    try:
        input_path = args.history.resolve(strict=True)
        output_path = args.output.resolve(strict=False)
        report_path = args.report.resolve(strict=False) if args.report is not None else None
    except OSError as error:
        print(f"Error resolving history/output path: {error}", file=sys.stderr)
        return 2
    if input_path == output_path:
        print("Error: output path must differ from the original history.", file=sys.stderr)
        return 2
    if args.output.exists() or args.output.is_symlink():
        print("Error: output destination already exists; it will not be overwritten.", file=sys.stderr)
        return 2
    if not args.output.parent.is_dir():
        print("Error: output directory does not exist.", file=sys.stderr)
        return 2
    if report_path is not None:
        if report_path in {input_path, output_path}:
            print(
                "Error: report path must differ from the history and reduced output paths.",
                file=sys.stderr,
            )
            return 2
        if args.report.exists() or args.report.is_symlink():
            print("Error: report destination already exists; it will not be overwritten.", file=sys.stderr)
            return 2
        if not args.report.parent.is_dir():
            print("Error: report directory does not exist.", file=sys.stderr)
            return 2

    if not _confirm_minimize(args, command_count):
        print("Experiment cancelled.", file=sys.stderr)
        return 2

    experiment_options = {
        "verification_command": args.verify,
        "timeout_seconds": args.timeout,
        "network_enabled": args.network == "enabled",
        "image": args.image,
        "log_dir": args.log_dir,
        "max_output_bytes": args.max_output_bytes,
        "max_log_bytes": args.max_log_bytes,
        "container_user": args.container_user,
        "cache_path": args.cache_path,
    }

    try:
        # The original is always run in a fresh Docker container. It never
        # reads from or writes to the result cache.
        baseline = run_experiment(
            history=history,
            cache_enabled=False,
            **experiment_options,
        )
    except (ReplayError, OSError, subprocess.TimeoutExpired) as error:
        print("Result: INCOMPLETE BASELINE", file=sys.stderr)
        print(f"Reason: {error}", file=sys.stderr)
        print(f"Original command count: {command_count}")
        print("Candidate experiments: 0")
        print("Cache hits: 0")
        _print_diagnostic_summary()
        print("1-minimality: not established")
        return 2

    baseline_outcome = classify_candidate(baseline)
    if baseline.cache_hit:
        baseline_outcome = CandidateOutcome.INCOMPLETE
    if baseline_outcome is not CandidateOutcome.PASS or baseline.cache_hit:
        print(
            "Result: ORIGINAL HISTORY FAILED VERIFICATION"
            if baseline_outcome is CandidateOutcome.ORACLE_FAIL
            else "Result: INCOMPLETE BASELINE",
            file=sys.stderr,
        )
        reason = baseline.error or (
            "the original baseline came from cache"
            if baseline.cache_hit
            else "baseline was not a fresh verified Docker PASS"
        )
        print(f"Reason: {reason}", file=sys.stderr)
        print(f"Original command count: {command_count}")
        print("Candidate experiments: 0")
        print("Cache hits: 0")
        _print_diagnostic_summary()
        print("1-minimality: not established")
        print(f"Baseline log: {baseline.log_path}")
        return 1 if baseline_outcome is CandidateOutcome.ORACLE_FAIL else 2

    last_candidate: ReplayResult | None = None

    def test_candidate(candidate_history: str) -> ReplayResult:
        nonlocal last_candidate
        try:
            last_candidate = run_experiment(
                history=candidate_history,
                cache_enabled=args.cache == "enabled",
                **experiment_options,
            )
        except (ReplayError, OSError, subprocess.TimeoutExpired) as error:
            # Convert runner-level exceptions into an explicitly unverified
            # ReplayResult so ddmin's shared classifier aborts safely.
            last_candidate = ReplayResult(
                passed=False,
                exit_code=None,
                timed_out=False,
                log_path=args.log_dir / "candidate-runner-error.log",
                duration_seconds=0.0,
                cleanup_succeeded=False,
                error=f"Candidate runner infrastructure error: {error}",
                verified=False,
            )
        return last_candidate

    reduction = ddmin(
        history,
        baseline,
        test_candidate,
        max_experiments=args.max_experiments,
    )
    print(f"Original command count: {reduction.original_command_count}")
    _print_diagnostic_summary(
        candidate_callbacks=reduction.candidate_experiments,
        cache_hits=reduction.cache_hits,
        memo_reuses=reduction.memo_reuses,
        verified_passes=reduction.verified_passes,
        verified_oracle_failures=reduction.verified_oracle_failures,
        inconclusive=reduction.inconclusive_outcomes,
    )

    if reduction.status is MinimizationStatus.ORIGINAL_FAILED:
        print("Result: ORIGINAL HISTORY FAILED VERIFICATION", file=sys.stderr)
        print(f"Reason: {reduction.message}", file=sys.stderr)
        print("1-minimality: not established")
        return 1
    if reduction.status is MinimizationStatus.EXPERIMENT_LIMIT:
        print("Result: INCOMPLETE — EXPERIMENT LIMIT REACHED", file=sys.stderr)
        print(f"Reason: {reduction.message}", file=sys.stderr)
        print("1-minimality: not established")
        return 2
    if reduction.status is not MinimizationStatus.COMPLETE or reduction.history is None:
        detail = (last_candidate.error if last_candidate else None) or reduction.message
        print("Result: INCOMPLETE EXPERIMENT", file=sys.stderr)
        print(f"Reason: {detail or 'reduction did not complete'}", file=sys.stderr)
        print("1-minimality: not established")
        return 2

    print(f"Reduced command count: {reduction.reduced_command_count}")
    history_published = False
    try:
        _publish_output_exclusive(args.output, reduction.history)
        history_published = True
        if args.report is not None:
            _publish_output_exclusive(args.report, _diagnostic_report_json(reduction))
    except OSError as error:
        print(
            "Result: REPORT PUBLICATION FAILED"
            if history_published
            else "Result: OUTPUT PUBLICATION FAILED",
            file=sys.stderr,
        )
        print(f"Reason: {error}", file=sys.stderr)
        if history_published:
            print(f"Reduced history was published at: {args.output}", file=sys.stderr)
            print("1-minimality: established; JSON report was not published", file=sys.stderr)
        else:
            print("1-minimality: established; output was not published", file=sys.stderr)
        return 2

    print("Result: COMPLETE 1-MINIMAL")
    print("1-minimality: established")
    print(f"Output: {args.output}")
    if args.report is not None:
        print(f"Report: {args.report}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.action == "cache":
        try:
            removed = ResultCache(args.cache_path).clear()
        except CacheError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 2
        print(f"Cleared {removed} cached result(s) from {args.cache_path}.")
        return 0

    if args.action == "minimize":
        return _minimize(args, parser)

    if args.timeout < 1:
        parser.error("--timeout must be at least 1 second")
    if args.max_output_bytes < 1:
        parser.error("--max-output-bytes must be at least 1")
    if args.max_log_bytes < 4096:
        parser.error("--max-log-bytes must be at least 4096")
    if re.fullmatch(r"\d+:\d+", args.container_user) is None:
        parser.error("--container-user must be a UID:GID pair, such as 65534:65534 or 0:0")
    if not args.verify.strip():
        parser.error("--verify must not be empty")
    if not _valid_image(args.image):
        parser.error("--image must be an official Debian or Ubuntu image name, optionally with a tag")

    try:
        history, command_count = read_history(args.history)
    except ReplayError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    if not _confirm(args, command_count):
        print("Experiment cancelled.", file=sys.stderr)
        return 2

    try:
        result = run_experiment(
            history=history,
            verification_command=args.verify,
            timeout_seconds=args.timeout,
            network_enabled=args.network == "enabled",
            image=args.image,
            log_dir=args.log_dir,
            max_output_bytes=args.max_output_bytes,
            max_log_bytes=args.max_log_bytes,
            container_user=args.container_user,
            cache_enabled=args.cache == "enabled",
            cache_path=args.cache_path,
        )
    except ReplayError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    result_label = (
        "CACHED PASS" if result.cache_hit and result.passed
        else "CACHED FAIL" if result.cache_hit
        else "PASS" if result.passed
        else "TIMEOUT" if result.timed_out
        else "OUTPUT_LIMIT" if result.output_limited
        else "FAIL"
    )
    print(f"Result: {result_label}")
    print(f"Execution: {'cached prior verification' if result.cache_hit else 'Docker replay'}")
    print(f"Cache: {result.cache_message or 'not used'}")
    if result.exit_code is not None:
        print(f"Oracle exit code: {result.exit_code}")
    print(f"Log: {result.log_path}")
    if not result.cleanup_succeeded:
        print("Cleanup: failed or unconfirmed", file=sys.stderr)
    if result.error:
        print(f"Error: {result.error}", file=sys.stderr)
    return 0 if result.passed else 1
