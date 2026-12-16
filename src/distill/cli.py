from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from distill.cache import CacheError, DEFAULT_CACHE_PATH, ResultCache
from distill.replay import (
    DEFAULT_IMAGE,
    DEFAULT_MAX_LOG_BYTES,
    DEFAULT_MAX_OUTPUT_BYTES,
    ReplayError,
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
