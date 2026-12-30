"""Independently verify persisted Distill benchmark results in fresh containers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import math
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from distill import __version__
from distill.history import parse_history_records
from distill.minimize import CandidateOutcome, classify_candidate, reconstruct_history
from distill.replay import (
    DEFAULT_CPU_LIMIT, DEFAULT_MAX_LOG_BYTES, DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MEMORY_LIMIT, DEFAULT_PIDS_LIMIT, DEFAULT_WORKING_DIRECTORY,
    ReplayError,
)
from distill.runner import run_experiment

if __package__ in (None, ""):
    from benchmarks import run as harness
    from benchmarks.dataset import DEFAULT_DATASET, load_dataset
else:
    from . import run as harness
    from .dataset import DEFAULT_DATASET, load_dataset


class VerificationError(ValueError):
    """Input artifacts cannot support a trustworthy comparison."""


# Offline reporting may read these published benchmark formats. Docker
# verification still requires the exact version that produced the run.
REPORT_SUPPORTED_VERSIONS = frozenset({"0.1.0", "1.0.0"})


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise VerificationError(f"Cannot read valid {path.name}.") from error


def read_rows(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if not all(isinstance(row, dict) for row in rows):
            raise ValueError
        return rows
    except (OSError, UnicodeError, ValueError) as error:
        raise VerificationError(f"Cannot read valid {path.name}.") from error


def identity(row: dict) -> tuple[str, int, str]:
    try:
        key = row["case_id"], row["repetition"], row["configuration"]
        if (not isinstance(key[0], str) or type(key[1]) is not int
                or key[1] < 1 or key[2] not in ("A", "B", "C")):
            raise ValueError
        return key
    except (KeyError, TypeError, ValueError) as error:
        raise VerificationError("Invalid measurement identity.") from error


def index_rows(rows: list[dict], expected: list[dict]) -> dict:
    wanted = {identity(row) for row in expected}
    indexed = {}
    if len(wanted) != len(expected):
        raise VerificationError("Duplicate expected identities.")
    for row in rows:
        key = identity(row)
        if key in indexed or key not in wanted:
            raise VerificationError("Duplicate or unexpected measurement identity.")
        indexed[key] = row
    if set(indexed) != wanted:
        raise VerificationError("Missing measurement identities.")
    return indexed


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark_hashes(results: Path) -> dict:
    return {name: file_hash(results / name) for name in
            ("metadata.json", "run_state.json", "measurements.jsonl")}


def settings_hash(metadata: dict) -> str:
    value = {key: metadata[key] for key in
             ("settings", "image", "image_id", "image_platform", "dataset_sha256", "distill_version")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_benchmark(results: Path):
    """Load a benchmark for execution using the current Distill version."""
    return _load_benchmark(results, for_report=False)


def load_benchmark_for_report(results: Path):
    """Load supported historical evidence for offline reporting only."""
    return _load_benchmark(results, for_report=True)


def _load_benchmark(results: Path, *, for_report: bool):
    metadata = read_json(results / "metadata.json")
    state = read_json(results / "run_state.json")
    try:
        run_id = metadata["run_id"]
        if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise VerificationError("Invalid run identifier.")
        if (state["schema_version"] != 1 or state["run_id"] != run_id
                or state["status"] != "completed" or state["orchestration_complete"] is not True):
            raise VerificationError("Benchmark orchestration is incomplete or safety-aborted.")
        dataset = load_dataset()
        if hashlib.sha256(DEFAULT_DATASET.read_bytes()).hexdigest() != metadata["dataset_sha256"]:
            raise VerificationError("Dataset hash mismatch.")
        ids = metadata["selected_cases"]
        repetitions = metadata["repetitions"]
        if (not isinstance(ids, list) or not ids or len(set(ids)) != len(ids)
                or type(repetitions) is not int or repetitions < 1):
            raise VerificationError("Invalid benchmark selection.")
        cases = harness.select_cases(dataset, ",".join(ids))
        expected = harness.expected_identities(cases, repetitions)
        if (state["expected_configuration_count"] != len(expected)
                or state["expected_configurations"] != expected):
            raise VerificationError("Benchmark state identities disagree.")
        rows = index_rows(read_rows(results / "measurements.jsonl"), expected)
        statuses = {"complete", "expected_timeout", "skipped", "environment_failure",
                    "outer_timeout", "publication_failure", "invalid_report",
                    "unexpected_baseline_outcome", "incomplete_baseline", "incomplete_candidate",
                    "experiment_limit", "baseline_failure", "inconclusive_failure"}
        by_id = {c.id: c for c in cases}
        for (case_id, _, config), row in rows.items():
            if row.get("run_id") != run_id:
                raise VerificationError("Measurement run identity mismatch.")
            status = row.get("benchmark_status")
            if (status not in statuses or (status == "expected_timeout" and
                    (by_id[case_id].expected_status != "baseline_timeout" or config == "C"))
                    or (status == "complete" and by_id[case_id].expected_status == "baseline_timeout")):
                raise VerificationError("Invalid benchmark measurement status.")
        successful = all(r["benchmark_status"] in {"complete", "expected_timeout"} or
                         (r["benchmark_status"] == "skipped" and key[2] == "C"
                          and by_id[key[0]].expected_status == "baseline_timeout")
                         for key, r in rows.items())
        if state.get("all_outcomes_successful") is not successful or state.get("stop_reason") is not None:
            raise VerificationError("Benchmark completion state disagrees with measurements.")
        settings = metadata["settings"]
        recorded_version = metadata["distill_version"]
        version_compatible = (
            isinstance(recorded_version, str)
            and (recorded_version in REPORT_SUPPORTED_VERSIONS if for_report
                 else recorded_version == __version__)
        )
        fixed = {
            "network": "disabled", "container_user": harness.CONTAINER_USER,
            "max_output_bytes": DEFAULT_MAX_OUTPUT_BYTES, "max_log_bytes": DEFAULT_MAX_LOG_BYTES,
            "memory_limit": DEFAULT_MEMORY_LIMIT, "cpu_limit": DEFAULT_CPU_LIMIT,
            "pids_limit": DEFAULT_PIDS_LIMIT, "working_directory": DEFAULT_WORKING_DIRECTORY,
            "experiment_timeout_seconds_by_case": {c.id: c.timeout_seconds for c in cases},
        }
        if (set(settings) != set(fixed) | {"max_experiments", "outer_timeout_seconds"}
                or any(json.dumps(settings.get(k), sort_keys=True) != json.dumps(v, sort_keys=True)
                       for k, v in fixed.items())
                or type(settings.get("outer_timeout_seconds")) not in (int, float)
                or not math.isfinite(settings["outer_timeout_seconds"]) or settings["outer_timeout_seconds"] <= 0
                or type(settings.get("max_experiments")) is not int or settings["max_experiments"] < 0
                or not version_compatible
                or not re.fullmatch(harness.IMAGE_PATTERN, metadata["image"])
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", metadata["image_id"])
                or not re.fullmatch(r"linux/[A-Za-z0-9_]+", metadata["image_platform"])):
            raise VerificationError("Incompatible benchmark execution settings.")
        settings_hash(metadata)
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        if isinstance(error, VerificationError):
            raise
        raise VerificationError("Invalid benchmark metadata.") from error
    return metadata, state, cases, expected, rows


def locate_workspace(metadata: dict, cases, repetitions: int, workspace: Path | None = None) -> Path:
    root = workspace if workspace is not None else (
        Path(tempfile.gettempdir()) / ("distill-benchmark-" + metadata["run_id"]))
    if not root.is_dir() or root.stat().st_mode & 0o077:
        raise VerificationError("Private workspace must have restrictive permissions.")
    manifest = read_json(artifact(root, "manifest.json"))
    if manifest != harness.private_manifest(metadata["run_id"], cases, repetitions, metadata):
        raise VerificationError("Private manifest does not match benchmark metadata.")
    return root


def artifact(root: Path, relative: str) -> Path:
    """Reject symlinks and paths outside the private workspace."""
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise VerificationError("Invalid private artifact path.")
    current = root
    if current.is_symlink():
        raise VerificationError("Symlinked private workspace.")
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            raise VerificationError("Symlinked private artifact.")
    return path


def history_integrity(original: bytes, reduced: bytes) -> tuple[int | None, ...]:
    """Validate reconstruction; return source lines only when uniquely determined."""
    try:
        source = parse_history_records(original.decode("utf-8"))
        target = parse_history_records(reduced.decode("utf-8"))
    except ValueError as error:
        raise VerificationError("Invalid history encoding or line endings.") from error
    position = 0
    retained = []
    for record in source:
        if record.is_blank:
            if position >= len(target) or target[position].text != record.text:
                raise VerificationError("A blank history record changed or disappeared.")
            position += 1
        elif (position < len(target) and not target[position].is_blank
              and target[position].text == record.text):
            retained.append(record.index + 1)
            position += 1
    if position != len(target):
        raise VerificationError("Reduced history is not an exact ordered subsequence.")
    if reconstruct_history(source, {line - 1 for line in retained}).encode("utf-8") != reduced:
        raise VerificationError("Reduced history reconstruction differs.")
    # Match backwards too. A line is proven only when all valid subsequence
    # mappings agree on its source position. Blank records cannot be skipped.
    position = len(target) - 1
    latest = []
    for record in reversed(source):
        if record.is_blank:
            if position < 0 or target[position].text != record.text:
                raise VerificationError("A blank history record changed or disappeared.")
            position -= 1
        elif position >= 0 and not target[position].is_blank and target[position].text == record.text:
            latest.append(record.index + 1)
            position -= 1
    if position != -1:
        raise VerificationError("Reduced history is not an exact ordered subsequence.")
    return tuple(first if first == last else None
                 for first, last in zip(retained, reversed(latest)))


def validated_artifacts(meta, row, case, entry, root):
    """Read and validate measurement-bound bytes once, before replay."""
    keys = ("original_sha256", "reduced_sha256", "report_sha256")
    if row.get("run_id") != meta["run_id"]:
        raise VerificationError("measurement_identity_mismatch")
    if any(not isinstance(row.get(k), str) or not re.fullmatch(r"[0-9a-f]{64}", row[k])
           for k in keys):
        raise VerificationError("missing_or_invalid_artifact_hash")
    paths = (entry["history"], entry["work_directory"] + "/reduced.txt",
             entry["work_directory"] + "/report.json")
    data = tuple(artifact(root, path).read_bytes() for path in paths)
    if any(hashlib.sha256(content).hexdigest() != row[key] for key, content in zip(keys, data)):
        raise VerificationError("artifact_hash_mismatch")
    original, reduced, report_bytes = data
    if original != case.materialize_history().encode("utf-8") or entry["oracle"] != case.oracle:
        raise VerificationError("original_history_mismatch")
    retained = history_integrity(original, reduced)
    source = parse_history_records(original.decode("utf-8"))
    target = parse_history_records(reduced.decode("utf-8"))
    if (row["original_command_count"] != sum(not r.is_blank for r in source)
            or row["original_physical_lines"] != len(source)
            or row["reduced_command_count"] != sum(not r.is_blank for r in target)
            or (case.id == "A01" and len(retained) != 1)):
        raise VerificationError("history_counts_mismatch")
    report = json.loads(report_bytes.decode("utf-8"))
    metrics = harness.parse_report(report, case, reduced.decode("utf-8"), row["configuration"])
    if any(row.get(key) != value for key, value in metrics.items()):
        raise VerificationError("report_metrics_mismatch")
    return original, reduced, retained


def _base_row(meta, row, verification_id):
    return {
        "run_id": meta["run_id"], "verification_id": verification_id,
        "settings_fingerprint": settings_hash(meta), "case_id": row["case_id"],
        "repetition": row["repetition"], "configuration": row["configuration"],
        "benchmark_status": row["benchmark_status"], "verification_status": "not_verified",
        "history_integrity": None, "original_replay": None, "reduced_replay": None,
        "required_deletion_checks": None, "attempted_deletion_checks": None,
        "verified_oracle_failures": None, "verified_oracle_successes": None,
        "inconclusive_deletion_checks": None, "independent_1_minimal": None,
        "expected_timeout_status": None, "deletion_checks": [],
        "verification_seconds": None, "reason": None,
    }


def _replay(history, case, metadata, log_dir, inspect=None, runner=None):
    inspect = inspect or harness.inspect_image
    runner = runner or run_experiment
    expected = harness.ImageIdentity(metadata["image_id"], metadata["image_platform"])
    try:
        if inspect(metadata["image"]) != expected:
            return "inconclusive", "image_identity_changed", True
        result = runner(
            history=history, verification_command=case.oracle, timeout_seconds=case.timeout_seconds,
            network_enabled=False, image=metadata["image_id"], log_dir=log_dir, cache_enabled=False,
            max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES, max_log_bytes=DEFAULT_MAX_LOG_BYTES,
            container_user=harness.CONTAINER_USER,
        )
        if result.image_id != expected.image_id:
            return "inconclusive", "image_identity_unconfirmed", True
        if not result.cleanup_succeeded:
            return "inconclusive", "cleanup_unconfirmed", True
        if inspect(metadata["image"]) != expected:
            return "inconclusive", "image_identity_changed", True
    except (ReplayError, OSError, ValueError, subprocess.SubprocessError, harness.BenchmarkError):
        return "inconclusive", "execution_or_cleanup_unconfirmed", True
    outcome = classify_candidate(result)
    if result.cache_hit:
        return "inconclusive", "unexpected_cache_hit", True
    return {CandidateOutcome.PASS: "verified_pass",
            CandidateOutcome.ORACLE_FAIL: "verified_oracle_failure",
            CandidateOutcome.INCOMPLETE: "inconclusive"}[outcome], (
                "incomplete_replay" if outcome is CandidateOutcome.INCOMPLETE else None), False


def verify_measurement(meta, row, case, entry, root, log_root, verification_id, replay_fn=None,
                       digests=None, prepared=None):
    out = _base_row(meta, row, verification_id)
    started = time.perf_counter()
    def finish():
        out["verification_seconds"] = time.perf_counter() - started
        return out
    if case.expected_status == "baseline_timeout":
        if row["benchmark_status"] == "skipped" and row["configuration"] == "C":
            out.update(verification_status="not_applicable", expected_timeout_status="not_applicable")
            return finish()
        if row["benchmark_status"] != "expected_timeout":
            if row.get("cleanup_confirmed") is not True:
                out.update(verification_status="safety_aborted", reason="timeout_cleanup_unconfirmed")
            else:
                out.update(verification_status="inconclusive", reason="timeout_not_validated")
            return finish()
        work = artifact(root, entry["work_directory"])
        invocation = harness.Invocation(row["cli_exit_status"], 0, False, None)
        evidence, cleanup = harness.timeout_evidence(work)
        classified = harness.classify_invocation(case, row["configuration"], work, invocation)
        if (cleanup is not True or harness.cleanup_evidence(work, invocation) is not True
                or classified.get("cleanup_confirmed") is False):
            out.update(verification_status="safety_aborted", expected_timeout_status="inconclusive",
                       reason="timeout_cleanup_unconfirmed")
            return finish()
        valid = (evidence and cleanup is True and classified["benchmark_status"] == "expected_timeout"
                 and not (work / "reduced.txt").exists() and not (work / "report.json").exists())
        out.update(verification_status="not_applicable" if valid else "inconclusive",
                   expected_timeout_status="validated" if valid else "inconclusive",
                   reason=None if valid else "timeout_evidence_unconfirmed")
        return finish()
    if row["benchmark_status"] != "complete":
        out.update(verification_status="not_verified", reason="benchmark_not_successful")
        return finish()
    try:
        original, reduced, retained = prepared or validated_artifacts(meta, row, case, entry, root)
        target = parse_history_records(reduced.decode("utf-8"))
    except (OSError, ValueError, KeyError, harness.BenchmarkError) as error:
        reason = str(error) if isinstance(error, VerificationError) else "invalid_artifact"
        out.update(verification_status="failed", history_integrity="failed", reason=reason)
        return finish()
    if digests is not None:
        digests.append({"case_id": row["case_id"], "repetition": row["repetition"],
                        "configuration": row["configuration"],
                        "original_sha256": hashlib.sha256(original).hexdigest(),
                        "reduced_sha256": hashlib.sha256(reduced).hexdigest()})
    out.update(history_integrity="passed", required_deletion_checks=len(retained),
               attempted_deletion_checks=0, verified_oracle_failures=0,
               verified_oracle_successes=0, inconclusive_deletion_checks=0)
    run = replay_fn or _replay
    def invoke(text):
        return run(text, case, meta, log_root)
    replay_results = []
    for label, text in (("original_replay", original.decode()), ("reduced_replay", reduced.decode())):
        outcome, reason, stop = invoke(text)
        out[label] = outcome
        replay_results.append((outcome, reason))
        if stop:
            out.update(verification_status="safety_aborted", reason=reason)
            return finish()
    if any(outcome != "verified_pass" for outcome, _ in replay_results):
        failed = any(outcome == "verified_oracle_failure" for outcome, _ in replay_results)
        out.update(verification_status="failed" if failed else "inconclusive",
                   reason=next((reason for outcome, reason in replay_results
                                if outcome != "verified_pass" and reason), "replay_did_not_pass"))
        return finish()
    for record in target:
        if record.is_blank:
            continue
        candidate = reconstruct_history(target, {r.index for r in target if not r.is_blank and r.index != record.index})
        outcome, reason, stop = invoke(candidate)
        original_line = retained[sum(not r.is_blank for r in target[:record.index])]
        out["deletion_checks"].append({"reduced_line": record.index + 1, "original_line": original_line,
                                       "outcome": outcome})
        out["attempted_deletion_checks"] += 1
        field = {"verified_oracle_failure": "verified_oracle_failures",
                 "verified_pass": "verified_oracle_successes"}.get(outcome, "inconclusive_deletion_checks")
        out[field] += 1
        if stop:
            out.update(verification_status="safety_aborted", reason=reason)
            return finish()
    if out["verified_oracle_successes"]:
        out.update(verification_status="failed", independent_1_minimal=False, reason="deletion_still_passes")
    elif out["inconclusive_deletion_checks"]:
        out.update(verification_status="inconclusive", reason="deletion_inconclusive")
    else:
        out.update(verification_status="passed", independent_1_minimal=True)
    return finish()


def verification_outcome(statuses: set[str]) -> str:
    if "failed" in statuses:
        return "failed"
    if statuses & {"inconclusive", "not_verified", "safety_aborted"}:
        return "inconclusive"
    if not statuses or statuses == {"not_applicable"}:
        return "not_applicable"
    return "passed"


def verify_run(results: Path, output: Path, workspace: Path | None = None) -> dict:
    metadata, _, cases, expected, rows = load_benchmark(results)
    input_hashes = benchmark_hashes(results)
    root = locate_workspace(metadata, cases, metadata["repetitions"], workspace)
    if (output.resolve().is_relative_to(results.resolve())
            or output.resolve().is_relative_to(root.resolve())):
        raise VerificationError("Verification output must be separate from benchmark artifacts.")
    manifest = read_json(artifact(root, "manifest.json"))
    entries = index_rows(manifest["configurations"], expected)
    by_id = {case.id: case for case in cases}
    # Capture validated bytes before any replay. Invalid measurements are
    # excluded individually and never executed.
    prepared = {}
    invalid = {}
    for key, row in rows.items():
        entry = entries[key]
        if row["benchmark_status"] == "complete":
            for name in (entry["history"], entry["work_directory"] + "/reduced.txt",
                         entry["work_directory"] + "/report.json"):
                if not artifact(root, name).is_file():
                    raise VerificationError("Missing successful measurement artifact.")
            try:
                prepared[key] = validated_artifacts(metadata, row, by_id[key[0]], entry, root)
            except (OSError, ValueError, KeyError, harness.BenchmarkError) as error:
                invalid[key] = str(error) if isinstance(error, VerificationError) else "invalid_artifact"
        elif row["benchmark_status"] == "expected_timeout":
            work = artifact(root, entry["work_directory"])
            for log in (work / "logs").glob("*.log"):
                artifact(root, str(log.relative_to(root)))
            artifact(root, entry["work_directory"] + "/stderr.txt")
    verification_id = uuid.uuid4().hex
    harness.private_directory(output, exclusive=True)
    log_root = artifact(root, "verification-" + verification_id)
    harness.private_directory(log_root, exclusive=True)
    state = {"schema_version": 1, "run_id": metadata["run_id"], "verification_id": verification_id,
             "settings_fingerprint": settings_hash(metadata), "benchmark_hashes": input_hashes,
             "status": "incomplete",
             "outcome": None, "stop_reason": None, "expected_configuration_count": len(expected),
             "expected_configurations": expected}
    state_path = output / "verification_state.json"
    harness._write_json(state_path, state)
    stop = None
    digests = []
    try:
        if harness.inspect_image(metadata["image"]) != harness.ImageIdentity(
                metadata["image_id"], metadata["image_platform"]):
            stop = "image_identity_changed"
    except harness.BenchmarkError:
        stop = "image_identity_unconfirmed"
    with harness.private_file(output / "verification.jsonl", "w") as stream:
        for identity_row in expected:
            key = identity(identity_row)
            row, entry, case = rows[key], entries[key], by_id[key[0]]
            if stop:
                record = _base_row(metadata, row, verification_id)
                record.update(verification_status="not_verified", reason=stop)
            elif key in invalid:
                record = _base_row(metadata, row, verification_id)
                record.update(verification_status="failed", history_integrity="failed", reason=invalid[key])
            else:
                directory = log_root / f"{key[0]}-{key[1]}-{key[2]}"
                harness.private_directory(directory, exclusive=True)
                record = verify_measurement(metadata, row, case, entry, root, directory, verification_id,
                                            digests=digests, prepared=prepared.get(key))
                if record["verification_status"] == "safety_aborted":
                    stop = record["reason"] or "verification_safety_abort"
            harness.append_measurement(stream, record)
    verified = index_rows(read_rows(output / "verification.jsonl"), expected)
    statuses = {row["verification_status"] for row in verified.values()}
    outcome = verification_outcome(statuses)
    if benchmark_hashes(results) != input_hashes:
        raise VerificationError("Benchmark files changed during verification.")
    harness._write_json(log_root / "artifact_digests.json",
                        {"run_id": metadata["run_id"], "verification_id": verification_id,
                         "histories": digests})
    state.update(status="safety_aborted" if stop else "completed",
                 outcome=outcome, stop_reason=stop)
    harness._replace_state(state_path, state)
    return state


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="existing benchmark result directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="new verification directory")
    parser.add_argument("--workspace", type=Path, help="private benchmark workspace, if relocated")
    args = parser.parse_args(argv)
    try:
        state = verify_run(args.results, args.output_dir, args.workspace)
    except (VerificationError, harness.BenchmarkError, OSError, ValueError) as error:
        print(f"Verification could not complete: {type(error).__name__}", file=sys.stderr)
        return 2
    print(f"Verification: {state['status']} / {state['outcome']}")
    return 0 if state["status"] == "completed" and state["outcome"] in {"passed", "not_applicable"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
