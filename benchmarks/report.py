"""Summarize persisted benchmark and independent verification results without Docker."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks import verify as v
else:
    from . import verify as v

harness = v.harness
METRICS = (
    "original_command_count", "reduced_command_count", "reduction_percent",
    "minimization_seconds", "candidate_callback_count", "cache_hit_count",
    "memo_reuse_count", "candidate_fresh_execution_attempts", "cache_hit_rate",
)
COUNT_METRICS = (
    "candidate_callback_count", "cache_hit_count", "memo_reuse_count",
    "candidate_fresh_execution_attempts",
)

# Only verifier-owned codes may appear in public reports.
VERIFICATION_REASONS = frozenset({
    "measurement_identity_mismatch", "missing_or_invalid_artifact_hash",
    "artifact_hash_mismatch", "original_history_mismatch", "history_counts_mismatch",
    "report_metrics_mismatch", "invalid_artifact", "image_identity_changed",
    "image_identity_unconfirmed", "cleanup_unconfirmed",
    "execution_or_cleanup_unconfirmed", "unexpected_cache_hit", "incomplete_replay",
    "timeout_cleanup_unconfirmed", "timeout_not_validated", "timeout_evidence_unconfirmed",
    "replay_did_not_pass", "deletion_still_passes", "deletion_inconclusive",
})


def exclusion_reason(measurement, check):
    reason = check.get("reason")
    if isinstance(reason, str) and reason in VERIFICATION_REASONS:
        return reason
    if measurement.get("benchmark_status") != "complete":
        return "benchmark_" + str(measurement.get("benchmark_status"))
    return "verification_" + check["verification_status"]


def load_joined(results: Path, verification: Path):
    meta, state, cases, expected, measurements = v.load_benchmark_for_report(results)
    vs = v.read_json(verification / "verification_state.json")
    if (vs.get("schema_version") != 1 or vs.get("run_id") != meta["run_id"]
            or vs.get("settings_fingerprint") != v.settings_hash(meta)
            or not isinstance(vs.get("verification_id"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", vs["verification_id"])
            or vs.get("benchmark_hashes") != v.benchmark_hashes(results)
            or vs.get("status") != "completed"
            or vs.get("expected_configuration_count") != len(expected)
            or vs.get("expected_configurations") != expected):
        raise v.VerificationError("Verification is incomplete, incompatible or safety-aborted.")
    checks = v.index_rows(v.read_rows(verification / "verification.jsonl"), expected)
    joined = []
    for identity in expected:
        key = v.identity(identity)
        m, check = measurements[key], checks[key]
        if (check.get("run_id") != meta["run_id"]
                or check.get("verification_id") != vs["verification_id"]
                or check.get("settings_fingerprint") != v.settings_hash(meta)
                or check.get("benchmark_status") != m.get("benchmark_status")):
            raise v.VerificationError("Verification identity or settings mismatch.")
        status = check.get("verification_status")
        if status not in {"passed", "failed", "inconclusive", "not_verified",
                          "not_applicable", "safety_aborted"}:
            raise v.VerificationError("Invalid verification status.")
        replay_values = {None, "verified_pass", "verified_oracle_failure", "inconclusive"}
        duration = check.get("verification_seconds")
        if (check.get("original_replay") not in replay_values
                or check.get("reduced_replay") not in replay_values
                or check.get("expected_timeout_status") not in {None, "validated", "inconclusive", "not_applicable"}
                or (duration is not None and (type(duration) not in (int, float)
                    or not math.isfinite(duration) or duration < 0))):
            raise v.VerificationError("Invalid verification measurements.")
        if status == "not_applicable" and not (
                (m.get("benchmark_status") == "expected_timeout"
                 and check.get("expected_timeout_status") == "validated")
                or (m.get("benchmark_status") == "skipped" and key[2] == "C"
                    and check.get("expected_timeout_status") == "not_applicable")):
            raise v.VerificationError("Invalid not-applicable verification.")
        if status == "passed":
            deletions = check.get("deletion_checks")
            count = m.get("reduced_command_count")
            if (any(not isinstance(m.get(k), str) or not re.fullmatch(r"[0-9a-f]{64}", m[k])
                    for k in ("original_sha256", "reduced_sha256", "report_sha256"))
                    or m.get("benchmark_status") != "complete" or type(count) is not int or count < 0
                    or check.get("history_integrity") != "passed"
                    or check.get("original_replay") != "verified_pass"
                    or check.get("reduced_replay") != "verified_pass"
                    or check.get("independent_1_minimal") is not True
                    or check.get("required_deletion_checks") != count
                    or check.get("attempted_deletion_checks") != count
                    or check.get("verified_oracle_failures") != count
                    or check.get("verified_oracle_successes") != 0
                    or check.get("inconclusive_deletion_checks") != 0
                    or not isinstance(deletions, list) or len(deletions) != count
                    or any(not isinstance(d, dict) or d.get("outcome") != "verified_oracle_failure"
                           or type(d.get("reduced_line")) is not int or d["reduced_line"] < 1
                           or (d.get("original_line") is not None and
                               (type(d["original_line"]) is not int or d["original_line"] < 1
                                or d["original_line"] > m.get("original_physical_lines", 0)))
                           or d["reduced_line"] > m.get("original_physical_lines", 0)
                           for d in deletions)
                    or len({d["reduced_line"] for d in deletions}) != count
                    or len({d["original_line"] for d in deletions if d["original_line"] is not None})
                       != sum(d["original_line"] is not None for d in deletions)):
                raise v.VerificationError("Inconsistent passed verification.")
        for field in METRICS:
            value = m.get(field)
            if value is not None and (type(value) not in (int, float)
                                      or not math.isfinite(value) or value < 0):
                raise v.VerificationError("Invalid measurement metric.")
        eligible = m.get("benchmark_status") == "complete" and status == "passed"
        reason = None if eligible else exclusion_reason(m, check)
        joined.append((m, check, eligible, reason))
    statuses = {check["verification_status"] for _, check, _, _ in joined}
    outcome = v.verification_outcome(statuses)
    if vs.get("outcome") != outcome or vs.get("stop_reason") is not None:
        raise v.VerificationError("Verification completion state disagrees with results.")
    return meta, vs, cases, joined


def _median(values):
    return statistics.median(values) if values else None


def aggregate(rows):
    valid = [m for m, _, eligible, _ in rows if eligible]
    excluded = Counter(reason for _, _, eligible, reason in rows if not eligible)
    def values(key):
        return [m[key] for m in valid if m.get(key) is not None]
    durations = values("minimization_seconds")
    totals = {key: sum(values(key)) if values(key) else None for key in COUNT_METRICS}
    callbacks, hits = totals["candidate_callback_count"], totals["cache_hit_count"]
    return {
        "valid_repetition_count": len(valid), "excluded_repetition_count": len(rows) - len(valid),
        "exclusion_reasons": dict(sorted(excluded.items())),
        **{key: _median(values(key)) for key in
           ("original_command_count", "reduced_command_count", "reduction_percent")},
        "median_minimization_seconds": _median(durations),
        "min_minimization_seconds": min(durations) if durations else None,
        "max_minimization_seconds": max(durations) if durations else None,
        **totals, "cache_hit_rate": hits / callbacks if callbacks and hits is not None else None,
        "verification_outcomes": dict(sorted(Counter(c["verification_status"] for _, c, _, _ in rows).items())),
    }


def paired_speedups(rows):
    by_pair = {}
    for m, _, eligible, reason in rows:
        by_pair.setdefault((m["case_id"], m["repetition"]), {})[m["configuration"]] = (m, eligible, reason)
    result = []
    for baseline, comparison in (("A", "B"), ("A", "C"), ("B", "C")):
        ratios = []
        excluded = Counter()
        for pair in by_pair.values():
            left, right = pair.get(baseline), pair.get(comparison)
            if not left or not right:
                excluded["missing_configuration"] += 1
            elif not left[1] or not right[1]:
                reasons = sorted({item[2] for item in (left, right) if not item[1]})
                excluded["+".join(reasons)] += 1
            else:
                a, b = left[0].get("minimization_seconds"), right[0].get("minimization_seconds")
                if a is None or b is None or a <= 0 or b <= 0:
                    excluded["missing_or_nonpositive_duration"] += 1
                else:
                    ratio = a / b
                    if math.isfinite(ratio):
                        ratios.append(ratio)
                    else:
                        excluded["nonfinite_ratio"] += 1
        result.append({"baseline": baseline, "comparison": comparison, "valid_pair_count": len(ratios),
                       "excluded_pair_count": sum(excluded.values()),
                       "exclusion_reasons": dict(sorted(excluded.items())),
                       "median_paired_speedup": _median(ratios)})
    return result


def outcome_consistency(rows, metadata, cases, workspace=None, verification_id=None):
    grouped = {}
    for m, check, eligible, _ in rows:
        grouped.setdefault((m["case_id"], m["repetition"]), []).append((m, check, eligible))
    root = workspace
    if root is None:
        candidate = Path(tempfile.gettempdir()) / ("distill-benchmark-" + metadata["run_id"])
        if candidate.is_dir():
            root = candidate
    entries = {}
    digests = {}
    if root is not None:
        root = v.locate_workspace(metadata, cases, metadata["repetitions"], root)
        manifest = v.read_json(v.artifact(root, "manifest.json"))
        entries = {v.identity(e): e for e in manifest["configurations"]}
        if verification_id is not None:
            digest_path = v.artifact(root, f"verification-{verification_id}/artifact_digests.json")
            if digest_path.is_file():
                data = v.read_json(digest_path)
                if data.get("run_id") != metadata["run_id"] or data.get("verification_id") != verification_id:
                    raise v.VerificationError("Private verification identity mismatch.")
                digests = {v.identity(item): item for item in data["histories"]}
    result = []
    for (case, repetition), group in sorted(grouped.items()):
        complete = [(m, c) for m, c, eligible in group if m["benchmark_status"] == "complete"]
        counts = [m.get("reduced_command_count") for m, _ in complete]
        percentages = [m.get("reduction_percent") for m, _ in complete]
        statuses = [c["verification_status"] for _, c in complete]
        contents = []
        for m, check in complete:
            digest = digests.get(v.identity(m))
            recorded = m.get("reduced_sha256")
            if (check["verification_status"] != "passed" or digest is None
                    or not isinstance(recorded, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded)
                    or digest.get("reduced_sha256") != recorded):
                continue
            if root is not None:
                entry = entries[v.identity(m)]
                path = v.artifact(root, entry["work_directory"] + "/reduced.txt")
                if not path.is_file() or v.file_hash(path) != recorded:
                    raise v.VerificationError("Reduced history changed after verification.")
            contents.append(recorded)
        def agree(values):
            return len(set(values)) == 1 if len(values) >= 2 and all(x is not None for x in values) else None
        result.append({"case_id": case, "repetition": repetition,
                       "successful_configurations": len(complete),
                       "reduced_counts_agree": agree(counts),
                       "reduction_percentages_agree": agree(percentages),
                       "verification_outcomes_agree": agree(statuses),
                       "minimized_histories_byte_identical": agree(contents) if len(contents) == len(complete) else None})
    return result


def summarize(meta, vs, cases, rows, workspace=None):
    per_case = []
    for case in cases:
        for config in ("A", "B", "C"):
            subset = [r for r in rows if r[0]["case_id"] == case.id and r[0]["configuration"] == config]
            per_case.append({"case_id": case.id, "configuration": config, **aggregate(subset)})
    per_config = [{"configuration": config, **aggregate([r for r in rows if r[0]["configuration"] == config])}
                  for config in ("A", "B", "C")]
    return {"schema_version": 1, "run_id": meta["run_id"], "verification_id": vs["verification_id"],
            "settings_fingerprint": v.settings_hash(meta), "per_case": per_case,
            "per_configuration": per_config, "paired_speedups": paired_speedups(rows),
            "outcome_consistency": outcome_consistency(rows, meta, cases, workspace, vs["verification_id"])}


def write_report(output, summary, rows):
    harness.private_directory(output, exclusive=True)
    harness._write_json(output / "summary.json", summary)
    fields = ("case_id", "repetition", "configuration", "benchmark_status", "verification_status",
              "original_replay", "reduced_replay", "expected_timeout_status", "verification_seconds",
              "independent_1_minimal", "included_in_verified_aggregates", "exclusion_reason", *METRICS)
    with harness.private_file(output / "summary.csv", "w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for m, check, eligible, reason in rows:
            writer.writerow({**{key: m.get(key) for key in ("case_id", "repetition", "configuration",
                                                           "benchmark_status", *METRICS)},
                             **{key: check.get(key) for key in ("verification_status", "original_replay",
                                  "reduced_replay", "expected_timeout_status", "verification_seconds")},
                             "independent_1_minimal": check.get("independent_1_minimal"),
                             "included_in_verified_aggregates": eligible, "exclusion_reason": reason})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--verification-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, help="optional private workspace for byte comparisons")
    args = parser.parse_args(argv)
    try:
        for source in (args.results, args.verification_dir, args.workspace):
            if source is not None and args.output_dir.resolve().is_relative_to(source.resolve()):
                raise v.VerificationError("Report output must be separate from inputs.")
        meta, state, cases, rows = load_joined(args.results, args.verification_dir)
        private_root = args.workspace or Path(tempfile.gettempdir()) / ("distill-benchmark-" + meta["run_id"])
        if args.output_dir.resolve().is_relative_to(private_root.resolve()):
            raise v.VerificationError("Report output must be separate from private artifacts.")
        summary = summarize(meta, state, cases, rows, args.workspace)
        write_report(args.output_dir, summary, rows)
    except (v.VerificationError, harness.BenchmarkError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"Report could not be created: {type(error).__name__}", file=sys.stderr)
        return 2
    print("Report created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
