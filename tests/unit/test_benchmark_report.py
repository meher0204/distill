import csv
import json
import hashlib
from pathlib import Path

import pytest

from benchmarks import report as r, verify as v
from benchmarks import run as h
from distill.history import parse_history_records


@pytest.fixture
def benchmark_run(tmp_path, monkeypatch):
    """Build genuine harness artifacts with simulated CLI responses; never run history."""
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(h.tempfile, "gettempdir", lambda: str(temp))
    image = h.ImageIdentity("sha256:" + "a" * 64, "linux/arm64")
    meta = {"image": "debian:bookworm-slim", "image_id": image.image_id,
            "image_platform": image.platform, "distill_version": v.__version__,
            "dataset_sha256": hashlib.sha256(v.DEFAULT_DATASET.read_bytes()).hexdigest()}
    monkeypatch.setattr(h, "environment_metadata", lambda _: dict(meta))
    monkeypatch.setattr(h, "inspect_image", lambda _: image)
    monkeypatch.setattr(h, "has_warm_cache", lambda path: path.is_file())
    cases = {c.id: c for c in v.load_dataset()}

    def fake_cli(arguments, work, timeout):
        history_path = Path(arguments[arguments.index("--history") + 1])
        case = cases[history_path.parent.name.split("-")[0]]
        config = work.name
        if case.id == "I01":
            (work / "logs").mkdir()
            (work / "logs" / "test.log").write_text(
                "Combined container output follows:\n\nbench_oracle_started\n"
                "\nResult: TIMEOUT\nOracle exit code: not available\nCleanup succeeded: True\n"
                "Duration seconds: 10.00\nError: Experiment timed out during replay or verification.\n")
            (work / "stderr.txt").write_text(
                "Result: INCOMPLETE BASELINE\nReason: Experiment timed out during replay or verification.\n")
            return h.Invocation(2, 10, False, None)
        records = parse_history_records(case.materialize_history())
        retained = {"R01": {1}, "A01": {0}, "Z01": set()}[case.id]
        reduced = "".join(r.text for r in records if r.is_blank or r.index in retained)
        (work / "reduced.txt").write_bytes(reduced.encode())
        report = {"status": "complete_1_minimal", "original_command_count": sum(not r.is_blank for r in records),
                  "reduced_command_count": len(retained), "candidate_callback_count": 2,
                  "cache_hit_count": 0, "memo_reuse_count": 0, "verified_pass_count": 1,
                  "verified_oracle_failure_count": 1, "inconclusive_count": 0}
        (work / "report.json").write_text(json.dumps(report))
        if config == "B":
            Path(arguments[arguments.index("--cache-path") + 1]).touch()
        return h.Invocation(0, 2, False, None)

    monkeypatch.setattr(h, "execute_cli", fake_cli)
    results = tmp_path / "results"
    assert h.main(["--cases", "R01,A01,Z01,I01", "--output-dir", str(results)]) == 0
    metadata = v.read_json(results / "metadata.json")
    root = temp / ("distill-benchmark-" + metadata["run_id"])
    return results, root, metadata, image




def row(case="R01", repetition=1, config="A", seconds=4, eligible=True):
    measurement = {"case_id": case, "repetition": repetition, "configuration": config,
                   "benchmark_status": "complete", "original_command_count": 5,
                   "reduced_command_count": 1, "reduction_percent": 80,
                   "minimization_seconds": seconds, "candidate_callback_count": 4,
                   "cache_hit_count": 1, "memo_reuse_count": 2,
                   "candidate_fresh_execution_attempts": 3, "cache_hit_rate": .25}
    check = {"verification_status": "passed" if eligible else "inconclusive",
             "independent_1_minimal": True if eligible else None}
    return measurement, check, eligible, None if eligible else "verification_inconclusive"


def test_aggregates_exclude_unverified_and_preserve_missing():
    rows = [row(seconds=8), row(repetition=2, seconds=4), row(repetition=3, seconds=100, eligible=False)]
    a = r.aggregate(rows)
    assert a["valid_repetition_count"] == 2 and a["excluded_repetition_count"] == 1
    assert a["median_minimization_seconds"] == 6
    assert a["min_minimization_seconds"] == 4 and a["max_minimization_seconds"] == 8
    assert a["candidate_callback_count"] == 8 and a["cache_hit_rate"] == .25
    assert a["exclusion_reasons"] == {"verification_inconclusive": 1}
    empty = r.aggregate([])
    assert empty["median_minimization_seconds"] is None and empty["cache_hit_rate"] is None


def test_paired_speedup_uses_median_of_ratios():
    rows = [row(repetition=1, config="A", seconds=8), row(repetition=1, config="B", seconds=2),
            row(repetition=2, config="A", seconds=9), row(repetition=2, config="B", seconds=3),
            row(repetition=3, config="A", seconds=100), row(repetition=3, config="B", seconds=0),
            row(repetition=4, config="A", seconds=10), row(repetition=4, config="B", eligible=False)]
    ab = r.paired_speedups(rows)[0]
    assert ab["valid_pair_count"] == 2 and ab["median_paired_speedup"] == 3.5
    assert ab["exclusion_reasons"] == {"missing_or_nonpositive_duration": 1, "verification_inconclusive": 1}
    assert r.paired_speedups([])[0]["median_paired_speedup"] is None


def test_missing_values_and_consistency():
    a, b = row(config="A"), row(config="B")
    b[0]["reduced_command_count"] = 2
    b[0]["reduction_percent"] = 60
    result = r.outcome_consistency([a, b], {"run_id": "f" * 32}, [], workspace=None)
    assert result[0]["reduced_counts_agree"] is False
    assert result[0]["reduction_percentages_agree"] is False
    assert result[0]["verification_outcomes_agree"] is True
    assert result[0]["minimized_histories_byte_identical"] is None
    a[0]["minimization_seconds"] = None
    assert r.aggregate([a])["median_minimization_seconds"] is None


def test_join_and_serialization(benchmark_run, tmp_path, monkeypatch):
    results, _, _, _ = benchmark_run
    def replay(text, case, metadata, log):
        empty = not any(not x.is_blank for x in v.parse_history_records(text))
        if case.id in {"R01", "A01"} and empty:
            return "verified_oracle_failure", None, False
        return "verified_pass", None, False
    monkeypatch.setattr(v, "_replay", replay)
    verification = tmp_path / "verification"
    v.verify_run(results, verification)
    meta, state, cases, rows = r.load_joined(results, verification)
    assert sum(eligible for _, _, eligible, _ in rows) == 9
    summary = r.summarize(meta, state, cases, rows)
    assert len(summary["outcome_consistency"]) == 4
    assert all(x["minimized_histories_byte_identical"] is True
               for x in summary["outcome_consistency"] if x["case_id"] != "I01")
    out = tmp_path / "report"
    r.write_report(out, summary, rows)
    parsed = json.loads((out / "summary.json").read_text())
    assert parsed["run_id"] == meta["run_id"]
    with (out / "summary.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 12
    assert sum(x["included_in_verified_aggregates"] == "True" for x in csv_rows) == 9
    with pytest.raises(FileExistsError):
        r.write_report(out, summary, rows)
    assert r.main([str(results), "--verification-dir", str(verification), "--output-dir", str(out)]) == 2


@pytest.mark.parametrize("recorded,installed", [
    ("0.1.0", "0.1.0"), ("1.0.0", "1.0.0"), ("0.1.0", "1.0.0"),
])
def test_offline_reporting_supported_versions(benchmark_run, tmp_path, monkeypatch, recorded, installed):
    results, _, meta, _ = benchmark_run
    meta["distill_version"] = recorded
    (results / "metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(v, "__version__", recorded)
    monkeypatch.setattr(v, "_replay", lambda text, case, *_: (
        ("verified_oracle_failure", None, False)
        if case.id in {"R01", "A01"} and not any(not x.is_blank for x in parse_history_records(text))
        else ("verified_pass", None, False)))
    verification = tmp_path / "verification"
    v.verify_run(results, verification)
    monkeypatch.setattr(v, "__version__", installed)
    no_workspace = tmp_path / "empty-temp"
    no_workspace.mkdir()
    monkeypatch.setattr(r.tempfile, "gettempdir", lambda: str(no_workspace))
    inspect = lambda *_: pytest.fail("Offline reporting must not inspect Docker")
    monkeypatch.setattr(h, "inspect_image", inspect)
    monkeypatch.setattr(v, "_replay", inspect)
    output = tmp_path / "report"
    assert r.main([str(results), "--verification-dir", str(verification), "--output-dir", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["settings_fingerprint"] == v.settings_hash(meta)
    assert sum(x["valid_repetition_count"] for x in summary["per_configuration"]) == 9
    assert (output / "summary.csv").is_file()


def test_historical_reporting_still_rejects_changed_evidence(benchmark_run, tmp_path, monkeypatch):
    results, _, meta, _ = benchmark_run
    meta["distill_version"] = "0.1.0"
    (results / "metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(v, "__version__", "0.1.0")
    monkeypatch.setattr(v, "_replay", lambda text, case, *_: (
        ("verified_oracle_failure", None, False)
        if case.id in {"R01", "A01"} and not any(not x.is_blank for x in parse_history_records(text))
        else ("verified_pass", None, False)))
    verification = tmp_path / "verification"
    v.verify_run(results, verification)
    monkeypatch.setattr(v, "__version__", "1.0.0")
    meta["settings"]["max_experiments"] += 1
    (results / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(v.VerificationError, match="incompatible"):
        r.load_joined(results, verification)


@pytest.mark.parametrize("change", ["incomplete", "safety_aborted", "missing", "duplicate", "wrong_run", "bad_pass"])
def test_reject_untrustworthy_verification(benchmark_run, tmp_path, monkeypatch, change):
    results, _, _, _ = benchmark_run
    monkeypatch.setattr(v, "_replay", lambda text, case, *_: (
        ("verified_oracle_failure", None, False)
        if case.id in {"R01", "A01"} and not any(not x.is_blank for x in v.parse_history_records(text))
        else ("verified_pass", None, False)))
    directory = tmp_path / "verification"
    v.verify_run(results, directory)
    state_path = directory / "verification_state.json"
    state = json.loads(state_path.read_text())
    path = directory / "verification.jsonl"
    lines = path.read_text().splitlines()
    if change in {"incomplete", "safety_aborted"}:
        state["status"] = change
        state_path.write_text(json.dumps(state))
    elif change == "missing":
        path.write_text("\n".join(lines[1:]) + "\n")
    elif change == "duplicate":
        path.write_text("\n".join([lines[0], *lines]) + "\n")
    else:
        first = json.loads(lines[0])
        first["run_id" if change == "wrong_run" else "independent_1_minimal"] = "invalid"
        path.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    with pytest.raises(v.VerificationError):
        r.load_joined(results, directory)


def test_nonfinite_metrics_rejected(benchmark_run, tmp_path, monkeypatch):
    results, _, _, _ = benchmark_run
    monkeypatch.setattr(v, "_replay", lambda text, case, *_: (
        ("verified_oracle_failure", None, False)
        if case.id in {"R01", "A01"} and not any(not x.is_blank for x in v.parse_history_records(text))
        else ("verified_pass", None, False)))
    directory = tmp_path / "verification"
    v.verify_run(results, directory)
    path = results / "measurements.jsonl"
    rows = v.read_rows(path)
    rows[0]["minimization_seconds"] = float("nan")
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(v.VerificationError, match="incompatible"):
        r.load_joined(results, directory)
    state_path = directory / "verification_state.json"
    state = v.read_json(state_path)
    state["benchmark_hashes"] = v.benchmark_hashes(results)
    state_path.write_text(json.dumps(state))
    with pytest.raises(v.VerificationError, match="metric"):
        r.load_joined(results, directory)


def test_changed_private_history_is_not_compared_as_verified(benchmark_run, tmp_path, monkeypatch):
    results, root, _, _ = benchmark_run
    monkeypatch.setattr(v, "_replay", lambda text, case, *_: (
        ("verified_oracle_failure", None, False)
        if case.id in {"R01", "A01"} and not any(not x.is_blank for x in v.parse_history_records(text))
        else ("verified_pass", None, False)))
    directory = tmp_path / "verification"
    v.verify_run(results, directory)
    meta, state, cases, rows = r.load_joined(results, directory)
    (root / "R01-1" / "A" / "reduced.txt").write_text("modified\n")
    with pytest.raises(v.VerificationError, match="changed after verification"):
        r.summarize(meta, state, cases, rows)


def test_changed_artifact_excluded_from_verified_aggregates(benchmark_run, tmp_path, monkeypatch):
    results, root, _, _ = benchmark_run
    path = root / "R01-1" / "A" / "report.json"
    path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(v, "_replay", lambda text, case, *_: (
        ("verified_oracle_failure", None, False)
        if case.id in {"R01", "A01"} and not any(not x.is_blank for x in v.parse_history_records(text))
        else ("verified_pass", None, False)))
    directory = tmp_path / "verification"
    v.verify_run(results, directory)
    meta, state, cases, rows = r.load_joined(results, directory)
    entry = next(item for item in rows if item[0]["case_id"] == "R01" and item[0]["configuration"] == "A")
    assert not entry[2] and entry[3] == "artifact_hash_mismatch"
    summary = r.summarize(meta, state, cases, rows)
    group = next(x for x in summary["per_case"] if x["case_id"] == "R01" and x["configuration"] == "A")
    assert group["valid_repetition_count"] == 0
    assert group["median_minimization_seconds"] is None
    assert group["exclusion_reasons"] == {"artifact_hash_mismatch": 1}
    pair = summary["paired_speedups"][0]
    assert pair["exclusion_reasons"]["artifact_hash_mismatch"] == 1
    output = tmp_path / "report"
    r.write_report(output, summary, rows)
    with (output / "summary.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    csv_row = next(x for x in csv_rows if x["case_id"] == "R01" and x["configuration"] == "A")
    assert csv_row["exclusion_reason"] == "artifact_hash_mismatch"
    assert csv_row["included_in_verified_aggregates"] == "False"


@pytest.mark.parametrize("reason", [
    "missing_or_invalid_artifact_hash", "report_metrics_mismatch",
    "cleanup_unconfirmed", "deletion_still_passes",
])
def test_specific_verification_exclusion_reason(reason):
    assert r.exclusion_reason({"benchmark_status": "complete"},
                              {"verification_status": "failed", "reason": reason}) == reason


@pytest.mark.parametrize("reason", [
    None, "", "unknown_code", "/Users/private/secret", "token=secret",
    "echo sensitive-command", "artifact_hash_mismatch\nsecret", ["artifact_hash_mismatch"], {},
])
def test_invalid_verification_reason_uses_safe_fallback(reason):
    assert r.exclusion_reason({"benchmark_status": "complete"},
                              {"verification_status": "failed", "reason": reason}) == "verification_failed"
    assert r.exclusion_reason({"benchmark_status": "skipped"},
                              {"verification_status": "not_verified", "reason": reason}) == "benchmark_skipped"
