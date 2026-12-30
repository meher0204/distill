import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmarks import run as h, verify as v
from distill.replay import ReplayResult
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


def test_manifest_and_dataset_validation(benchmark_run):
    results, root, meta, _ = benchmark_run
    m, _, cases, _, _ = v.load_benchmark(results)
    assert v.locate_workspace(m, cases, m["repetitions"]) == root
    manifest = v.read_json(root / "manifest.json")
    manifest["run_id"] = "0" * 32
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(v.VerificationError, match="manifest"):
        v.locate_workspace(m, cases, 1)
    meta["dataset_sha256"] = "0" * 64
    (results / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(v.VerificationError, match="Dataset hash"):
        v.load_benchmark(results)


def test_historical_version_is_never_used_for_execution(benchmark_run, tmp_path, monkeypatch):
    results, _, meta, _ = benchmark_run
    meta["distill_version"] = "0.1.0"
    (results / "metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(v, "__version__", "1.0.0")
    inspect = Mock(side_effect=AssertionError("Docker must not be inspected"))
    replay = Mock(side_effect=AssertionError("Docker must not be executed"))
    monkeypatch.setattr(h, "inspect_image", inspect)
    monkeypatch.setattr(v, "_replay", replay)
    assert v.load_benchmark_for_report(results)[0]["distill_version"] == "0.1.0"
    with pytest.raises(v.VerificationError, match="Incompatible"):
        v.verify_run(results, tmp_path / "verification")
    inspect.assert_not_called()
    replay.assert_not_called()
    assert not (tmp_path / "verification").exists()


@pytest.mark.parametrize("version", ["2.0.0", "0.1", "0.1.0 ", "", None, True, [], {}])
def test_report_loader_rejects_unsupported_versions(benchmark_run, monkeypatch, version):
    results, _, meta, _ = benchmark_run
    meta["distill_version"] = version
    (results / "metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(v, "__version__", "1.0.0")
    with pytest.raises(v.VerificationError, match="Incompatible"):
        v.load_benchmark_for_report(results)


def test_missing_artifacts_and_duplicate_rows(benchmark_run, tmp_path, monkeypatch):
    results, root, _, _ = benchmark_run
    (root / "R01-1" / "A" / "reduced.txt").unlink()
    runner = Mock()
    monkeypatch.setattr(v, "_replay", runner)
    with pytest.raises(v.VerificationError, match="artifact"):
        v.verify_run(results, tmp_path / "verify")
    runner.assert_not_called()
    path = results / "measurements.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], *lines]) + "\n")
    with pytest.raises(v.VerificationError, match="Duplicate"):
        v.load_benchmark(results)


@pytest.mark.parametrize("original,reduced,expected", [
    (b"a\r\n\r\na\r\nb\n", b"\r\na\r\nb\n", (3, 4)),
    (b"x\nx\n", b"x\n", (None,)),
    (b"x\n \t\ny", b" \t\ny", (3,)),
    (b"x\n", b"", ()),
    (b"x\n\n", b"\n", ()),
])
def test_exact_history_integrity(original, reduced, expected):
    assert v.history_integrity(original, reduced) == expected


@pytest.mark.parametrize("original,reduced", [
    (b"a\nb\n", b"b\na\n"), (b"a\n", b"b\n"),
    (b"a\r\n", b"a\n"), (b"a\n\n", b"a\n"),
    (b"a\n", b"a\r"), (b"a\n", b"\xff"),
])
def test_invalid_history_integrity(original, reduced):
    with pytest.raises(v.VerificationError):
        v.history_integrity(original, reduced)


def test_fresh_runner_configuration(tmp_path):
    meta = {"image": "debian:bookworm-slim", "image_id": "sha256:" + "a" * 64,
            "image_platform": "linux/arm64"}
    image = h.ImageIdentity(meta["image_id"], meta["image_platform"])
    result = ReplayResult(True, 0, False, tmp_path / "log", 1, cleanup_succeeded=True,
                          verified=True, image_id=image.image_id)
    runner = Mock(return_value=result)
    case = v.load_dataset()[0]
    outcome = v._replay("", case, meta, tmp_path, inspect=lambda _: image, runner=runner)
    assert outcome == ("verified_pass", None, False)
    kwargs = runner.call_args.kwargs
    assert kwargs["history"] == "" and kwargs["cache_enabled"] is False
    assert kwargs["network_enabled"] is False and kwargs["image"] == image.image_id
    assert kwargs["verification_command"] == case.oracle
    assert kwargs["container_user"] == h.CONTAINER_USER
    runner.return_value = replace(result, timed_out=True)
    assert v._replay("", case, meta, tmp_path, inspect=lambda _: image, runner=runner)[0] == "inconclusive"
    runner.return_value = replace(result, cleanup_succeeded=False)
    assert v._replay("", case, meta, tmp_path, inspect=lambda _: image, runner=runner)[2] is True


def test_full_verification_and_empty_and_timeout(benchmark_run, tmp_path, monkeypatch):
    results, root, _, _ = benchmark_run
    calls = []
    def replay(text, case, meta, log):
        calls.append((case.id, text))
        # Controlled outcomes for the fixture's retained records.
        is_empty = not any(not r.is_blank for r in parse_history_records(text))
        if case.id in {"A01", "R01"} and is_empty:
            return "verified_oracle_failure", None, False
        return "verified_pass", None, False
    monkeypatch.setattr(v, "_replay", replay)
    output = tmp_path / "verification"
    state = v.verify_run(results, output)
    assert state["status"] == "completed" and state["outcome"] == "passed"
    rows = v.read_rows(output / "verification.jsonl")
    assert len(rows) == 12
    a = next(r for r in rows if r["case_id"] == "A01" and r["configuration"] == "A")
    assert a["independent_1_minimal"] is True and a["deletion_checks"][0]["original_line"] == 1
    z = next(r for r in rows if r["case_id"] == "Z01")
    assert z["required_deletion_checks"] == 0 and z["reduced_replay"] == "verified_pass"
    assert any(case == "Z01" and text == "" for case, text in calls)
    assert not any(case == "I01" for case, _ in calls)
    assert [r["expected_timeout_status"] for r in rows if r["case_id"] == "I01"] == [
        "validated", "validated", "not_applicable"]
    assert (output / "verification.jsonl").stat().st_mode & 0o777 == 0o600
    assert (root / ("verification-" + state["verification_id"])).stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("deletion,expected", [
    ("verified_pass", "failed"), ("inconclusive", "inconclusive"),
])
def test_deletion_outcomes(benchmark_run, tmp_path, monkeypatch, deletion, expected):
    results, _, _, _ = benchmark_run
    def replay(text, case, meta, log):
        if not any(not r.is_blank for r in parse_history_records(text)):
            return deletion, None, False
        return "verified_pass", None, False
    monkeypatch.setattr(v, "_replay", replay)
    out = tmp_path / "verification"
    v.verify_run(results, out)
    a = next(r for r in v.read_rows(out / "verification.jsonl") if r["case_id"] == "A01")
    assert a["verification_status"] == expected
    assert a["independent_1_minimal"] is (False if expected == "failed" else None)


def test_cleanup_and_image_change_stop(benchmark_run, tmp_path, monkeypatch):
    results, _, _, image = benchmark_run
    calls = []
    def replay(*args):
        calls.append(1)
        return "inconclusive", "cleanup_unconfirmed", True
    monkeypatch.setattr(v, "_replay", replay)
    out = tmp_path / "verify"
    state = v.verify_run(results, out)
    assert state["status"] == "safety_aborted" and len(calls) == 1
    assert all(r["verification_status"] == "not_verified"
               for r in v.read_rows(out / "verification.jsonl")[1:])
    monkeypatch.setattr(h, "inspect_image", lambda _: h.ImageIdentity("sha256:" + "b" * 64, image.platform))
    state = v.verify_run(results, tmp_path / "changed")
    assert state["stop_reason"] == "image_identity_changed" and len(calls) == 1


def test_interruption_and_private_permissions(benchmark_run, tmp_path, monkeypatch):
    import os
    results, _, _, _ = benchmark_run
    monkeypatch.setattr(v, "_replay", Mock(side_effect=KeyboardInterrupt))
    out = tmp_path / "interrupted"
    old = os.umask(0o777)
    try:
        with pytest.raises(KeyboardInterrupt):
            v.verify_run(results, out)
        assert v.read_json(out / "verification_state.json")["status"] == "incomplete"
        assert out.stat().st_mode & 0o777 == 0o700
        assert (out / "verification_state.json").stat().st_mode & 0o777 == 0o600
    finally:
        os.umask(old)


def test_image_change_after_replay_aborts(tmp_path):
    meta = {"image": "debian:bookworm-slim", "image_id": "sha256:" + "a" * 64,
            "image_platform": "linux/arm64"}
    image = h.ImageIdentity(meta["image_id"], meta["image_platform"])
    changed = h.ImageIdentity("sha256:" + "b" * 64, image.platform)
    inspect = Mock(side_effect=[image, changed])
    runner = Mock(return_value=ReplayResult(True, 0, False, tmp_path / "log", 1,
                                            cleanup_succeeded=True, verified=True, image_id=image.image_id))
    outcome = v._replay("", v.load_dataset()[0], meta, tmp_path, inspect=inspect, runner=runner)
    assert outcome == ("inconclusive", "image_identity_changed", True)
    runner.assert_called_once()


def test_incomplete_benchmark_state_rejected_before_replay(benchmark_run, tmp_path, monkeypatch):
    results, _, _, _ = benchmark_run
    state_path = results / "run_state.json"
    state = v.read_json(state_path)
    state["status"] = "safety_aborted"
    state_path.write_text(json.dumps(state))
    replay = Mock()
    monkeypatch.setattr(v, "_replay", replay)
    with pytest.raises(v.VerificationError, match="incomplete"):
        v.verify_run(results, tmp_path / "verify")
    replay.assert_not_called()


def test_output_limit_never_verifies_as_pass(tmp_path):
    meta = {"image": "debian:bookworm-slim", "image_id": "sha256:" + "a" * 64,
            "image_platform": "linux/arm64"}
    image = h.ImageIdentity(meta["image_id"], meta["image_platform"])
    result = ReplayResult(True, 0, False, tmp_path / "log", 1, output_limited=True,
                          cleanup_succeeded=True, verified=True, image_id=image.image_id)
    outcome, _, stop = v._replay("", v.load_dataset()[0], meta, tmp_path,
                               inspect=lambda _: image, runner=Mock(return_value=result))
    assert outcome == "inconclusive" and not stop


@pytest.mark.parametrize("damage", ["false", "missing", "truncated"])
def test_i01_uncertain_cleanup_stops_later_replays(benchmark_run, tmp_path, monkeypatch, damage):
    results, root, _, _ = benchmark_run
    log = root / "I01-1" / "A" / "logs" / "test.log"
    if damage == "false":
        log.write_text(log.read_text().replace("Cleanup succeeded: True", "Cleanup succeeded: False"))
    elif damage == "missing":
        log.unlink()
    else:
        log.write_text("Combined container output follows:\n\nbench_oracle_started\nCleanup succeeded:")
    load = v.load_benchmark
    def timeout_first(path):
        meta, state, cases, expected, rows = load(path)
        expected = sorted(expected, key=lambda item: item["case_id"] != "I01")
        return meta, state, cases, expected, rows
    monkeypatch.setattr(v, "load_benchmark", timeout_first)
    replay = Mock()
    monkeypatch.setattr(v, "_replay", replay)
    out = tmp_path / "verification"
    state = v.verify_run(results, out)
    assert state["status"] == "safety_aborted"
    assert state["stop_reason"] == "timeout_cleanup_unconfirmed"
    assert v.read_json(out / "verification_state.json")["status"] == "safety_aborted"
    rows = v.read_rows(out / "verification.jsonl")
    assert rows[0]["verification_status"] == "safety_aborted"
    assert all(r["verification_status"] == "not_verified" for r in rows[1:])
    replay.assert_not_called()


@pytest.mark.parametrize("artifact_name", ["history.txt", "reduced.txt", "report.json"])
def test_changed_artifact_never_replayed(benchmark_run, tmp_path, monkeypatch, artifact_name):
    results, root, _, _ = benchmark_run
    path = root / "R01-1" / ("history.txt" if artifact_name == "history.txt" else "A/" + artifact_name)
    if artifact_name == "history.txt":
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    elif artifact_name == "reduced.txt":
        path.write_bytes(b"true\n")  # Same command count, different exact bytes.
    else:
        report = json.loads(path.read_bytes())
        report["extra"] = "replacement with matching counters"
        path.write_text(json.dumps(report))
    calls = []
    def replay(text, case, meta, log):
        calls.append((case.id, log.name))
        if case.id in {"R01", "A01"} and not any(not r.is_blank for r in parse_history_records(text)):
            return "verified_oracle_failure", None, False
        return "verified_pass", None, False
    monkeypatch.setattr(v, "_replay", replay)
    out = tmp_path / "verification"
    v.verify_run(results, out)
    rows = v.read_rows(out / "verification.jsonl")
    affected = [r for r in rows if r["case_id"] == "R01" and
                (artifact_name == "history.txt" or r["configuration"] == "A")]
    assert all(r["verification_status"] == "failed" and r["reason"] == "artifact_hash_mismatch"
               for r in affected)
    assert not any(case == "R01" and (artifact_name == "history.txt" or name == "R01-1-A")
                   for case, name in calls)


@pytest.mark.parametrize("key,value", [
    ("original_sha256", None), ("reduced_sha256", "bad"), ("report_sha256", "A" * 64),
])
def test_missing_or_malformed_hash_excluded(benchmark_run, tmp_path, monkeypatch, key, value):
    results, _, _, _ = benchmark_run
    path = results / "measurements.jsonl"
    rows = v.read_rows(path)
    row = next(r for r in rows if r["case_id"] == "R01" and r["configuration"] == "A")
    row[key] = value
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls = []
    def replay(text, case, meta, log):
        calls.append(log.name)
        return "verified_pass", None, False
    monkeypatch.setattr(v, "_replay", replay)
    out = tmp_path / "verification"
    v.verify_run(results, out)
    result = next(r for r in v.read_rows(out / "verification.jsonl")
                  if r["case_id"] == "R01" and r["configuration"] == "A")
    assert result["reason"] == "missing_or_invalid_artifact_hash"
    assert "R01-1-A" not in calls


def test_measurement_run_identity_required(benchmark_run, tmp_path, monkeypatch):
    results, _, _, _ = benchmark_run
    path = results / "measurements.jsonl"
    rows = v.read_rows(path)
    rows[0]["run_id"] = "0" * 32
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    replay = Mock()
    monkeypatch.setattr(v, "_replay", replay)
    with pytest.raises(v.VerificationError, match="run identity"):
        v.verify_run(results, tmp_path / "verification")
    replay.assert_not_called()


@pytest.mark.parametrize("original,reduced,expected", [
    (b"x\nx\n", b"x\n", (None,)),
    (b"x\nx\nx\n", b"x\nx\n", (None, None)),
    (b"x\ny\nx\n", b"y\nx\n", (2, 3)),
    (b"x\r\n\r\nx\r\nx\r\n", b"\r\nx\r\n", (None,)),
    (b"x\n\nx\n", b"\nx\n", (3,)),
])
def test_source_identity_only_when_unambiguous(original, reduced, expected):
    assert v.history_integrity(original, reduced) == expected


def test_ambiguous_source_still_checks_each_reduced_line(tmp_path):
    case = replace(v.load_dataset()[0], history=("x", "x", "", "y"))
    original, reduced = b"x\nx\n\ny\n", b"x\n\ny\n"
    retained = v.history_integrity(original, reduced)
    assert retained == (None, 4)
    row = {"case_id": case.id, "repetition": 1, "configuration": "A", "benchmark_status": "complete"}
    calls = []
    def replay(text, *_):
        calls.append(text)
        return ("verified_pass" if len(calls) <= 2 else "verified_oracle_failure", None, False)
    result = v.verify_measurement({"run_id": "a" * 32, "settings": {}, "image": "",
                                   "image_id": "", "image_platform": "", "dataset_sha256": "",
                                   "distill_version": ""}, row, case, {}, tmp_path, tmp_path,
                                  "b" * 32, replay_fn=replay, prepared=(original, reduced, retained))
    assert result["independent_1_minimal"] is True
    assert result["deletion_checks"] == [
        {"reduced_line": 1, "original_line": None, "outcome": "verified_oracle_failure"},
        {"reduced_line": 3, "original_line": 4, "outcome": "verified_oracle_failure"}]
    assert calls[2:] == ["\ny\n", "x\n\n"]


def test_i01_ambiguous_cli_cleanup_evidence_aborts(benchmark_run, tmp_path, monkeypatch):
    results, root, _, _ = benchmark_run
    (root / "I01-1" / "A" / "stderr.txt").write_text("truncated\n")
    load = v.load_benchmark
    def timeout_first(path):
        meta, state, cases, expected, rows = load(path)
        return meta, state, cases, sorted(expected, key=lambda item: item["case_id"] != "I01"), rows
    monkeypatch.setattr(v, "load_benchmark", timeout_first)
    replay = Mock()
    monkeypatch.setattr(v, "_replay", replay)
    state = v.verify_run(results, tmp_path / "verification")
    assert state["status"] == "safety_aborted"
    replay.assert_not_called()


def test_cross_run_artifact_substitution_rejected(benchmark_run, tmp_path, monkeypatch):
    results, root, _, _ = benchmark_run
    replacement = tmp_path / "other-run" / "report.json"
    replacement.parent.mkdir()
    report = json.loads((root / "R01-1" / "A" / "report.json").read_bytes())
    report["other_run"] = "different run"
    replacement.write_text(json.dumps(report))
    (root / "R01-1" / "A" / "report.json").write_bytes(replacement.read_bytes())
    calls = []
    def replay(text, case, meta, log):
        calls.append(log.name)
        return "verified_pass", None, False
    monkeypatch.setattr(v, "_replay", replay)
    out = tmp_path / "verification"
    v.verify_run(results, out)
    row = next(r for r in v.read_rows(out / "verification.jsonl")
               if r["case_id"] == "R01" and r["configuration"] == "A")
    assert row["verification_status"] == "failed" and row["reason"] == "artifact_hash_mismatch"
    assert "R01-1-A" not in calls
