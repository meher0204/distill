from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmarks import run as harness
from benchmarks.dataset import load_dataset
from distill.cache import ResultCache


@pytest.fixture
def cases():
    return {case.id: case for case in load_dataset()}


@pytest.fixture
def settings(tmp_path):
    return harness.make_parser().parse_args(["--output-dir", str(tmp_path / "results")])


def report_for(case, config="A"):
    original = harness._command_count(case.materialize_history())
    return {
        "status": "complete_1_minimal", "original_command_count": original,
        "reduced_command_count": 1, "candidate_callback_count": 3,
        "cache_hit_count": 0 if config == "A" else 2, "memo_reuse_count": 4,
        "verified_pass_count": 1, "verified_oracle_failure_count": 2,
        "inconclusive_count": 0,
    }


def artifacts(work, case, config="A"):
    (work / "reduced.txt").write_text(case.history[1] + "\n", encoding="utf-8")
    (work / "report.json").write_text(json.dumps(report_for(case, config)), encoding="utf-8")


def identity():
    return harness.ImageIdentity("sha256:" + "a" * 64, "linux/arm64")


def metadata():
    return {"run_id": "a" * 32, "image_id": identity().image_id, "image_platform": identity().platform}


@pytest.mark.parametrize("option,value", [
    ("--repetitions", "0"), ("--repetitions", "-1"), ("--repetitions", "1.5"),
    ("--outer-timeout", "0"), ("--outer-timeout", "nan"), ("--outer-timeout", "inf"),
    ("--max-experiments", "-1"),
])
def test_invalid_arguments(tmp_path, option, value):
    with pytest.raises(SystemExit) as error:
        harness.make_parser().parse_args(["--output-dir", str(tmp_path), option, value])
    assert error.value.code == 2


def test_case_selection(cases):
    selected = harness.select_cases(tuple(cases.values()), "F02, R01")
    assert [case.id for case in selected] == ["F02", "R01"]
    assert len(harness.select_cases(tuple(cases.values()), None)) == 15
    for invalid in ("R01,R01", "R01,", "", "X99"):
        with pytest.raises(harness.BenchmarkError):
            harness.select_cases(tuple(cases.values()), invalid)


def test_existing_destination_rejected(tmp_path, monkeypatch):
    destination = tmp_path / "exists"
    destination.mkdir()
    preflight = Mock()
    monkeypatch.setattr(harness, "environment_metadata", preflight)
    with pytest.raises(SystemExit) as error:
        harness.main(["--output-dir", str(destination)])
    assert error.value.code == 2
    preflight.assert_not_called()


def test_dangling_destination_rejected(tmp_path):
    destination = tmp_path / "link"
    destination.symlink_to(tmp_path / "absent")
    with pytest.raises(SystemExit) as error:
        harness.main(["--output-dir", str(destination)])
    assert error.value.code == 2


def test_configuration_order():
    assert harness.configuration_order(1) == ("A", "B", "C")
    assert harness.configuration_order(2) == ("B", "C", "A")


def test_arguments_are_separate_and_offline(tmp_path, settings, cases):
    case = cases["E02"]
    history, work, cache = tmp_path / "history", tmp_path / "A", tmp_path / "cache"
    for config in ("A", "B", "C"):
        args = harness.cli_arguments(case, config, history, work, cache, settings)
        assert args[:4] == [harness.sys.executable, "-m", "distill", "minimize"]
        assert args[args.index("--verify") + 1] == case.oracle
        assert args[args.index("--network") + 1] == "disabled"
        assert "--yes" in args
        assert args[args.index("--cache") + 1] == ("disabled" if config == "A" else "enabled")
        assert args[args.index("--cache-path") + 1] != str(cache) if config == "A" else (
            args[args.index("--cache-path") + 1] == str(cache))
        assert args[args.index("--output") + 1] != args[args.index("--report") + 1]


def test_execute_cli_uses_argument_list_without_shell(tmp_path, monkeypatch):
    process = Mock()
    process.wait.return_value = 0
    popen = Mock(return_value=process)
    monkeypatch.setattr(harness.subprocess, "Popen", popen)
    args = ["python", "-m", "distill", "--verify", "$(not-host-executed)"]
    result = harness.execute_cli(args, tmp_path, 5)
    assert result.exit_code == 0
    assert popen.call_args.args[0] == args
    assert popen.call_args.kwargs["shell"] is False
    assert popen.call_args.kwargs["start_new_session"] is True


def test_outer_timeout_terminates_cli_group(tmp_path, monkeypatch):
    process = Mock(pid=123)
    process.wait.side_effect = [subprocess.TimeoutExpired("cli", 1),
                                subprocess.TimeoutExpired("cli", 35), 0, 0]
    monkeypatch.setattr(harness.subprocess, "Popen", Mock(return_value=process))
    kill = Mock()
    monkeypatch.setattr(harness.os, "killpg", kill)
    monkeypatch.setattr(harness, "cleanup_recorded_experiments", Mock(return_value=False))
    result = harness.execute_cli(["cli"], tmp_path, 1)
    assert result.outer_timeout and result.cleanup_confirmed is False
    process.send_signal.assert_called_once_with(harness.signal.SIGINT)
    kill.assert_called_once_with(123, harness.signal.SIGTERM)


def test_successful_report_accounting(tmp_path, cases):
    case = cases["R01"]
    artifacts(tmp_path, case, "B")
    result = harness.classify_invocation(case, "B", tmp_path, harness.Invocation(0, 2.5, False, None))
    assert result["benchmark_status"] == "complete"
    assert result["reduction_percent"] == 80
    assert result["cache_hit_rate"] == pytest.approx(2 / 3)
    assert result["candidate_fresh_execution_attempts"] == 1
    assert result["memo_reuse_count"] == 4
    assert result["baseline_fresh_attempts"] == 1
    assert result["cleanup_confirmed"] is True


def test_zero_callbacks_have_null_hit_rate(cases):
    case = cases["R01"]
    report = report_for(case)
    for key in harness.COUNT_FIELDS:
        report[key] = 0
    result = harness.parse_report(report, case, case.history[1] + "\n", "A")
    assert result["cache_hit_rate"] is None
    assert result["candidate_fresh_execution_attempts"] == 0


@pytest.mark.parametrize("changes", [
    {"status": "incomplete"}, {"cache_hit_count": 4}, {"cache_hit_count": -1},
    {"verified_pass_count": 9}, {"inconclusive_count": 1},
    {"original_command_count": 99}, {"reduced_command_count": 2},
    {"candidate_callback_count": True}, {"memo_reuse_count": None},
    {"cache_hit_count": 1},
])
def test_invalid_reports_rejected(cases, changes):
    case = cases["R01"]
    report = report_for(case)
    report.update(changes)
    with pytest.raises(harness.BenchmarkError):
        harness.parse_report(report, case, case.history[1] + "\n", "A")


def test_missing_and_malformed_artifacts(tmp_path, cases):
    case = cases["R01"]
    invocation = harness.Invocation(0, 1, False, None)
    assert harness.classify_invocation(case, "A", tmp_path, invocation)["benchmark_status"] == "publication_failure"
    (tmp_path / "reduced.txt").write_text("printf alpha > result\n")
    (tmp_path / "report.json").write_text("{")
    assert harness.classify_invocation(case, "A", tmp_path, invocation)["benchmark_status"] == "invalid_report"


def experiment_log(work, name="one.log", result="TIMEOUT", cleanup=True, output="bench_oracle_started\n", error=None):
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    if error is None:
        error = ("Experiment timed out during replay or verification." if result == "TIMEOUT"
                 else "Verification command failed with exit code 1.")
    (logs / name).write_text(
        "Verification command:\nprintf 'bench_oracle_started\\n'; sleep 30\n"
        "Combined container output follows:\n\n" + output
        + f"\nResult: {result}\nOracle exit code: not available\n"
        + f"Cleanup succeeded: {cleanup}\nDuration seconds: 10.00\nError: {error}\n",
        encoding="utf-8")


def timeout_log(work, marker=True):
    experiment_log(work, output="bench_oracle_started\n" if marker else "")
    (work / "stderr.txt").write_text(
        "Result: INCOMPLETE BASELINE\nReason: Experiment timed out during replay or verification.\n")



def test_expected_timeout_requires_observed_marker_and_cleanup(tmp_path, cases):
    case = cases["I01"]
    timeout_log(tmp_path)
    invocation = harness.Invocation(2, 10, False, None)
    assert harness.classify_invocation(case, "B", tmp_path, invocation)["benchmark_status"] == "expected_timeout"
    log = tmp_path / "logs" / "one.log"
    log.write_text(log.read_text().replace("\nbench_oracle_started\n", "\n"))
    assert harness.classify_invocation(case, "B", tmp_path, invocation)["benchmark_status"] != "expected_timeout"


def test_docker_failure_is_not_expected_timeout(tmp_path, cases):
    (tmp_path / "stderr.txt").write_text(
        "Result: INCOMPLETE BASELINE\nReason: Image 'debian:missing' is not available locally and network access is disabled.\n")
    result = harness.classify_invocation(cases["I01"], "B", tmp_path, harness.Invocation(2, 1, False, None))
    assert result["benchmark_status"] == "environment_failure"


def test_timeout_with_unconfirmed_cleanup_is_not_expected(tmp_path, cases):
    timeout_log(tmp_path)
    log = tmp_path / "logs" / "one.log"
    log.write_text(log.read_text().replace("Cleanup succeeded: True", "Cleanup succeeded: False"))
    result = harness.classify_invocation(cases["I01"], "B", tmp_path, harness.Invocation(2, 10, False, None))
    assert result["failure_reason"] == "cleanup_unconfirmed"


def test_failure_categories_are_sanitized(tmp_path, cases):
    for text, expected in [
        ("Result: INCOMPLETE — EXPERIMENT LIMIT REACHED", "experiment_limit"),
        ("Result: INCOMPLETE EXPERIMENT", "incomplete_candidate"),
        ("Result: ORIGINAL HISTORY FAILED VERIFICATION", "baseline_failure"),
        ("Result: REPORT PUBLICATION FAILED", "publication_failure"),
    ]:
        (tmp_path / "stderr.txt").write_text(text + "\nReason: /Users/private/secret\n")
        result = harness.classify_invocation(cases["R01"], "A", tmp_path,
                                             harness.Invocation(2, 1, False, None))
        assert result["benchmark_status"] == expected
        assert "/Users" not in json.dumps(result)


def setup_run(settings, tmp_path):
    settings.output_dir.mkdir()
    private = tmp_path / "private"
    private.mkdir()
    return private


def fake_executor(case, calls, fail_b=False, outer=False):
    def execute(arguments, work, outer_timeout):
        config = work.name
        cache = Path(arguments[arguments.index("--cache-path") + 1])
        calls.append((config, cache, Path(arguments[arguments.index("--history") + 1])))
        if outer:
            return harness.Invocation(None, 1, True, False)
        if config == "B" and fail_b:
            experiment_log(work, result="FAIL", output="")
            (work / "stderr.txt").write_text("Result: ORIGINAL HISTORY FAILED VERIFICATION\nReason: Verification command failed with exit code 1.\n")
            return harness.Invocation(1, 1, False, None)
        if config == "B":
            assert not cache.exists()
            database = ResultCache(cache)
            assert database.put(cache_key="key", status="PASS", exit_code=0,
                                image_id="image", config_fingerprint="config",
                                runner_version="week4-crlf-v1", network_mode="none",
                                verified=True, cleanup_succeeded=True)
        if config == "C":
            assert harness.has_warm_cache(cache)
        artifacts(work, case, config)
        return harness.Invocation(0, 1, False, None)
    return execute


def test_cold_warm_isolation_and_incremental_records(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    settings.repetitions = 2
    calls = []
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    monkeypatch.setattr(harness, "execute_cli", fake_executor(cases["R01"], calls))
    assert harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    assert [call[0] for call in calls] == ["A", "B", "C", "B", "C", "A"]
    assert calls[0][1] != calls[1][1] == calls[2][1]
    assert calls[1][1] != calls[3][1] == calls[4][1]
    assert calls[0][2] == calls[1][2] == calls[2][2] != calls[3][2]
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and all(row["benchmark_status"] == "complete" for row in rows)
    assert rows[1]["candidate_fresh_execution_attempts"] == 1
    assert str(tmp_path) not in json.dumps(rows)
    assert all(row["independent_1_minimal"] is None for row in rows)


def test_failed_cold_skips_warm(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    calls = []
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    monkeypatch.setattr(harness, "execute_cli", fake_executor(cases["R01"], calls, fail_b=True))
    assert not harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    assert [call[0] for call in calls] == ["A", "B"]
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert rows[-1]["benchmark_status"] == "skipped"
    assert rows[-1]["failure_reason"] == "cold_cache_not_available"


def test_image_change_invalidates_and_stops(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    changed = harness.ImageIdentity("sha256:" + "b" * 64, "linux/arm64")
    monkeypatch.setattr(harness, "inspect_image", Mock(side_effect=[identity(), changed]))
    calls = []
    monkeypatch.setattr(harness, "execute_cli", fake_executor(cases["R01"], calls))
    assert not harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert len(calls) == 1
    assert rows[0]["failure_reason"] == "image_identity_changed"
    assert rows[0]["candidate_callback_count"] is None
    assert all(row["benchmark_status"] == "skipped" for row in rows[1:])


def test_outer_timeout_stops_further_invocations(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    calls = []
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    monkeypatch.setattr(harness, "execute_cli", fake_executor(cases["R01"], calls, outer=True))
    assert not harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert len(calls) == 1
    assert rows[0]["benchmark_status"] == "outer_timeout"
    assert all(row["failure_reason"] == "outer_timeout_cleanup_unconfirmed" for row in rows[1:])


def test_jsonl_is_flushed_and_rejects_nonfinite(tmp_path):
    path = tmp_path / "measurements.jsonl"
    with path.open("x") as stream:
        harness.append_measurement(stream, {"status": "first"})
        assert json.loads(path.read_text()) == {"status": "first"}
        with pytest.raises(ValueError):
            harness.append_measurement(stream, {"seconds": float("nan")})


def test_metadata_sanitization_and_preflight(monkeypatch):
    def output(args):
        if args[:2] == ["docker", "version"]:
            return json.dumps({"Client": {"Version": "27.1.0"}, "Server": {"Version": "27.1.0"}})
        if args[:3] == ["docker", "image", "inspect"]:
            return identity().image_id + "|linux/arm64"
        if args[:3] == ["git", "rev-parse", "HEAD"]:
            return "a" * 40
        return "?? untracked"
    monkeypatch.setattr(harness, "_command_output", output)
    result = harness.environment_metadata("debian:bookworm-slim")
    assert result["git_dirty"] is True
    assert result["image_id"] == identity().image_id
    assert len(result["dataset_sha256"]) == 64
    assert str(harness.ROOT) not in json.dumps(result)
    for value in ("/Users/private", "token with spaces", None):
        with pytest.raises(harness.BenchmarkError):
            harness._safe_version(value)


def test_timeout_case_skips_warm_without_requiring_cache(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    calls = []
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())

    def execute(arguments, work, outer_timeout):
        calls.append(work.name)
        timeout_log(work)
        return harness.Invocation(2, 10, False, None)

    monkeypatch.setattr(harness, "execute_cli", execute)
    assert harness.run_benchmark(settings, (cases["I01"],), metadata(), private)
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert calls == ["A", "B"]
    assert [row["benchmark_status"] for row in rows] == ["expected_timeout", "expected_timeout", "skipped"]
    assert rows[-1]["failure_reason"] == "timeout_fixture_has_no_warm_cache"
    assert rows[0]["verified_oracle_failure_count"] is None


def test_missing_cold_database_skips_warm(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    calls = []
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())

    def execute(arguments, work, outer_timeout):
        calls.append(work.name)
        artifacts(work, cases["R01"], work.name)
        return harness.Invocation(0, 1, False, None)

    monkeypatch.setattr(harness, "execute_cli", execute)
    assert not harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert calls == ["A", "B"]
    assert rows[1]["failure_reason"] == "cold_cache_missing"
    assert rows[2]["benchmark_status"] == "skipped"


def test_empty_or_corrupt_cold_cache_is_not_warm(tmp_path):
    path = tmp_path / "cache.sqlite3"
    assert not harness.has_warm_cache(path)
    path.write_bytes(b"not a database")
    assert not harness.has_warm_cache(path)
    path.unlink()
    ResultCache(path)
    assert not harness.has_warm_cache(path)


def test_timeout_fixture_cannot_be_marked_successful(tmp_path, cases):
    result = harness.classify_invocation(cases["I01"], "A", tmp_path,
                                         harness.Invocation(0, 1, False, None))
    assert result["benchmark_status"] == "unexpected_baseline_outcome"


def test_missing_image_preflight_is_actionable(monkeypatch):
    monkeypatch.setattr(harness, "_command_output", Mock(side_effect=harness.BenchmarkError("failed")))
    with pytest.raises(harness.BenchmarkError, match="unavailable locally"):
        harness.inspect_image("debian:bookworm-slim")
    with pytest.raises(harness.BenchmarkError, match="Docker client or engine"):
        harness.environment_metadata("debian:bookworm-slim")


@pytest.mark.parametrize("case_id,phase", [("R01", "baseline"), ("R01", "candidate"), ("I01", "baseline")])
def test_uncertain_cleanup_stops_all_later_invocations(tmp_path, settings, cases, monkeypatch, case_id, phase):
    private = setup_run(settings, tmp_path)
    calls = []
    inspections = []
    monkeypatch.setattr(harness, "inspect_image", lambda image: inspections.append(image) or identity())

    def execute(arguments, work, outer_timeout):
        calls.append(work.name)
        if phase == "candidate":
            experiment_log(work, "baseline.log", result="PASS", output="", error="none")
            experiment_log(work, "candidate.log", result="FAIL", cleanup=False, output="",
                           error="Container cleanup failed or was unconfirmed: unavailable")
            (work / "stdout.txt").write_text("Diagnostic summary: callbacks=1, cache_hits=0, memo_reuses=0, verified_passes=0, verified_oracle_failures=0, inconclusive=1\n")
            label = "INCOMPLETE EXPERIMENT"
        else:
            experiment_log(work, cleanup=False)
            label = "INCOMPLETE BASELINE"
        (work / "stderr.txt").write_text(f"Result: {label}\nReason: Container cleanup failed or was unconfirmed: unavailable\n")
        return harness.Invocation(2, 1, False, None)

    monkeypatch.setattr(harness, "execute_cli", execute)
    assert not harness.run_benchmark(settings, (cases[case_id], cases["R02"]), metadata(), private)
    assert calls == ["A"]
    assert len(inspections) == 1
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert rows[0]["cleanup_confirmed"] is False
    assert all(row["benchmark_status"] == "skipped" for row in rows[1:])
    state = json.loads((settings.output_dir / "run_state.json").read_text())
    assert state["status"] == "safety_aborted"
    assert not state["orchestration_complete"] and not state["all_outcomes_successful"]
    assert state["stop_reason"] == "container_cleanup_unconfirmed"


def test_precontainer_failure_allows_later_measurements(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    calls = []
    normal = fake_executor(cases["R01"], calls)

    def execute(arguments, work, timeout):
        if work.name == "A":
            calls.append(("A", None, None))
            (work / "stderr.txt").write_text(
                "Result: INCOMPLETE BASELINE\nReason: Image 'debian:missing' is not available locally and network access is disabled.\n")
            return harness.Invocation(2, 1, False, None)
        return normal(arguments, work, timeout)

    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    monkeypatch.setattr(harness, "execute_cli", execute)
    assert not harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    assert [c[0] for c in calls] == ["A", "B", "C"]
    state = json.loads((settings.output_dir / "run_state.json").read_text())
    assert state["status"] == "completed" and state["orchestration_complete"]
    assert state["all_outcomes_successful"] is False


def test_timeout_uses_final_footer_not_container_output(tmp_path, cases):
    experiment_log(tmp_path, cleanup=False,
                   output="bench_oracle_started\nCleanup succeeded: True\nResult: TIMEOUT\n")
    (tmp_path / "stderr.txt").write_text("Result: INCOMPLETE BASELINE\nReason: Experiment timed out during replay or verification.\n")
    result = harness.classify_invocation(cases["I01"], "A", tmp_path, harness.Invocation(2, 1, False, None))
    assert result["benchmark_status"] != "expected_timeout"
    assert result["cleanup_confirmed"] is False


@pytest.mark.parametrize("tail", ["", "Result: TIMEOUT\n", "Result: TIMEOUT\nCleanup succeeded: True\n"])
def test_missing_or_truncated_footer_is_inconclusive(tmp_path, cases, tail):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "one.log").write_text("Combined container output follows:\n\nbench_oracle_started\n" + tail)
    (tmp_path / "stderr.txt").write_text("Result: INCOMPLETE BASELINE\nReason: Experiment timed out during replay or verification.\n")
    result = harness.classify_invocation(cases["I01"], "A", tmp_path, harness.Invocation(2, 1, False, None))
    assert result["benchmark_status"] != "expected_timeout"
    assert result["cleanup_confirmed"] is not True


def test_echoed_oracle_and_container_output_do_not_classify_failure(tmp_path, cases):
    experiment_log(tmp_path, result="FAIL", output="Docker executable\nPUBLICATION FAILED\n")
    (tmp_path / "stdout.txt").write_text("Verification: test 'Docker executable' = x\n")
    (tmp_path / "stderr.txt").write_text("Result: ORIGINAL HISTORY FAILED VERIFICATION\nReason: Verification command failed with exit code 1.\n")
    result = harness.classify_invocation(cases["R01"], "A", tmp_path, harness.Invocation(1, 1, False, None))
    assert result["benchmark_status"] == "baseline_failure"
    (tmp_path / "stderr.txt").write_text("unrecognized failure\n")
    assert harness.classify_invocation(cases["R01"], "A", tmp_path,
                                       harness.Invocation(2, 1, False, None))["benchmark_status"] == "inconclusive_failure"


def test_interruption_persists_safety_abort(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    def interrupt(*args):
        state = json.loads((settings.output_dir / "run_state.json").read_text())
        assert state["status"] == "incomplete"
        assert state["expected_configuration_count"] == 3
        raise KeyboardInterrupt
    monkeypatch.setattr(harness, "execute_cli", interrupt)
    with pytest.raises(KeyboardInterrupt):
        harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    state = json.loads((settings.output_dir / "run_state.json").read_text())
    assert state["status"] == "safety_aborted"
    assert state["all_outcomes_successful"] is False
    assert state["orchestration_complete"] is False
    assert state["stop_reason"] == "interrupted_cleanup_unconfirmed"
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert rows == []  # No CLI was started by the mocked interruption.
    assert state["expected_configuration_count"] == 3


@pytest.mark.parametrize("rows", [
    [("R01", 1, "A")],
    [("R01", 1, "A"), ("R01", 1, "A")],
    [("R01", 1, "B")],
])
def test_measurement_identity_validation(tmp_path, rows):
    path = tmp_path / "measurements.jsonl"
    path.write_text("".join(json.dumps(dict(case_id=c, repetition=r, configuration=k)) + "\n" for c, r, k in rows))
    expected = [dict(case_id="R01", repetition=1, configuration="A"),
                dict(case_id="R01", repetition=1, configuration="C")]
    with pytest.raises(harness.BenchmarkError):
        harness.validate_measurements(path, expected)


@pytest.mark.parametrize("mask", [0o022, 0o777])
def test_private_nested_permissions_and_existing_parent(tmp_path, mask):
    existing = tmp_path / "existing"
    existing.mkdir()
    existing.chmod(0o755)
    old = __import__("os").umask(mask)
    try:
        target = existing / "one" / "two"
        harness.private_directory(target)
        with harness.private_file(target / "artifact.txt", "w") as stream:
            stream.write("private")
        assert (target / "artifact.txt").read_text() == "private"
        assert (existing.stat().st_mode & 0o777) == 0o755
        assert ((existing / "one").stat().st_mode & 0o777) == 0o700
        assert (target.stat().st_mode & 0o777) == 0o700
        assert ((target / "artifact.txt").stat().st_mode & 0o777) == 0o600
    finally:
        __import__("os").umask(old)


def test_public_and_private_run_association(tmp_path, cases, monkeypatch):
    import os
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(harness.tempfile, "gettempdir", lambda: str(temporary))
    meta = {**metadata(), "image": "debian:bookworm-slim", "dataset_sha256": "abc"}
    monkeypatch.setattr(harness, "environment_metadata", lambda _: dict(meta))
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    monkeypatch.setattr(harness, "execute_cli", fake_executor(cases["R01"], []))
    ids = []
    old = os.umask(0o777)
    try:
        for n in (1, 2):
            output = tmp_path / f"results-{n}"
            assert harness.main(["--cases", "R01", "--output-dir", str(output)]) == 0
            public = json.loads((output / "metadata.json").read_text())
            ids.append(public["run_id"])
            root = temporary / ("distill-benchmark-" + public["run_id"])
            manifest = json.loads((root / "manifest.json").read_text())
            assert manifest["run_id"] == public["run_id"]
            assert [entry["configuration"] for entry in manifest["configurations"]] == ["A", "B", "C"]
            for entry in manifest["configurations"]:
                assert (root / entry["history"]).read_text() == cases["R01"].materialize_history()
                assert (root / entry["work_directory"] / "reduced.txt").is_file()
            for path in (root, output):
                assert path.stat().st_mode & 0o777 == 0o700
            for path in (root / "manifest.json", output / "metadata.json",
                         output / "measurements.jsonl", output / "run_state.json"):
                assert path.stat().st_mode & 0o777 == 0o600
            assert str(tmp_path) not in json.dumps(public)
    finally:
        os.umask(old)
    assert ids[0] != ids[1]


def test_interrupted_cli_is_stopped(tmp_path, monkeypatch):
    process = Mock(pid=123)
    process.wait.side_effect = [KeyboardInterrupt(), 0]
    monkeypatch.setattr(harness.subprocess, "Popen", Mock(return_value=process))
    kill = Mock()
    monkeypatch.setattr(harness.os, "killpg", kill)
    monkeypatch.setattr(harness, "cleanup_recorded_experiments", Mock(return_value=True))
    with pytest.raises(harness.BenchmarkInterrupted) as error:
        harness.execute_cli(["cli"], tmp_path, 10)
    assert error.value.cleanup_confirmed is True
    process.send_signal.assert_called_once_with(harness.signal.SIGINT)
    kill.assert_not_called()


def test_successful_measurement_binds_exact_artifact_bytes(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    monkeypatch.setattr(harness, "execute_cli", fake_executor(cases["R01"], []))
    assert harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    import hashlib
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    for row in rows:
        base = private / "R01-1"
        work = base / row["configuration"]
        assert row["run_id"] == metadata()["run_id"]
        for field, path in (("original_sha256", base / "history.txt"),
                            ("reduced_sha256", work / "reduced.txt"),
                            ("report_sha256", work / "report.json")):
            assert row[field] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_unavailable_artifacts_have_null_hashes(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    monkeypatch.setattr(harness, "execute_cli", lambda *args: harness.Invocation(None, 0, False, None))
    assert not harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert all(row[k] is None for row in rows
               for k in ("original_sha256", "reduced_sha256", "report_sha256"))


def test_interrupt_preserves_completed_measurements_and_reports_progress(tmp_path, settings, cases, monkeypatch, capsys):
    private = setup_run(settings, tmp_path)
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    calls = []
    normal = fake_executor(cases["R01"], calls)
    def execute(arguments, work, timeout):
        if work.name == "B":
            raise harness.BenchmarkInterrupted(True, 1.25)
        return normal(arguments, work, timeout)
    monkeypatch.setattr(harness, "execute_cli", execute)
    with pytest.raises(KeyboardInterrupt):
        harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert [r["benchmark_status"] for r in rows] == ["complete", "interrupted"]
    assert rows[1]["cleanup_confirmed"] is True
    assert rows[1]["distill_status"] is None
    state = json.loads((settings.output_dir / "run_state.json").read_text())
    assert state["status"] == "safety_aborted" and not state["orchestration_complete"]
    assert state["stop_reason"] == "interrupted_cleanup_confirmed"
    output = capsys.readouterr().err
    assert "[1/3] R01 repetition=1 config=A cache=disabled COMPLETE" in output
    assert "[2/3] R01 repetition=1 config=B cache=cold INTERRUPTED elapsed=1.2s" in output
    assert str(tmp_path) not in output and cases["R01"].oracle not in output
    assert len(calls) == 1


def test_progress_flushes_and_counts_skips(tmp_path, settings, cases, monkeypatch, capsys):
    private = setup_run(settings, tmp_path)
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    def fail(*args):
        return harness.Invocation(None, 2.5, True, False)
    monkeypatch.setattr(harness, "execute_cli", fail)
    assert not harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    output = capsys.readouterr().err
    assert "[1/3] R01 repetition=1 config=A cache=disabled OUTER_TIMEOUT elapsed=2.5s" in output
    assert "[2/3] R01 repetition=1 config=B cache=cold SKIPPED" in output
    from unittest.mock import patch
    with patch("builtins.print") as printer:
        harness.progress(1, 3, "R01", 1, "A", "START")
    assert printer.call_args.kwargs["flush"] is True


def test_forced_stop_never_confirms_cleanup(tmp_path, monkeypatch):
    process = Mock(pid=123)
    process.wait.side_effect = [subprocess.TimeoutExpired("cli", 35),
                                subprocess.TimeoutExpired("cli", 2), 0]
    kill = Mock()
    monkeypatch.setattr(harness.os, "killpg", kill)
    monkeypatch.setattr(harness, "cleanup_recorded_experiments", Mock(return_value=True))
    assert harness._stop_cli(process, tmp_path) is False
    assert [call.args[1] for call in kill.call_args_list] == [harness.signal.SIGTERM, harness.signal.SIGKILL]


def test_graceful_stop_requires_cleanup_evidence(tmp_path, monkeypatch):
    process = Mock(pid=123)
    process.wait.return_value = 0
    kill = Mock()
    monkeypatch.setattr(harness.os, "killpg", kill)
    monkeypatch.setattr(harness, "cleanup_recorded_experiments", Mock(return_value=False))
    assert harness._stop_cli(process, tmp_path) is False
    process.send_signal.assert_called_once_with(harness.signal.SIGINT)
    kill.assert_not_called()


def test_progress_does_not_change_recorded_minimization_time(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    normal = fake_executor(cases["R01"], [])
    def execute(arguments, work, timeout):
        result = normal(arguments, work, timeout)
        return harness.Invocation(result.exit_code, 12.75, result.outer_timeout, result.cleanup_confirmed)
    monkeypatch.setattr(harness, "execute_cli", execute)
    assert harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert all(row["benchmark_status"] == "complete" and row["minimization_seconds"] == 12.75
               for row in rows)


def test_repeated_interrupts_do_not_abandon_escalation(tmp_path, monkeypatch):
    import signal
    previous = signal.getsignal(signal.SIGINT)
    process = Mock(pid=123)
    def wait(timeout):
        signal.raise_signal(signal.SIGINT)
        raise subprocess.TimeoutExpired("cli", timeout)
    process.wait.side_effect = wait
    kill = Mock()
    monkeypatch.setattr(harness.os, "killpg", kill)
    monkeypatch.setattr(harness, "cleanup_recorded_experiments", Mock(return_value=True))
    assert harness._stop_cli(process, tmp_path) is False
    assert [call.args[1] for call in kill.call_args_list] == [signal.SIGTERM, signal.SIGKILL]
    assert signal.getsignal(signal.SIGINT) == previous


def test_cli_startup_interrupt_keeps_process_owned(tmp_path, monkeypatch):
    import signal
    previous = signal.getsignal(signal.SIGINT)
    process = Mock(pid=123)
    process.wait.return_value = 0
    def spawn(*args, **kwargs):
        signal.raise_signal(signal.SIGINT)
        return process
    monkeypatch.setattr(harness.subprocess, "Popen", spawn)
    monkeypatch.setattr(harness, "cleanup_recorded_experiments", Mock(return_value=False))
    with pytest.raises(harness.BenchmarkInterrupted) as error:
        harness.execute_cli(["cli"], tmp_path, 10)
    assert error.value.started and not error.value.cleanup_confirmed
    process.send_signal.assert_called_once_with(signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) == previous


def test_unexpected_exit_cannot_confirm_cleanup(tmp_path, monkeypatch):
    process = Mock(pid=123)
    process.wait.return_value = -harness.signal.SIGKILL
    monkeypatch.setattr(harness, "cleanup_recorded_experiments", Mock(return_value=True))
    assert harness._stop_cli(process, tmp_path) is False


@pytest.mark.parametrize("stage", ["image", "artifact"])
def test_interrupt_outside_cli_persists_abort(tmp_path, settings, cases, monkeypatch, stage):
    private = setup_run(settings, tmp_path)
    calls = []
    normal = fake_executor(cases["R01"], calls)
    monkeypatch.setattr(harness, "execute_cli", normal)
    inspections = []
    def inspect(_):
        inspections.append(1)
        if stage == "image" and len(inspections) == 3:
            raise KeyboardInterrupt
        return identity()
    monkeypatch.setattr(harness, "inspect_image", inspect)
    classify = harness.classify_invocation
    def classify_or_interrupt(case, config, work, invocation):
        if stage == "artifact" and config == "B":
            raise KeyboardInterrupt
        return classify(case, config, work, invocation)
    monkeypatch.setattr(harness, "classify_invocation", classify_or_interrupt)
    with pytest.raises(KeyboardInterrupt):
        harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    state = json.loads((settings.output_dir / "run_state.json").read_text())
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert state["status"] == "safety_aborted" and not state["orchestration_complete"]
    assert [(r["configuration"], r["benchmark_status"]) for r in rows] == [("A", "complete")]
    assert len(calls) == (1 if stage == "image" else 2)


def test_partial_measurement_write_rolls_back(tmp_path):
    path = tmp_path / "measurements.jsonl"
    with path.open("w+") as stream:
        harness.append_measurement(stream, {"configuration": "A"})
        class PartialWrite:
            def __getattr__(self, name):
                return getattr(stream, name)
            def write(self, data):
                stream.write(data[:5])
                raise KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            harness.append_measurement(PartialWrite(), {"configuration": "B"})
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"configuration": "A"}]


def test_signal_during_measurement_commit_leaves_one_complete_record(tmp_path):
    import signal
    path = tmp_path / "measurements.jsonl"
    previous = signal.getsignal(signal.SIGINT)
    with path.open("w+") as stream:
        class InterruptedWrite:
            def __getattr__(self, name):
                return getattr(stream, name)
            def write(self, data):
                signal.raise_signal(signal.SIGINT)
                return stream.write(data)
        with pytest.raises(KeyboardInterrupt):
            harness.append_measurement(InterruptedWrite(), {"configuration": "A"})
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"configuration": "A"}]
    assert signal.getsignal(signal.SIGINT) == previous


def test_interrupt_during_persistence_preserves_prior_identity(tmp_path, settings, cases, monkeypatch):
    private = setup_run(settings, tmp_path)
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    monkeypatch.setattr(harness, "execute_cli", fake_executor(cases["R01"], []))
    append = harness.append_measurement
    def interrupt_second(stream, record):
        if record["configuration"] == "B":
            class PartialWrite:
                def __getattr__(self, name):
                    return getattr(stream, name)
                def write(self, data):
                    stream.write(data[:10])
                    raise KeyboardInterrupt
            return append(PartialWrite(), record)
        return append(stream, record)
    monkeypatch.setattr(harness, "append_measurement", interrupt_second)
    with pytest.raises(KeyboardInterrupt):
        harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    rows = [json.loads(line) for line in (settings.output_dir / "measurements.jsonl").read_text().splitlines()]
    assert [(r["case_id"], r["repetition"], r["configuration"]) for r in rows] == [("R01", 1, "A")]
    state = json.loads((settings.output_dir / "run_state.json").read_text())
    assert state["status"] == "safety_aborted" and not state["orchestration_complete"]


def test_first_interrupt_during_timeout_cleanup_is_not_swallowed(tmp_path, monkeypatch):
    import signal
    process = Mock(pid=123)
    def wait(timeout):
        if timeout == 1:
            raise subprocess.TimeoutExpired("cli", timeout)
        signal.raise_signal(signal.SIGINT)
        return 0
    process.wait.side_effect = wait
    monkeypatch.setattr(harness.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(harness, "cleanup_recorded_experiments", Mock(return_value=True))
    previous = signal.getsignal(signal.SIGINT)
    with pytest.raises(harness.BenchmarkInterrupted):
        harness.execute_cli(["cli"], tmp_path, 1)
    assert signal.getsignal(signal.SIGINT) == previous


def test_interrupt_during_failed_cli_spawn_aborts_run(tmp_path, settings, cases, monkeypatch):
    import signal
    private = setup_run(settings, tmp_path)
    previous = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(harness, "inspect_image", lambda _: identity())
    spawn = Mock()
    def fail_spawn(*args, **kwargs):
        spawn(*args, **kwargs)
        signal.raise_signal(signal.SIGINT)
        raise OSError("spawn failed")
    monkeypatch.setattr(harness.subprocess, "Popen", fail_spawn)
    with pytest.raises(harness.BenchmarkInterrupted) as caught:
        harness.run_benchmark(settings, (cases["R01"],), metadata(), private)
    assert isinstance(caught.value.__cause__, KeyboardInterrupt)
    assert isinstance(caught.value.__cause__.__cause__, OSError)
    assert spawn.call_count == 1
    state = json.loads((settings.output_dir / "run_state.json").read_text())
    assert state["status"] == "safety_aborted" and not state["orchestration_complete"]
    assert (settings.output_dir / "measurements.jsonl").read_text() == ""
    assert signal.getsignal(signal.SIGINT) == previous
