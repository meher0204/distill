from __future__ import annotations

import json
from collections import Counter

import pytest

from benchmarks.dataset import DatasetError, load_dataset
from distill.history import parse_history_records


def example():
    return {
        "id": "R01",
        "category": "redundant_commands",
        "purpose": "Check a fixture.",
        "history": ["first", "", "second"],
        "oracle": "true",
        "expected_status": "complete_1_minimal",
        "expected_retained_lines": [1, 3],
        "timeout_seconds": 60,
    }


def write_dataset(tmp_path, data):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_actual_dataset_ids_and_categories():
    cases = load_dataset()
    assert [case.id for case in cases] == [
        "R01", "R02", "R03", "F01", "F02", "F03", "E01", "E02",
        "D01", "D02", "M01", "M02", "A01", "Z01", "I01",
    ]
    assert Counter(case.category for case in cases) == {
        "redundant_commands": 3, "filesystem_dependencies": 3,
        "environment_variables": 2, "working_directory": 2,
        "mixed_shell_state": 2, "already_minimal": 1,
        "empty_solution": 1, "infrastructure_timeout": 1,
    }


@pytest.mark.parametrize("case_id", ["R03", "F02", "F03", "E01", "D02", "M01"])
def test_expanded_fixture_command_counts(case_id):
    case = next(case for case in load_dataset() if case.id == case_id)
    count = sum(not record.is_blank for record in parse_history_records(case.materialize_history()))
    assert 15 <= count <= 30


def test_duplicate_identifiers_are_rejected(tmp_path):
    with pytest.raises(DatasetError, match="Duplicate case identifier: R01"):
        load_dataset(write_dataset(tmp_path, [example(), example()]))


@pytest.mark.parametrize("field", list(example()))
def test_missing_required_fields_are_rejected(tmp_path, field):
    case = example()
    del case[field]
    with pytest.raises(DatasetError, match=field):
        load_dataset(write_dataset(tmp_path, [case]))


@pytest.mark.parametrize(("field", "value"), [
    ("id", 1), ("category", []), ("purpose", None), ("oracle", 42),
    ("expected_status", False), ("history", "true"), ("history", [1]),
    ("expected_retained_lines", "1"), ("timeout_seconds", "60"),
    ("purpose", "  "), ("oracle", ""), ("history", []), ("history", [" ", "\t"]),
    ("category", "unknown"), ("expected_status", "unknown"),
    ("timeout_seconds", 0), ("timeout_seconds", -1), ("timeout_seconds", True),
    ("timeout_seconds", 1.5), ("history", ["one\ntwo"]),
    ("history", ["one\rtwo"]), ("history", ["one\r\ntwo"]),
    ("expected_retained_lines", [0]), ("expected_retained_lines", [4]),
    ("expected_retained_lines", [2]), ("expected_retained_lines", [True]),
    ("expected_retained_lines", [1, 1]), ("expected_retained_lines", []),
])
def test_invalid_metadata_is_rejected(tmp_path, field, value):
    case = example()
    case[field] = value
    with pytest.raises(DatasetError):
        load_dataset(write_dataset(tmp_path, [case]))


@pytest.mark.parametrize("data", [None, {}, [], ["not an object"]])
def test_invalid_dataset_structure(tmp_path, data):
    with pytest.raises(DatasetError):
        load_dataset(write_dataset(tmp_path, data))


def test_invalid_json(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("[", encoding="utf-8")
    with pytest.raises(DatasetError, match="Could not read"):
        load_dataset(path)


def test_empty_solution_metadata(tmp_path):
    case = example()
    case.update(id="Z01", category="empty_solution", expected_retained_lines=[])
    assert load_dataset(write_dataset(tmp_path, [case]))[0].expected_retained_lines == ()
    for invalid in (None, [1]):
        case["expected_retained_lines"] = invalid
        with pytest.raises(DatasetError, match="empty solution"):
            load_dataset(write_dataset(tmp_path, [case]))


def test_timeout_metadata():
    case = next(case for case in load_dataset() if case.id == "I01")
    assert case.expected_status == "baseline_timeout"
    assert case.expected_retained_lines is None
    assert case.timeout_seconds == 10
    assert "bench_oracle_started" in case.oracle


@pytest.mark.parametrize("changes", [
    {"category": "infrastructure_timeout"},
    {"expected_status": "baseline_timeout"},
    {"category": "infrastructure_timeout", "expected_status": "baseline_timeout",
     "expected_retained_lines": None, "oracle": "true"},
    {"category": "infrastructure_timeout", "expected_status": "baseline_timeout",
     "oracle": "printf bench_oracle_started"},
])
def test_inconsistent_timeout_metadata_is_rejected(tmp_path, changes):
    case = example()
    case.update(changes)
    with pytest.raises(DatasetError):
        load_dataset(write_dataset(tmp_path, [case]))


def test_materialization_preserves_physical_order_and_blanks(tmp_path):
    case = load_dataset(write_dataset(tmp_path, [example()]))[0]
    assert case.materialize_history() == "first\n\nsecond\n"
    assert case.materialize_history() == case.materialize_history()
    records = parse_history_records(case.materialize_history())
    assert [record.content for record in records] == ["first", "", "second"]
    assert case.expected_retained_lines == (1, 3)


def test_validation_does_not_execute_history_or_oracle(tmp_path):
    marker = tmp_path / "must-not-exist"
    case = example()
    case.update(history=[f"touch {marker}"], oracle=f"touch {marker}",
                expected_retained_lines=[1])
    load_dataset(write_dataset(tmp_path, [case]))
    assert not marker.exists()
