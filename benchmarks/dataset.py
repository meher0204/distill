"""Load and validate benchmark fixtures without executing their contents."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from distill.history import HistoryFormatError, parse_history_records

DEFAULT_DATASET = Path(__file__).with_name("cases.json")
CATEGORIES = frozenset({
    "redundant_commands", "filesystem_dependencies", "environment_variables",
    "working_directory", "mixed_shell_state", "already_minimal",
    "empty_solution", "infrastructure_timeout",
})
STATUSES = frozenset({"complete_1_minimal", "baseline_timeout"})
FIELDS = frozenset({
    "id", "category", "purpose", "history", "oracle", "expected_status",
    "expected_retained_lines", "timeout_seconds",
})


class DatasetError(ValueError):
    """A benchmark dataset is malformed."""


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    category: str
    purpose: str
    history: tuple[str, ...]
    oracle: str
    expected_status: str
    expected_retained_lines: tuple[int, ...] | None
    timeout_seconds: int

    def materialize_history(self) -> str:
        """Render physical LF records in their original order."""
        return "\n".join(self.history) + "\n"


def _validate_case(value: object, position: int) -> BenchmarkCase:
    label = f"Case {position}"
    if not isinstance(value, dict):
        raise DatasetError(f"{label}: expected an object.")
    missing = FIELDS - value.keys()
    if missing:
        raise DatasetError(f"{label}: missing fields: {', '.join(sorted(missing))}.")
    extra = value.keys() - FIELDS
    if extra:
        raise DatasetError(f"{label}: unknown fields: {', '.join(sorted(extra))}.")

    for field in ("id", "category", "purpose", "oracle", "expected_status"):
        if not isinstance(value[field], str) or not value[field].strip():
            raise DatasetError(f"{label}: {field} must be a nonempty string.")
    if not re.fullmatch(r"[A-Z][0-9]{2}", value["id"]):
        raise DatasetError(f"{label}: id must have one uppercase letter and two digits.")
    label = value["id"]
    category = value["category"]
    status = value["expected_status"]
    if category not in CATEGORIES:
        raise DatasetError(f"{label}: unrecognized category {category!r}.")
    if status not in STATUSES:
        raise DatasetError(f"{label}: unrecognized expected_status {status!r}.")

    timeout = value["timeout_seconds"]
    if type(timeout) is not int or timeout <= 0:
        raise DatasetError(f"{label}: timeout_seconds must be a positive integer.")

    history = value["history"]
    if not isinstance(history, list) or not history:
        raise DatasetError(f"{label}: history must be a nonempty list of records.")
    for line, record in enumerate(history, 1):
        if not isinstance(record, str) or "\n" in record or "\r" in record:
            raise DatasetError(f"{label}: history line {line} must be a string without LF or CR.")
    try:
        records = parse_history_records("\n".join(history) + "\n")
    except HistoryFormatError as error:
        raise DatasetError(f"{label}: invalid history: {error}") from error
    if not any(not record.is_blank for record in records):
        raise DatasetError(f"{label}: history must contain a nonblank command.")

    retained = value["expected_retained_lines"]
    if retained is not None:
        if not isinstance(retained, list):
            raise DatasetError(f"{label}: expected_retained_lines must be a list or null.")
        valid = {record.index + 1 for record in records if not record.is_blank}
        if any(type(index) is not int or index not in valid for index in retained):
            raise DatasetError(f"{label}: retained lines must refer to nonblank physical lines.")
        if len(retained) != len(set(retained)):
            raise DatasetError(f"{label}: retained lines must be unique.")

    if category == "infrastructure_timeout" or status == "baseline_timeout":
        if category != "infrastructure_timeout" or status != "baseline_timeout" or retained is not None:
            raise DatasetError(f"{label}: timeout cases require baseline_timeout and null retained lines.")
        if "bench_oracle_started" not in value["oracle"]:
            raise DatasetError(f"{label}: timeout oracle must include the bench_oracle_started marker.")
    elif category == "empty_solution":
        if retained != []:
            raise DatasetError(f"{label}: an empty solution requires an empty retained-line list.")
    elif retained == []:
        raise DatasetError(f"{label}: an empty retained-line list requires the empty_solution category.")

    return BenchmarkCase(
        id=value["id"], category=category, purpose=value["purpose"],
        history=tuple(history), oracle=value["oracle"], expected_status=status,
        expected_retained_lines=tuple(retained) if retained is not None else None,
        timeout_seconds=timeout,
    )


def load_dataset(path: Path = DEFAULT_DATASET) -> tuple[BenchmarkCase, ...]:
    """Read a JSON array of cases and validate it without running commands."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DatasetError(f"Could not read benchmark dataset {path}: {error}") from error
    if not isinstance(data, list) or not data:
        raise DatasetError("Dataset must be a nonempty JSON array of cases.")
    cases = []
    seen = set()
    for position, value in enumerate(data, 1):
        case = _validate_case(value, position)
        if case.id in seen:
            raise DatasetError(f"Duplicate case identifier: {case.id}.")
        seen.add(case.id)
        cases.append(case)
    return tuple(cases)
