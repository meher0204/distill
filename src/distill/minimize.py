"""History parsing and shell-state-aware reduction primitives.

The reducer treats each nonblank LF-delimited physical record as one command,
with recognized shell-state dependencies kept together during ddmin. This is
intentionally not a general Bash parser. See ``preflight_history`` for the
unsupported multi-line forms it detects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable

from distill.replay import ReplayResult
from distill.shell_state import analyze_shell_state


class HistoryFormatError(ValueError):
    """The input cannot safely be represented as LF-delimited records."""


class UnsupportedHistoryError(ValueError):
    """The history contains a clearly detected multiline Bash construct."""


@dataclass(frozen=True)
class HistoryRecord:
    """One physical record, including its exact original line ending."""

    index: int
    text: str
    content: str
    is_blank: bool


class CandidateOutcome(Enum):
    PASS = "pass"
    ORACLE_FAIL = "oracle_fail"
    INCOMPLETE = "incomplete"


class MinimizationStatus(Enum):
    COMPLETE = "complete_1_minimal"
    ORIGINAL_FAILED = "original_failed"
    INCOMPLETE = "incomplete"
    EXPERIMENT_LIMIT = "experiment_limit"


@dataclass(frozen=True)
class MinimizationResult:
    status: MinimizationStatus
    original_command_count: int
    reduced_command_count: int | None
    candidate_experiments: int
    cache_hits: int
    history: str | None
    message: str | None = None

    @property
    def is_1_minimal(self) -> bool:
        return self.status is MinimizationStatus.COMPLETE


def parse_history_records(history: str) -> tuple[HistoryRecord, ...]:
    """Split only on LF, retaining each record's text and LF/CRLF ending."""
    records: list[HistoryRecord] = []
    start = 0
    for newline_index, character in enumerate(history):
        if character != "\n":
            continue
        text = history[start : newline_index + 1]
        content = history[start:newline_index]
        if content.endswith("\r"):
            content = content[:-1]
        if "\r" in content:
            raise HistoryFormatError(
                "History contains a bare carriage return; use LF or CRLF line endings."
            )
        records.append(
            HistoryRecord(len(records), text, content, not content.strip())
        )
        start = newline_index + 1

    if start < len(history):
        content = history[start:]
        if "\r" in content:
            raise HistoryFormatError(
                "History contains a bare carriage return; use LF or CRLF line endings."
            )
        records.append(
            HistoryRecord(len(records), content, content, not content.strip())
        )
    return tuple(records)


def reconstruct_history(
    records: Iterable[HistoryRecord], retained_indices: set[int]
) -> str:
    """Keep selected command records and all blank records verbatim and in order."""
    record_tuple = tuple(records)
    valid_indices = {record.index for record in record_tuple if not record.is_blank}
    unknown = retained_indices - valid_indices
    if unknown:
        raise ValueError(f"Unknown or non-command record index(es): {sorted(unknown)}")
    return "".join(
        record.text
        for record in record_tuple
        if record.is_blank or record.index in retained_indices
    )


def _line_content(record: HistoryRecord) -> str:
    """Return content without the preserved LF or CRLF terminator."""
    if record.text.endswith("\r\n"):
        return record.text[:-2]
    if record.text.endswith("\n"):
        return record.text[:-1]
    return record.text


def _has_unquoted_heredoc_operator(line: str) -> bool:
    quote: str | None = None
    escaped = False
    index = 0
    while index < len(line):
        char = line[index]
        if escaped:
            escaped = False
        elif quote == "'":
            if char == "'":
                quote = None
        elif quote == '"':
            if char == "\\":
                escaped = True
            elif char == '"':
                quote = None
        elif char == "\\":
            escaped = True
        elif char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return False
        elif line.startswith("<<", index):
            return True
        index += 1
    return False


def _has_unclosed_quote(line: str) -> bool:
    quote: str | None = None
    escaped = False
    for char in line:
        if escaped:
            escaped = False
        elif quote == "single":
            if char == "'":
                quote = None
        elif quote in {"double", "double_backtick"}:
            if char == "\\":
                escaped = True
            elif quote == "double" and char == '"':
                quote = None
            elif quote == "double" and char == "`":
                quote = "double_backtick"
            elif quote == "double_backtick" and char == "`":
                quote = "double"
        elif quote == "backtick":
            if char == "\\":
                escaped = True
            elif char == "`":
                quote = None
        elif char == "\\":
            escaped = True
        elif char == "'":
            quote = "single"
        elif char == '"':
            quote = "double"
        elif char == "`":
            quote = "backtick"
    return quote is not None


_CONTROL_OPENERS = {
    "if": "fi",
    "for": "done",
    "while": "done",
    "until": "done",
    "select": "done",
    "case": "esac",
}
_CONTROL_CONTINUATIONS = {"then", "elif", "else", "fi", "do", "done", "esac"}
def preflight_history(records: Iterable[HistoryRecord]) -> None:
    """Reject common constructs whose syntax spans physical command records.

    This is a conservative guardrail, not a complete Bash parser. In
    particular, users must still provide one complete command per physical
    line; uncommon multiline forms may not be recognized here.
    """
    for record in records:
        if record.is_blank:
            continue
        line = _line_content(record)
        shown_line = record.index + 1

        # A backslash immediately before the physical newline joins the next
        # line into the same Bash command.
        if record.text.endswith(("\n", "\r\n")):
            end = len(line)
            slash_count = 0
            while end > 0 and line[end - 1] == "\\":
                slash_count += 1
                end -= 1
            if slash_count % 2:
                raise UnsupportedHistoryError(
                    f"Line {shown_line} ends with a Bash line continuation."
                )

        if _has_unquoted_heredoc_operator(line):
            raise UnsupportedHistoryError(
                f"Line {shown_line} contains a here-document or here-string operator."
            )
        if _has_unclosed_quote(line):
            raise UnsupportedHistoryError(
                f"Line {shown_line} has a quote or command substitution continued across lines."
            )

        # These common open substitution forms cannot safely be separated
        # from the following physical record.
        if line.count("$(") > line.count(")") or line.count("${") > line.count("}"):
            raise UnsupportedHistoryError(
                f"Line {shown_line} has an open command or parameter substitution."
            )

        # Catch common block forms where the opener/closer is on another line.
        tokens = line.strip().split()
        if tokens:
            first = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", tokens[0])
            if first:
                word = first.group(1)
                closer = _CONTROL_OPENERS.get(word)
                if closer and not re.search(rf"\b{closer}\b", line):
                    raise UnsupportedHistoryError(
                        f"Line {shown_line} starts a multiline '{word}' construct."
                    )
                if word in _CONTROL_CONTINUATIONS:
                    raise UnsupportedHistoryError(
                        f"Line {shown_line} is a multiline shell-control record."
                    )

        if line.strip() in {"{", "}"} or (line.rstrip().endswith("{") and "}" not in line):
            raise UnsupportedHistoryError(
                f"Line {shown_line} starts or ends a multiline brace group."
            )

        # A pipeline or boolean chain continued at the physical newline is
        # not an independent command record.
        if re.search(r"(?:\|\||&&|\|)\s*$", line):
            raise UnsupportedHistoryError(
                f"Line {shown_line} ends with a continued pipeline or boolean chain."
            )


def classify_candidate(result: ReplayResult) -> CandidateOutcome:
    """Separate verified oracle outcomes from infrastructure/incomplete runs."""
    if result.timed_out or result.output_limited:
        return CandidateOutcome.INCOMPLETE
    if not result.verified or not result.cleanup_succeeded:
        return CandidateOutcome.INCOMPLETE
    if result.passed and result.exit_code == 0 and result.error is None:
        return CandidateOutcome.PASS
    if result.exit_code is not None and result.exit_code != 0:
        ordinary_failure = (
            result.error is not None
            and result.error.startswith("Verification command failed with exit code ")
        )
        cached_failure = (
            result.cache_hit
            and result.error is not None
            and result.error.startswith("Cached verified oracle failure with exit code ")
        )
        if ordinary_failure or cached_failure:
            return CandidateOutcome.ORACLE_FAIL
    return CandidateOutcome.INCOMPLETE


class _ReductionAbort(Exception):
    def __init__(self, status: MinimizationStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


def _partition(items: list[int], granularity: int) -> list[list[int]]:
    """Split ordered indices into contiguous, near-equal partitions."""
    size, remainder = divmod(len(items), granularity)
    partitions: list[list[int]] = []
    start = 0
    for index in range(granularity):
        width = size + (1 if index < remainder else 0)
        partitions.append(items[start : start + width])
        start += width
    return partitions


def _build_reduction_units(
    command_indices: list[int], dependency_groups: Iterable[Iterable[int]]
) -> tuple[tuple[int, ...], ...]:
    """Merge overlapping dependency groups and retain independent records singly."""
    parent = {index: index for index in command_indices}

    def find(index: int) -> int:
        root = parent[index]
        if root != index:
            parent[index] = find(root)
        return parent[index]

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            low, high = sorted((left_root, right_root))
            parent[high] = low

    for group in dependency_groups:
        members = tuple(group)
        if not members:
            continue
        unknown = set(members) - parent.keys()
        if unknown:
            raise ValueError(
                f"Shell-state analyzer returned unknown command index(es): {sorted(unknown)}"
            )
        first = members[0]
        for member in members[1:]:
            union(first, member)

    components: dict[int, list[int]] = {}
    for index in command_indices:
        components.setdefault(find(index), []).append(index)
    return tuple(
        tuple(component)
        for component in sorted(components.values(), key=lambda members: members[0])
    )


def ddmin(
    history: str,
    baseline_result: ReplayResult,
    test_candidate: Callable[[str], ReplayResult],
    *,
    max_experiments: int,
) -> MinimizationResult:
    """Reduce a passing history to a 1-minimal set of physical command records.

    ``baseline_result`` must represent an actual fresh execution of the full
    history. Candidate experiments are performed serially through
    ``test_candidate``. Recognized dependency groups are indivisible during
    the main ddmin phase; the final sweep tests individual retained records.
    The experiment limit applies to candidates, excluding the baseline.
    Incomplete candidates abort; only verified oracle failures count as
    negative tests.
    """
    if max_experiments < 0:
        raise ValueError("max_experiments must be nonnegative")

    records = parse_history_records(history)
    preflight_history(records)
    command_indices = [record.index for record in records if not record.is_blank]
    analysis = analyze_shell_state(records)
    units = _build_reduction_units(
        command_indices,
        (group.record_indices for group in analysis.groups),
    )
    original_count = len(command_indices)

    if baseline_result.cache_hit:
        return MinimizationResult(
            MinimizationStatus.INCOMPLETE,
            original_count,
            None,
            0,
            0,
            None,
            "The original history baseline must be a fresh Docker execution, not a cache hit.",
        )
    baseline_outcome = classify_candidate(baseline_result)
    if baseline_outcome is CandidateOutcome.ORACLE_FAIL:
        return MinimizationResult(
            MinimizationStatus.ORIGINAL_FAILED,
            original_count,
            None,
            0,
            0,
            None,
            "The complete original history did not pass verification.",
        )
    if baseline_outcome is not CandidateOutcome.PASS:
        return MinimizationResult(
            MinimizationStatus.INCOMPLETE,
            original_count,
            None,
            0,
            0,
            None,
            "The complete original history did not produce a verified, clean PASS.",
        )

    candidate_experiments = 0
    cache_hits = 0
    established_outcomes: dict[str, CandidateOutcome] = {}

    def test_indices(indices: list[int]) -> bool:
        nonlocal candidate_experiments, cache_hits
        candidate_history = reconstruct_history(records, set(indices))
        established = established_outcomes.get(candidate_history)
        if established is not None:
            return established is CandidateOutcome.PASS
        if candidate_experiments >= max_experiments:
            raise _ReductionAbort(
                MinimizationStatus.EXPERIMENT_LIMIT,
                f"Candidate experiment limit ({max_experiments}) reached before minimality was established.",
            )
        candidate_experiments += 1
        result = test_candidate(candidate_history)
        if result.cache_hit:
            cache_hits += 1
        outcome = classify_candidate(result)
        if outcome is CandidateOutcome.INCOMPLETE:
            raise _ReductionAbort(
                MinimizationStatus.INCOMPLETE,
                "A candidate experiment was incomplete or had an infrastructure error; reduction stopped.",
            )
        established_outcomes[candidate_history] = outcome
        return outcome is CandidateOutcome.PASS

    current = list(range(len(units)))

    def expand_units(unit_indices: Iterable[int]) -> list[int]:
        return sorted(
            record_index
            for unit_index in unit_indices
            for record_index in units[unit_index]
        )

    def test_units(unit_indices: list[int]) -> bool:
        return test_indices(expand_units(unit_indices))

    granularity = 2
    try:
        # Test the zero-command candidate explicitly, including when there is
        # only one command in the original history.
        if test_units([]):
            current = []
        else:
            while len(current) >= 2:
                granularity = min(granularity, len(current))
                partitions = _partition(current, granularity)
                reduced = False

                # First try each complement, as in classic ddmin.
                for partition in partitions:
                    removed = set(partition)
                    complement = [item for item in current if item not in removed]
                    if test_units(complement):
                        current = complement
                        granularity = max(granularity - 1, 2)
                        reduced = True
                        break
                if reduced:
                    continue

                # If no complement passes, try each partition on its own.
                for partition in partitions:
                    if test_units(partition):
                        current = partition.copy()
                        granularity = max(granularity - 1, 2)
                        reduced = True
                        break
                if reduced:
                    continue

                if granularity == len(current):
                    break
                granularity = min(granularity * 2, len(current))

        # Explicitly establish 1-minimality. Whenever a one-record deletion
        # passes, keep it and restart so earlier records are retested against
        # the changed candidate.
        current_records = expand_units(current)
        while current_records:
            reduced = False
            for position in range(len(current_records)):
                candidate = current_records[:position] + current_records[position + 1 :]
                if test_indices(candidate):
                    current_records = candidate
                    reduced = True
                    break
            if not reduced:
                break
    except _ReductionAbort as abort:
        return MinimizationResult(
            abort.status,
            original_count,
            None,
            candidate_experiments,
            cache_hits,
            None,
            str(abort),
        )

    return MinimizationResult(
        MinimizationStatus.COMPLETE,
        original_count,
        len(current_records),
        candidate_experiments,
        cache_hits,
        reconstruct_history(records, set(current_records)),
    )
