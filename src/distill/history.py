"""Physical history records with exact LF/CRLF preservation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class HistoryFormatError(ValueError):
    """The input cannot safely be represented as LF-delimited records."""


@dataclass(frozen=True)
class HistoryRecord:
    """One physical record, including its exact original line ending."""

    index: int
    text: str
    content: str
    is_blank: bool


def read_history_text(path: Path) -> str:
    """Read strict UTF-8 without translating line endings."""
    with path.open("r", encoding="utf-8", newline="") as history_file:
        return history_file.read()


def validate_history_newlines(history: str) -> None:
    """Reject carriage returns except as part of CRLF."""
    if "\r" in history.replace("\r\n", ""):
        raise HistoryFormatError(
            "History contains a bare carriage return; use LF or CRLF line endings."
        )


def parse_history_records(history: str) -> tuple[HistoryRecord, ...]:
    """Split only on LF, preserving endings and treating space/tab as blank."""
    validate_history_newlines(history)
    records: list[HistoryRecord] = []
    start = 0
    while start < len(history):
        newline = history.find("\n", start)
        end = len(history) if newline == -1 else newline + 1
        text = history[start:end]
        content = text[:-2] if text.endswith("\r\n") else text[:-1] if text.endswith("\n") else text
        records.append(HistoryRecord(len(records), text, content, not content.strip(" \t")))
        start = end
    return tuple(records)
