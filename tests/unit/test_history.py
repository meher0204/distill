from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from distill.history import HistoryFormatError, parse_history_records, read_history_text
from distill.minimize import reconstruct_history
from distill.replay import read_history


class PhysicalHistoryTests(unittest.TestCase):
    def test_file_reading_preserves_supported_endings_and_final_record(self) -> None:
        for history in ("one\ntwo\n", "one\r\ntwo\r\n", "one\r\n\ntwo\nlast"):
            with self.subTest(history=history), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "history.txt"
                path.write_bytes(history.encode("utf-8"))
                self.assertEqual(read_history_text(path), history)
                self.assertEqual(read_history(path)[0], history)
                self.assertEqual(reconstruct_history(
                    parse_history_records(history),
                    {record.index for record in parse_history_records(history) if not record.is_blank},
                ), history)

    def test_only_lf_separates_records_and_only_space_tab_are_blank(self) -> None:
        history = " \t\r\n\u2028\n\v\nfirst\u0085second\n"
        records = parse_history_records(history)
        self.assertEqual([record.is_blank for record in records], [True, False, False, False])
        self.assertEqual(records[-1].content, "first\u0085second")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.txt"
            path.write_bytes(history.encode("utf-8"))
            self.assertEqual(read_history(path), (history, 3))
        self.assertEqual(reconstruct_history(records, {3}), " \t\r\nfirst\u0085second\n")

    def test_bare_cr_is_rejected_in_all_positions(self) -> None:
        for history in ("one\rtwo\n", "one\r", "\r\r\n"):
            with self.subTest(history=history), self.assertRaises(HistoryFormatError):
                parse_history_records(history)


if __name__ == "__main__":
    unittest.main()
