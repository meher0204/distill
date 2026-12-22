from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from distill.minimize import (
    CandidateOutcome,
    DiagnosticOutcome,
    DiagnosticPhase,
    HistoryFormatError,
    MinimizationStatus,
    UnsupportedHistoryError,
    _build_reduction_units,
    classify_candidate,
    ddmin,
    parse_history_records,
    preflight_history,
    reconstruct_history,
)
from distill.replay import ReplayResult


class HistoryRecordTests(unittest.TestCase):
    def test_parsing_and_reconstruction_preserve_blank_lines_whitespace_and_endings(self) -> None:
        history = "  first command  \r\n\r\n \t\nsecond\u2028record\nlast"
        records = parse_history_records(history)
        self.assertEqual(len(records), 5)
        self.assertEqual(
            [record.is_blank for record in records],
            [False, True, True, False, False],
        )
        reconstructed = reconstruct_history(records, {0, 3})
        self.assertEqual(
            reconstructed,
            "  first command  \r\n\r\n \t\nsecond\u2028record\n",
        )

    def test_retained_no_final_newline_record_keeps_it(self) -> None:
        history = "one\r\ntwo"
        records = parse_history_records(history)
        self.assertEqual(reconstruct_history(records, {1}), "two")

    def test_unicode_line_separator_is_not_a_physical_record_boundary(self) -> None:
        history = "printf first\vprintf second\n"
        records = parse_history_records(history)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].content, "printf first\vprintf second")

    def test_bare_carriage_return_is_rejected_without_normalization(self) -> None:
        with self.assertRaises(HistoryFormatError):
            parse_history_records("first\rsecond\n")

    def test_reconstruction_rejects_blank_or_unknown_record_indices(self) -> None:
        records = parse_history_records("\ncommand\n")
        with self.assertRaises(ValueError):
            reconstruct_history(records, {0})


class MultilinePreflightTests(unittest.TestCase):
    def assert_unsupported(self, history: str) -> None:
        with self.assertRaises(UnsupportedHistoryError):
            preflight_history(parse_history_records(history))

    def test_rejects_backslash_continuation(self) -> None:
        history = "printf value " + "\\" + "\nnext\n"
        self.assert_unsupported(history)

    def test_rejects_heredoc_and_here_string_operators(self) -> None:
        self.assert_unsupported("cat <<EOF\nbody\nEOF\n")
        self.assert_unsupported("cat <<<value\n")

    def test_rejects_multiline_quote_and_command_substitution(self) -> None:
        self.assert_unsupported("printf '%s\nvalue'\n")
        self.assert_unsupported('printf "$(echo\nvalue)"\n')
        self.assert_unsupported("printf $(echo\nvalue)\n")

    def test_rejects_multiline_control_and_pipeline_records(self) -> None:
        self.assert_unsupported("if test -f file; then\necho yes\nfi\n")
        self.assert_unsupported("printf value |\ncat\n")
        self.assert_unsupported("{\nprintf yes\n}\n")

    def test_accepts_complete_single_line_commands_and_blank_lines(self) -> None:
        records = parse_history_records("\nif true; then printf yes; fi\ncat <<'EOF'\n")
        # The here-document line is rejected even when complete text follows;
        # it spans physical records and cannot be safely partitioned.
        with self.assertRaises(UnsupportedHistoryError):
            preflight_history(records)
        preflight_history(parse_history_records("\nif true; then printf yes; fi\nprintf done\n"))


class CandidateClassificationTests(unittest.TestCase):
    def result(self, **overrides) -> ReplayResult:
        values = {
            "passed": False,
            "exit_code": 1,
            "timed_out": False,
            "log_path": Path("run.log"),
            "duration_seconds": 1.0,
            "cleanup_succeeded": True,
            "verified": True,
            "error": "Verification command failed with exit code 1.",
        }
        values.update(overrides)
        return ReplayResult(**values)

    def test_timed_out_result_cannot_be_classified_as_pass(self) -> None:
        result = self.result(
            passed=True,
            exit_code=0,
            timed_out=True,
            cleanup_succeeded=True,
            verified=True,
            error=None,
        )
        self.assertEqual(classify_candidate(result), CandidateOutcome.INCOMPLETE)

    def test_output_limited_result_cannot_be_classified_as_pass(self) -> None:
        result = self.result(
            passed=True,
            exit_code=0,
            output_limited=True,
            cleanup_succeeded=True,
            verified=True,
            error=None,
        )
        self.assertEqual(classify_candidate(result), CandidateOutcome.INCOMPLETE)

    def test_verified_clean_oracle_outcomes_are_classified(self) -> None:
        self.assertEqual(
            classify_candidate(self.result(passed=True, exit_code=0, error=None)),
            CandidateOutcome.PASS,
        )
        self.assertEqual(classify_candidate(self.result()), CandidateOutcome.ORACLE_FAIL)
        self.assertEqual(
            classify_candidate(
                self.result(
                    cache_hit=True,
                    error="Cached verified oracle failure with exit code 1.",
                )
            ),
            CandidateOutcome.ORACLE_FAIL,
        )

    def test_infrastructure_and_uncertain_cleanup_are_not_oracle_failures(self) -> None:
        for result in (
            self.result(verified=False, error="Docker could not start"),
            self.result(timed_out=True, verified=False, error="Experiment timed out"),
            self.result(output_limited=True, verified=False, error="Output limit"),
            self.result(cleanup_succeeded=False, error="Verification failed; cleanup failed"),
            self.result(verified=True, error="Verification result was not recorded"),
        ):
            with self.subTest(result=result):
                self.assertEqual(classify_candidate(result), CandidateOutcome.INCOMPLETE)


def replay_result(
    *,
    passed: bool,
    cache_hit: bool = False,
    timed_out: bool = False,
    output_limited: bool = False,
    verified: bool = True,
    cleanup_succeeded: bool = True,
) -> ReplayResult:
    exit_code = 0 if passed else 1
    error = None if passed else f"Verification command failed with exit code {exit_code}."
    if cache_hit and not passed:
        error = f"Cached verified oracle failure with exit code {exit_code}."
    return ReplayResult(
        passed=passed,
        exit_code=exit_code,
        timed_out=timed_out,
        log_path=Path("candidate.log"),
        duration_seconds=0.1,
        output_limited=output_limited,
        cleanup_succeeded=cleanup_succeeded,
        error=error,
        verified=verified,
        cache_hit=cache_hit,
    )


class DdminTests(unittest.TestCase):
    def run_reduction(self, history: str, passes, *, limit: int = 100):
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(passed=passes(candidate))

        result = ddmin(
            history,
            replay_result(passed=True),
            test_candidate,
            max_experiments=limit,
        )
        return result, tested

    def test_reduces_a_sequence_with_redundant_commands(self) -> None:
        result, _ = self.run_reduction(
            "noise one\nneeded\nnoise two\n",
            lambda candidate: "needed\n" in candidate,
        )
        self.assertEqual(result.status, MinimizationStatus.COMPLETE)
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, "needed\n")
        self.assertEqual(result.original_command_count, 3)
        self.assertEqual(result.reduced_command_count, 1)

    def test_keeps_a_sequence_that_is_already_one_minimal(self) -> None:
        history = "first\nsecond\n"
        result, tested = self.run_reduction(
            history,
            lambda candidate: candidate == history,
        )
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, history)
        self.assertTrue(all(candidate != history for candidate in tested))

    def test_explicitly_tests_and_accepts_zero_command_candidate(self) -> None:
        result, tested = self.run_reduction(
            "redundant one\nredundant two\n",
            lambda candidate: candidate == "",
        )
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, "")
        self.assertEqual(tested[0], "")
        self.assertEqual(result.reduced_command_count, 0)

    def test_retains_dependent_setup_and_use_commands(self) -> None:
        history = "setup\nunrelated\nuse\n"

        def passes(candidate: str) -> bool:
            commands = candidate.split("\n")
            return "setup" in commands and "use" in commands

        result, _ = self.run_reduction(history, passes)
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, "setup\nuse\n")

    def test_shell_state_group_is_removed_as_a_unit_during_main_reduction(self) -> None:
        history = "cd project\npython build.py\nnoise\n"
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(
                passed="cd project\n" in candidate and "python build.py\n" in candidate
            )

        result = ddmin(history, replay_result(passed=True), test_candidate, max_experiments=20)
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, "cd project\npython build.py\n")
        self.assertIn("noise\n", tested)
        self.assertNotIn("cd project\nnoise\n", tested)
        self.assertNotIn("python build.py\nnoise\n", tested)
        group_rejection = next(
            event
            for event in result.diagnostics
            if event.phase is DiagnosticPhase.GROUP_COMPLEMENT
            and event.proposed_removal_line_numbers == (1, 2)
        )
        self.assertEqual(group_rejection.outcome, DiagnosticOutcome.VERIFIED_ORACLE_FAILURE)
        self.assertEqual(group_rejection.dependency_groups[0].line_numbers, (1, 2))
        self.assertIn(
            "relative path or working-directory use",
            group_rejection.dependency_groups[0].reasons,
        )
        accepted_noise_removal = next(
            event for event in result.diagnostics if event.proposed_removal_line_numbers == (3,)
        )
        self.assertEqual(accepted_noise_removal.outcome, DiagnosticOutcome.VERIFIED_PASS)

    def test_diagnostics_preserve_physical_lines_for_blank_crlf_and_dependency_reasons(self) -> None:
        result, _ = self.run_reduction(
            "cd project\r\n\r\npython build.py\r\nnoise\r\n",
            lambda candidate: "cd project\r\n" in candidate
            and "python build.py\r\n" in candidate,
        )
        first = result.diagnostics[0]
        self.assertEqual(first.phase, DiagnosticPhase.EMPTY_CANDIDATE)
        self.assertEqual(first.proposed_removal_line_numbers, (1, 3, 4))
        self.assertEqual(first.outcome, DiagnosticOutcome.VERIFIED_ORACLE_FAILURE)
        self.assertEqual(first.dependency_groups[0].line_numbers, (1, 3))

    def test_duplicate_text_on_different_lines_keeps_distinct_diagnostic_line_numbers(self) -> None:
        result, _ = self.run_reduction(
            "repeat\n\nrepeat\r\n",
            lambda candidate: candidate.count("repeat") == 2,
        )
        attempted_removals = {
            event.proposed_removal_line_numbers[0]
            for event in result.diagnostics
            if event.phase is DiagnosticPhase.FINAL_INDIVIDUAL_DELETION
        }
        self.assertEqual(attempted_removals, {1, 3})
        self.assertEqual(result.history, "repeat\n\nrepeat\r\n")

    def test_independent_records_remain_individually_reducible(self) -> None:
        result, tested = self.run_reduction(
            "alpha\nbeta\n",
            lambda candidate: candidate == "alpha\n",
        )
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, "alpha\n")
        self.assertIn("alpha\n", tested)

    def test_overlapping_dependency_groups_merge_into_one_reduction_unit(self) -> None:
        units = _build_reduction_units(
            [0, 1, 2, 3],
            ((0, 1), (1, 2)),
        )
        self.assertEqual(units, ((0, 1, 2), (3,)))

        synthetic_analysis = SimpleNamespace(
            groups=(
                SimpleNamespace(record_indices=(0, 1), reasons=("first edge",)),
                SimpleNamespace(record_indices=(1, 2), reasons=("second edge",)),
            )
        )
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(passed=all(f"{letter}\n" in candidate for letter in "ABC"))

        with patch("distill.minimize.analyze_shell_state", return_value=synthetic_analysis):
            result = ddmin(
                "A\nB\nC\nindependent\n",
                replay_result(passed=True),
                test_candidate,
                max_experiments=20,
            )
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, "A\nB\nC\n")
        self.assertIn("independent\n", tested)
        self.assertNotIn("A\nB\nindependent\n", tested)
        self.assertNotIn("A\nC\nindependent\n", tested)
        self.assertNotIn("B\nC\nindependent\n", tested)

    def test_grouped_reduction_preserves_blank_records_and_exact_line_endings(self) -> None:
        history = "cd project\r\n\r\npython build.py\r\nnoise\r\n"
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(
                passed="cd project\r\n" in candidate and "python build.py\r\n" in candidate
            )

        result = ddmin(history, replay_result(passed=True), test_candidate, max_experiments=20)
        self.assertEqual(result.history, "cd project\r\n\r\npython build.py\r\n")
        self.assertTrue(any(candidate.startswith("\r\n") for candidate in tested))
        self.assertTrue(all("\\n" not in candidate.replace("\r\n", "") for candidate in tested))

    def test_final_record_sweep_can_split_a_dependency_group_when_safe(self) -> None:
        history = 'export MODE=value\necho "$MODE"\nother\n'
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(passed='echo "$MODE"\n' in candidate)

        result = ddmin(history, replay_result(passed=True), test_candidate, max_experiments=20)
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, 'echo "$MODE"\n')
        self.assertIn('export MODE=value\necho "$MODE"\n', tested)
        self.assertIn('echo "$MODE"\n', tested)

    def test_experiment_limit_during_group_reduction_stays_incomplete(self) -> None:
        history = "cd project\npython build.py\nnoise\n"
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(passed="cd project\n" in candidate and "python build.py\n" in candidate)

        result = ddmin(history, replay_result(passed=True), test_candidate, max_experiments=1)
        self.assertEqual(result.status, MinimizationStatus.EXPERIMENT_LIMIT)
        self.assertFalse(result.is_1_minimal)
        self.assertIsNone(result.history)
        self.assertEqual(result.candidate_experiments, len(tested))

    def test_experiment_limit_during_final_record_sweep_stays_incomplete(self) -> None:
        history = "cd project\npython build.py\nnoise\n"
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(passed="cd project\n" in candidate and "python build.py\n" in candidate)

        result = ddmin(history, replay_result(passed=True), test_candidate, max_experiments=3)
        self.assertEqual(result.status, MinimizationStatus.EXPERIMENT_LIMIT)
        self.assertFalse(result.is_1_minimal)
        self.assertIsNone(result.history)
        self.assertEqual(result.candidate_experiments, len(tested))
        self.assertEqual(len(tested), 3)

    def test_cache_hit_candidate_callback_counts_toward_experiment_limit(self) -> None:
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(passed=False, cache_hit=True)

        result = ddmin(
            "command\n",
            replay_result(passed=True),
            test_candidate,
            max_experiments=1,
        )
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.candidate_experiments, 1)
        self.assertEqual(result.cache_hits, 1)
        self.assertEqual(tested, [""])
        self.assertEqual(result.verified_oracle_failures, 1)
        self.assertEqual(result.memo_reuses, 1)
        self.assertEqual(result.candidate_experiments, 1)
        self.assertEqual(sum(event.memo_reused for event in result.diagnostics), 1)
        self.assertEqual(sum(event.cache_hit for event in result.diagnostics), 1)

    def test_duplicate_commands_remain_distinct_indexed_records(self) -> None:
        history = "repeat\nrepeat\n"
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(passed=candidate.count("repeat\n") == 2)

        result = ddmin(
            history,
            replay_result(passed=True),
            test_candidate,
            max_experiments=100,
        )
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, history)
        self.assertEqual(result.original_command_count, 2)
        self.assertEqual(result.reduced_command_count, 2)
        self.assertEqual(tested.count("repeat\n"), 1)

    def test_reduction_preserves_the_original_order_of_retained_commands(self) -> None:
        history = "start\nremove me\nfinish\n"

        def passes(candidate: str) -> bool:
            commands = candidate.split("\n")
            return "start" in commands and "finish" in commands and commands.index("start") < commands.index("finish")

        result, _ = self.run_reduction(history, passes)
        self.assertEqual(result.history, "start\nfinish\n")

    def test_original_oracle_failure_stops_before_candidate_tests(self) -> None:
        tested: list[str] = []
        result = ddmin(
            "command\n",
            replay_result(passed=False),
            lambda candidate: tested.append(candidate) or replay_result(passed=True),
            max_experiments=10,
        )
        self.assertEqual(result.status, MinimizationStatus.ORIGINAL_FAILED)
        self.assertFalse(result.is_1_minimal)
        self.assertIsNone(result.history)
        self.assertEqual(tested, [])

    def test_verified_oracle_failure_is_a_normal_negative_candidate(self) -> None:
        history = "keep\nremove\n"
        result, _ = self.run_reduction(history, lambda candidate: candidate == history)
        self.assertEqual(result.status, MinimizationStatus.COMPLETE)
        self.assertEqual(result.history, history)
        self.assertGreater(result.candidate_experiments, 0)

    def test_incomplete_candidate_aborts_without_minimality_or_history(self) -> None:
        tested: list[str] = []

        def incomplete(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(
                passed=True,
                output_limited=True,
                verified=True,
                cleanup_succeeded=True,
            )

        result = ddmin(
            "command\n",
            replay_result(passed=True),
            incomplete,
            max_experiments=10,
        )
        self.assertEqual(result.status, MinimizationStatus.INCOMPLETE)
        self.assertFalse(result.is_1_minimal)
        self.assertIsNone(result.history)
        self.assertEqual(len(tested), 1)
        self.assertEqual(result.inconclusive_outcomes, 1)
        self.assertEqual(result.diagnostics[0].outcome, DiagnosticOutcome.INCONCLUSIVE)

    def test_experiment_limit_before_first_candidate_is_incomplete(self) -> None:
        tested: list[str] = []
        result = ddmin(
            "command\n",
            replay_result(passed=True),
            lambda candidate: tested.append(candidate) or replay_result(passed=False),
            max_experiments=0,
        )
        self.assertEqual(result.status, MinimizationStatus.EXPERIMENT_LIMIT)
        self.assertFalse(result.is_1_minimal)
        self.assertIsNone(result.history)
        self.assertEqual(result.candidate_experiments, 0)
        self.assertEqual(tested, [])
        self.assertEqual(result.diagnostics, ())

    def test_experiment_limit_counts_only_distinct_candidate_callback_invocations(self) -> None:
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(passed=candidate == "one\ntwo\n")

        result = ddmin(
            "one\ntwo\n",
            replay_result(passed=True),
            test_candidate,
            max_experiments=3,
        )
        self.assertEqual(result.status, MinimizationStatus.COMPLETE)
        self.assertEqual(result.candidate_experiments, 3)
        self.assertEqual(tested, ["", "two\n", "one\n"])
        callback_events = tuple(
            event for event in result.diagnostics if not event.memo_reused
        )
        self.assertEqual(
            tuple(event.phase for event in callback_events),
            (
                DiagnosticPhase.EMPTY_CANDIDATE,
                DiagnosticPhase.GROUP_COMPLEMENT,
                DiagnosticPhase.GROUP_COMPLEMENT,
            ),
        )
        self.assertEqual(result.verified_oracle_failures, 3)
        self.assertEqual(result.verified_passes, 0)
        self.assertEqual(result.inconclusive_outcomes, 0)

    def test_empty_candidate_is_evaluated_once_and_one_command_is_minimal_with_limit_one(self) -> None:
        tested: list[str] = []

        def test_candidate(candidate: str) -> ReplayResult:
            tested.append(candidate)
            return replay_result(passed=candidate == "command\n")

        result = ddmin(
            "command\n",
            replay_result(passed=True),
            test_candidate,
            max_experiments=1,
        )
        self.assertEqual(result.status, MinimizationStatus.COMPLETE)
        self.assertTrue(result.is_1_minimal)
        self.assertEqual(result.history, "command\n")
        self.assertEqual(result.candidate_experiments, 1)
        self.assertEqual(tested, [""])
        self.assertEqual(result.memo_reuses, 1)
        self.assertEqual(
            tuple(event.memo_reused for event in result.diagnostics), (False, True)
        )
        self.assertEqual(
            tuple(event.phase for event in result.diagnostics),
            (DiagnosticPhase.EMPTY_CANDIDATE, DiagnosticPhase.FINAL_INDIVIDUAL_DELETION),
        )
        self.assertEqual(result.verified_oracle_failures, 1)

    def test_rejects_a_cached_result_as_the_original_fresh_baseline(self) -> None:
        tested: list[str] = []
        result = ddmin(
            "command\n",
            replay_result(passed=True, cache_hit=True),
            lambda candidate: tested.append(candidate) or replay_result(passed=True),
            max_experiments=10,
        )
        self.assertEqual(result.status, MinimizationStatus.INCOMPLETE)
        self.assertEqual(tested, [])


if __name__ == "__main__":
    unittest.main()
