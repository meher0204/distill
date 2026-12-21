from __future__ import annotations

import unittest

from distill.minimize import UnsupportedHistoryError, parse_history_records, preflight_history
from distill.shell_state import StateKind, analyze_shell_state


def analyze(history: str):
    return analyze_shell_state(parse_history_records(history))


class ShellStateRecognitionTests(unittest.TestCase):
    def test_recognizes_common_state_changing_records(self) -> None:
        result = analyze(
            "cd project\n"
            "export BUILD_MODE=production\n"
            "CACHE_DIR=/tmp/cache\n"
            "unset OLD_MODE\n"
            "source .venv/bin/activate\n"
            "deactivate\n"
        )
        self.assertEqual(
            tuple(record.kind for record in result.records),
            (
                StateKind.DIRECTORY_CHANGE,
                StateKind.EXPORT,
                StateKind.VARIABLE_SET,
                StateKind.VARIABLE_UNSET,
                StateKind.VENV_ACTIVATE,
                StateKind.VENV_DEACTIVATE,
            ),
        )

    def test_exported_variable_groups_visible_references_until_reassignment(self) -> None:
        result = analyze(
            "export BUILD_MODE=production\n"
            "python build.py --mode \"$BUILD_MODE\"\n"
            "export BUILD_MODE=debug\n"
            "python test.py --mode ${BUILD_MODE:-default}\n"
        )
        self.assertEqual(
            tuple(group.record_indices for group in result.groups),
            ((0, 1), (2, 3)),
        )
        self.assertIn("variable BUILD_MODE", result.groups[0].reasons)

    def test_single_quotes_do_not_create_visible_variable_references(self) -> None:
        result = analyze("export MODE=production\nprintf '$MODE'\n")
        self.assertEqual(result.groups, ())

    def test_unset_event_groups_with_later_reference(self) -> None:
        result = analyze("MODE=production\nunset MODE\nprintf '%s' \"$MODE\"\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((1, 2),))

    def test_variable_reference_in_comment_does_not_create_a_group(self) -> None:
        result = analyze("export MODE=production\necho done # $MODE\n")
        self.assertEqual(result.groups, ())

    def test_assignment_export_and_reference_are_connected(self) -> None:
        result = analyze("MODE=value\nexport MODE\necho \"$MODE\"\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2),))
        self.assertEqual(result.records[1].kind, StateKind.EXPORT)
        self.assertIn("variable MODE", result.groups[0].reasons)


class DirectoryDependencyTests(unittest.TestCase):
    def test_relative_commands_and_relative_cd_form_a_directory_scope(self) -> None:
        result = analyze(
            "cd my-project\n"
            "python build.py\n"
            "cd src\n"
            "cat module.py\n"
            "cd /tmp\n"
            "python /tmp/check.py\n"
        )
        groups = {group.record_indices for group in result.groups}
        self.assertIn((0, 1, 2, 3), groups)
        # Absolute script paths do not create an unnecessary second group.
        self.assertNotIn((4, 5), groups)

    def test_pushd_and_popd_track_the_recognized_directory_stack(self) -> None:
        result = analyze("pushd project\nmake\npopd\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2),))
        self.assertEqual(result.records[0].kind, StateKind.DIRECTORY_CHANGE)
        self.assertEqual(result.records[2].kind, StateKind.DIRECTORY_CHANGE)

    def test_popd_restoration_retains_the_directory_that_was_pushed(self) -> None:
        result = analyze("cd project\npushd /tmp\npopd\npython build.py\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2, 3),))

    def test_oldpwd_reference_connects_the_directory_change_that_supplied_it(self) -> None:
        result = analyze("cd project\ncd /tmp\nprintf '%s' \"$OLDPWD\"\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2),))

    def test_pwd_reference_tracks_latest_directory_change(self) -> None:
        result = analyze("cd project\nprintf '%s' \"$PWD\"\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1),))

    def test_dynamic_directory_change_is_opaque_but_groups_relative_scope(self) -> None:
        result = analyze('cd "$PROJECT_DIR"\npython build.py\n')
        self.assertEqual(result.opaque_indices, (0,))
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1),))

    def test_dynamic_cd_target_links_current_variable_definition(self) -> None:
        result = analyze(
            "export PROJECT_DIR=old\n"
            "export PROJECT_DIR=project\n"
            'cd "$PROJECT_DIR"\n'
            "python build.py\n"
        )
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((1, 2, 3),))

    def test_dynamic_cd_target_links_unset_variable_event(self) -> None:
        result = analyze(
            "export PROJECT_DIR=project\n"
            "unset PROJECT_DIR\n"
            'cd "$PROJECT_DIR"\n'
            "python build.py\n"
        )
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((1, 2, 3),))

    def test_bare_cd_links_current_home_definition_and_directory_scope(self) -> None:
        result = analyze(
            "export HOME=/old\n"
            "export HOME=/tmp/project\n"
            "cd\n"
            "python build.py\n"
        )
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((1, 2, 3),))

    def test_bare_cd_links_unset_home_event(self) -> None:
        result = analyze("export HOME=/tmp/project\nunset HOME\ncd\npython build.py\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((1, 2, 3),))

    def test_relative_cd_links_current_cdpath_definition(self) -> None:
        result = analyze(
            "export CDPATH=/old\n"
            "export CDPATH=/projects\n"
            "cd project\n"
            "python build.py\n"
        )
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((1, 2, 3),))

    def test_relative_cd_links_unset_cdpath_event(self) -> None:
        result = analyze("export CDPATH=/projects\nunset CDPATH\ncd project\npython build.py\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((1, 2, 3),))

    def test_cd_dash_uses_the_tracked_oldpwd_state(self) -> None:
        result = analyze("cd project\ncd -\nprintf '%s' \"$OLDPWD\"\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2),))

    def test_unsupported_leading_hyphen_cd_operand_is_opaque(self) -> None:
        result = analyze("cd -foo\npython build.py\n")
        self.assertEqual(result.records[0].kind, StateKind.OPAQUE)
        self.assertEqual(result.records[0].reason, "unsupported cd option")
        self.assertEqual(result.groups, ())

    def test_cd_double_dash_allows_a_leading_hyphen_directory_operand(self) -> None:
        result = analyze("cd -- -foo\npython build.py\n")
        self.assertEqual(result.records[0].kind, StateKind.DIRECTORY_CHANGE)
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1),))

    def test_absolute_path_operands_do_not_join_directory_groups(self) -> None:
        result = analyze(
            "cd project\n"
            "cat /tmp/file.txt\n"
            "test -f /tmp/file.txt\n"
            "python /tmp/build.py\n"
        )
        self.assertEqual(result.groups, ())

    def test_find_and_ls_absolute_and_relative_operands(self) -> None:
        for command in ("find", "ls"):
            with self.subTest(command=command, operands="absolute"):
                result = analyze(f"cd project\n{command} /tmp\n")
                self.assertEqual(result.groups, ())
            with self.subTest(command=command, operands="relative"):
                result = analyze(f"cd project\n{command} src\n")
                self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1),))

    def test_find_and_ls_without_operands_still_depend_on_current_directory(self) -> None:
        for command in ("find", "ls"):
            with self.subTest(command=command):
                result = analyze(f"cd project\n{command}\n")
                self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1),))

    def test_unparsed_find_and_ls_options_are_opaque(self) -> None:
        for command in ("find -L .", "ls -l /tmp"):
            with self.subTest(command=command):
                result = analyze(f"cd project\n{command}\npython build.py\n")
                self.assertEqual(result.records[1].kind, StateKind.OPAQUE)
                self.assertEqual(result.groups, ())

    def test_unsupported_directory_stack_forms_are_opaque_without_stack_updates(self) -> None:
        for command in ("pushd +1", "popd +1", "popd -n", "pushd"):
            with self.subTest(command=command):
                result = analyze(f"cd project\n{command}\npython build.py\npopd\n")
                self.assertEqual(result.records[1].kind, StateKind.OPAQUE)
                self.assertIn("unsupported", result.records[1].reason or "")
                self.assertEqual(result.groups, ())


class ActivationAndOverlapTests(unittest.TestCase):
    def test_activation_groups_python_and_pip_until_deactivation(self) -> None:
        result = analyze(
            "source .venv/bin/activate\n"
            "python build.py\n"
            "pip install package\n"
            "deactivate\n"
            "python system_check.py\n"
        )
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2, 3),))
        self.assertEqual(result.records[0].kind, StateKind.VENV_ACTIVATE)
        self.assertEqual(result.records[3].kind, StateKind.VENV_DEACTIVATE)

    def test_activation_environment_references_are_grouped_before_and_after_deactivation(self) -> None:
        result = analyze(
            "source .venv/bin/activate\n"
            "printf '%s' \"$PATH $VIRTUAL_ENV\"\n"
            "deactivate\n"
            "test -z \"$VIRTUAL_ENV\"\n"
        )
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2, 3),))

    def test_nested_activation_regions_merge_deterministically(self) -> None:
        result = analyze(
            ". .venv/bin/activate\n"
            "python first.py\n"
            "source tools/venv/bin/activate\n"
            "pip install package\n"
            "deactivate\n"
            "deactivate\n"
        )
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2, 3, 4, 5),))

    def test_overlapping_directory_and_variable_dependencies_are_merged(self) -> None:
        result = analyze(
            "cd project\n"
            "export BUILD_MODE=production\n"
            "python build.py --mode \"$BUILD_MODE\"\n"
        )
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2),))
        self.assertIn("relative path or working-directory use", result.groups[0].reasons)
        self.assertIn("variable BUILD_MODE", result.groups[0].reasons)

    def test_duplicate_command_text_remains_distinct_by_record_index(self) -> None:
        result = analyze("export MODE=prod\necho \"$MODE\"\necho \"$MODE\"\n")
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1, 2),))
        self.assertEqual(tuple(record.index for record in result.records), (0, 1, 2))

    def test_blank_physical_records_do_not_renumber_later_commands(self) -> None:
        result = analyze("cd project\n\npython build.py\n")
        self.assertEqual(tuple(record.index for record in result.records), (0, 1, 2))
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 2),))


class OpaqueSyntaxTests(unittest.TestCase):
    def test_special_parameter_references_are_opaque_and_invalidate_state(self) -> None:
        for reference in ("$?", "$!", "$$", "$#", "$@", "$*", "$-", "$0", "$1", "${#MODE}"):
            with self.subTest(reference=reference):
                result = analyze(f"export MODE=old\necho {reference}\necho \"$MODE\"\n")
                self.assertEqual(result.records[1].kind, StateKind.OPAQUE)
                self.assertEqual(result.opaque_indices, (1,))
                self.assertEqual(result.groups, ())

    def test_named_variable_references_remain_tracked(self) -> None:
        result = analyze('export MODE=production\necho "$MODE"\n')
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 1),))
        self.assertEqual(result.records[1].kind, StateKind.ORDINARY)

    def test_escaped_quoted_and_commented_special_parameters_are_not_references(self) -> None:
        result = analyze("export MODE=production\nprintf '%s' '\\$?' # $!\necho \"$MODE\"\n")
        self.assertEqual(result.opaque_indices, ())
        self.assertEqual(tuple(group.record_indices for group in result.groups), ((0, 2),))

    def test_arbitrary_source_is_opaque_and_is_not_read(self) -> None:
        result = analyze("source /path/that/need/not/exist.sh\npython build.py\n")
        self.assertEqual(result.opaque_indices, (0,))
        self.assertEqual(result.groups, ())

    def test_opaque_commands_invalidate_previously_tracked_variable_state(self) -> None:
        histories = (
            "export MODE=old\neval 'export MODE=new'\necho \"$MODE\"\n",
            "export MODE=old\nread MODE\necho \"$MODE\"\n",
            "export MODE=old\nsource arbitrary.sh\necho \"$MODE\"\n",
        )
        for history in histories:
            with self.subTest(history=history):
                result = analyze(history)
                self.assertEqual(result.opaque_indices, (1,))
                self.assertEqual(result.groups, ())

    def test_eval_functions_substitutions_and_complex_assignments_are_opaque(self) -> None:
        history = (
            "eval 'export MODE=prod'\n"
            "build() { echo build; }\n"
            "python \"$(command-to-run)\"\n"
            "MODE=$(compute_mode)\n"
            "if true; then\n"
        )
        result = analyze(history)
        self.assertEqual(result.opaque_indices, (0, 1, 2, 3, 4))
        self.assertEqual(result.groups, ())

    def test_continuations_heredocs_and_compound_records_are_opaque(self) -> None:
        result = analyze(
            "echo first \\\n"
            "cat <<EOF\n"
            "body\n"
            "EOF\n"
            "echo a && echo b\n"
        )
        # The existing history preflight rejects the complete here-document
        # before analysis; this module marks the operator-bearing record and
        # does not pretend to parse the following payload as shell commands.
        self.assertEqual(result.opaque_indices, (0, 1, 4))

    def test_minimizer_preflight_rejects_heredoc_before_analysis(self) -> None:
        records = parse_history_records("cat <<EOF\nbody\nEOF\n")
        with self.assertRaises(UnsupportedHistoryError):
            preflight_history(records)

    def test_unknown_deactivate_and_popd_are_opaque(self) -> None:
        result = analyze("deactivate\npopd\n")
        self.assertEqual(result.opaque_indices, (0, 1))

    def test_duplicate_record_indices_are_rejected(self) -> None:
        records = parse_history_records("cd project\npython build.py\n")
        duplicate_indices = (records[0], records[0])
        with self.assertRaisesRegex(ValueError, "indices must be unique"):
            analyze_shell_state(duplicate_indices)

    def test_group_construction_is_deterministic(self) -> None:
        history = "cd project\nexport MODE=prod\npython build.py --mode $MODE\n"
        first = analyze(history)
        second = analyze(history)
        self.assertEqual(first, second)
        self.assertEqual(first.groups, tuple(sorted(first.groups, key=lambda group: group.record_indices[0])))


if __name__ == "__main__":
    unittest.main()
