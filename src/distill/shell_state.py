"""Conservative, text-only recognition of common Bash state dependencies.

This module does not execute shell commands, expand variables, or inspect files.
It accepts records produced by ``distill.minimize.parse_history_records`` by
structural interface, avoiding a dependency on the minimizer implementation.
Groups are search hints; each candidate still needs normal Docker verification.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath
from typing import Iterable, Protocol


class PhysicalRecord(Protocol):
    index: int
    text: str
    content: str
    is_blank: bool


class StateKind(str, Enum):
    ORDINARY = "ordinary"
    DIRECTORY_CHANGE = "directory_change"
    VARIABLE_SET = "variable_set"
    VARIABLE_UNSET = "variable_unset"
    EXPORT = "export"
    VENV_ACTIVATE = "venv_activate"
    VENV_DEACTIVATE = "venv_deactivate"
    OPAQUE = "opaque"


@dataclass(frozen=True)
class StateRecord:
    index: int
    kind: StateKind
    reason: str | None = None


@dataclass(frozen=True)
class DependencyGroup:
    """A sorted set of original record indices connected by state dependencies."""

    record_indices: tuple[int, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ShellStateAnalysis:
    records: tuple[StateRecord, ...]
    groups: tuple[DependencyGroup, ...]

    @property
    def opaque_indices(self) -> tuple[int, ...]:
        return tuple(record.index for record in self.records if record.kind is StateKind.OPAQUE)


_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_ASSIGNMENT = re.compile(rf"^({_NAME})=(.*)$", re.DOTALL)
_VARIABLE_REFERENCE = re.compile(rf"\$({_NAME})|\$\{{({_NAME})(?::[-+=?%#][^}}]*)?\}}")
_STATEFUL_BUILTINS = {
    "alias", "disable", "enable", "exec", "exit", "hash", "logout", "read",
    "readonly", "return", "set", "shopt", "trap", "umask", "unalias",
}
_COMPOUND_WORDS = {
    "case", "do", "done", "elif", "else", "esac", "fi", "for", "function",
    "if", "select", "then", "until", "while",
}
_CWD_ALWAYS_COMMANDS = {"make", "ninja", "pip", "pip2", "pip3", "pytest", "pwd"}
_CWD_PATH_COMMANDS = {
    "cat", "chmod", "cp", "find", "grep", "head", "less", "ln", "ls", "mkdir",
    "mv", "rm", "sed", "stat", "tail", "tee", "test", "touch", "wc",
}
_VENV_COMMANDS = {"pip", "pip2", "pip3", "python", "python2", "python3", "pytest"}


def _record_content(record: PhysicalRecord) -> str:
    content = record.content
    if "\r" in content:
        # The history parser rejects bare carriage returns; this guard keeps
        # the analyzer safe when called with another structural record source.
        return "\0"
    return content


def _has_unquoted_shell_operator(line: str) -> bool:
    """Detect constructs outside the analyzer's deliberately small grammar."""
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
            elif line.startswith("$(", index) or char == "`":
                return True
            elif line.startswith("${", index):
                closing = line.find("}", index + 2)
                if (
                    line.startswith("${!", index)
                    or closing < 0
                    or "{" in line[index + 2 : closing]
                ):
                    return True
        elif char == "\\":
            escaped = True
        elif char in ("'", '"'):
            quote = char
        elif line.startswith("${", index):
            closing = line.find("}", index + 2)
            if (
                line.startswith("${!", index)
                or closing < 0
                or "{" in line[index + 2 : closing]
            ):
                return True
            index = closing
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return False
        elif char in ";|&(){}":
            return True
        elif line.startswith("<<", index):
            return True
        elif char == "`" or line.startswith("$(", index):
            return True
        index += 1
    return False


def _simple_tokens(line: str) -> list[str] | None:
    if _has_unquoted_shell_operator(line):
        return None
    try:
        return shlex.split(line, comments=True, posix=True)
    except ValueError:
        return None


def _literal_assignment(token: str) -> tuple[str, str] | None:
    match = _ASSIGNMENT.fullmatch(token)
    if not match:
        return None
    name, value = match.groups()
    # Only plain values and single-quoted literals are analyzed. Shell
    # expansion, escapes, and double-quoted interpolation stay opaque.
    if value.startswith("'") and value.endswith("'") and value.count("'") == 2:
        value = value[1:-1]
    elif any(char in value for char in "$`\\*?[]{}()|&;<>\n\r") or "'" in value or '"' in value:
        return None
    return name, value


def _visible_references(line: str) -> tuple[str, ...]:
    """Find simple $NAME and ${NAME...} references outside single quotes."""
    references: list[str] = []
    quote: str | None = None
    escaped = False
    index = 0
    while index < len(line):
        char = line[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if quote == "'":
            if char == "'":
                quote = None
            index += 1
            continue
        if char == "\\" and quote != "'":
            escaped = True
            index += 1
            continue
        if quote is None and char == "'":
            quote = "'"
            index += 1
            continue
        if char == '"':
            quote = None if quote == '"' else '"'
            index += 1
            continue
        if quote is None and char == "#" and (index == 0 or line[index - 1].isspace()):
            break
        if char == "$":
            match = _VARIABLE_REFERENCE.match(line, index)
            if match:
                references.append(match.group(1) or match.group(2))
                index = match.end()
                continue
        index += 1
    return tuple(references)


def _has_unsupported_special_parameter(line: str) -> bool:
    """Detect Bash special parameters without interpreting their values."""
    quote: str | None = None
    escaped = False
    index = 0
    special_parameters = "?!#@*$-0123456789"
    while index < len(line):
        char = line[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if quote == "'":
            if char == "'":
                quote = None
            index += 1
            continue
        if char == "\\":
            escaped = True
            index += 1
            continue
        if char == "'":
            quote = "'"
            index += 1
            continue
        if char == '"':
            quote = None if quote == '"' else '"'
            index += 1
            continue
        if char == "#" and (index == 0 or line[index - 1].isspace()):
            break
        if char == "$" and index + 1 < len(line):
            next_char = line[index + 1]
            if next_char in special_parameters:
                return True
            if next_char == "{" and index + 2 < len(line):
                if line[index + 2] in special_parameters:
                    return True
        index += 1
    return False


def _is_venv_activation(tokens: list[str]) -> bool:
    if len(tokens) != 2 or tokens[0] not in {"source", "."}:
        return False
    target = tokens[1]
    if any(char in target for char in "$`*?[]{}"):
        return False
    path = PurePosixPath(target)
    return path.name == "activate" and "bin" in path.parts


def _command_name(token: str) -> str:
    return PurePosixPath(token).name


def _uses_current_directory(tokens: list[str], command: str) -> bool | None:
    if tokens[0].startswith(("./", "../")) or command in _CWD_ALWAYS_COMMANDS:
        return True

    if command in {"find", "ls"}:
        operands = tokens[1:]
        if not operands:
            return True
        # These commands accept many options and expressions. Until those
        # forms are parsed explicitly, avoid inferring path dependencies from
        # option arguments that might be ordinary words.
        if any(token.startswith("-") or token in {"!", ","} for token in operands):
            return None
        return any(not operand.startswith("/") for operand in operands)

    if command in {"python", "python2", "python3"}:
        arguments = tokens[1:]
        if not arguments:
            return True
        for position, argument in enumerate(arguments):
            if argument in {"-c", "-m"}:
                return True
            if argument.startswith("-"):
                continue
            return not argument.startswith("/")
        return False

    if command in _CWD_PATH_COMMANDS:
        operands = [token for token in tokens[1:] if not token.startswith("-")]
        return any(not operand.startswith("/") for operand in operands)
    return any("/" in token and not token.startswith("/") for token in tokens[1:])


class _DisjointSet:
    def __init__(self, indices: Iterable[int]) -> None:
        self.parent = {index: index for index in indices}

    def find(self, index: int) -> int:
        parent = self.parent[index]
        if parent != index:
            self.parent[index] = self.find(parent)
        return self.parent[index]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        low, high = sorted((left_root, right_root))
        self.parent[high] = low


def analyze_shell_state(records: Iterable[PhysicalRecord]) -> ShellStateAnalysis:
    """Recognize a bounded set of shell-state dependencies without execution.

    The input is expected to be the LF/CRLF-preserving records produced by the
    minimizer. Groups are deterministic and contain original record indices.
    Opaque records are reported but left to ordinary, verified candidate runs.
    """
    record_list = tuple(records)
    indices = [record.index for record in record_list]
    if len(indices) != len(set(indices)):
        raise ValueError("Physical record indices must be unique.")

    states: dict[int, StateRecord] = {}
    dsu = _DisjointSet(indices)
    edges: list[tuple[int, int, str]] = []

    def link(left: int | None, right: int, reason: str) -> None:
        if left is None or left == right:
            return
        dsu.union(left, right)
        edges.append((left, right, reason))

    def record_directory_state(index: int, previous_anchor: int | None) -> None:
        current_variable_event["OLDPWD"] = index
        current_variable_parent["OLDPWD"] = previous_anchor
        current_variable_event["PWD"] = index
        current_variable_parent["PWD"] = None

    def use_variable(name: str, consumer: int, reason: str) -> None:
        event = current_variable_event.get(name)
        link(event, consumer, reason)
        if event is not None:
            link(current_variable_parent.get(name), event, f"variable {name} source state")

    cwd_anchor: int | None = None
    directory_stack: list[tuple[int | None, int]] = []
    current_variable_event: dict[str, int] = {}
    current_variable_parent: dict[str, int | None] = {}
    active_activation: int | None = None
    activation_stack: list[tuple[int, dict[str, int | None]]] = []

    def invalidate_state_tracking() -> None:
        """Forget tracked contexts after a command with unknown side effects."""
        nonlocal cwd_anchor, active_activation
        cwd_anchor = None
        directory_stack.clear()
        current_variable_event.clear()
        current_variable_parent.clear()
        active_activation = None
        activation_stack.clear()

    def mark_opaque(index: int, reason: str) -> None:
        states[index] = StateRecord(index, StateKind.OPAQUE, reason)
        invalidate_state_tracking()

    for record in record_list:
        index = record.index
        if record.is_blank:
            states[index] = StateRecord(index, StateKind.ORDINARY)
            continue

        line = _record_content(record)
        if line == "\0":
            mark_opaque(index, "bare carriage return")
            continue
        if record.text.endswith(("\n", "\r\n")) and line.rstrip().endswith("\\"):
            mark_opaque(index, "physical-line continuation")
            continue
        if _has_unsupported_special_parameter(line):
            mark_opaque(index, "unsupported special parameter reference")
            continue

        tokens = _simple_tokens(line)
        if tokens is None:
            mark_opaque(index, "compound or dynamic shell syntax")
            continue
        if not tokens:
            states[index] = StateRecord(index, StateKind.ORDINARY)
            continue

        command = tokens[0] if tokens[0] in {"source", "."} else _command_name(tokens[0])
        if command in _COMPOUND_WORDS:
            mark_opaque(index, "shell control syntax")
            continue
        if command in _STATEFUL_BUILTINS:
            mark_opaque(index, f"stateful builtin: {command}")
            continue
        if command in {"eval", "local", "declare", "typeset", "let"}:
            mark_opaque(index, f"unsupported stateful form: {command}")
            continue

        if command in {"cd", "pushd", "popd"}:
            if command == "popd":
                if len(tokens) != 1:
                    mark_opaque(index, "unsupported popd option or operand")
                    continue
                if directory_stack:
                    saved_anchor, pushd_index = directory_stack.pop()
                    link(cwd_anchor, index, "directory context")
                    link(saved_anchor, index, "restored directory context")
                    link(pushd_index, index, "directory stack")
                else:
                    mark_opaque(index, "popd without a recognized pushd")
                    continue
                previous_anchor = cwd_anchor
                record_directory_state(index, previous_anchor)
                cwd_anchor = index
                states[index] = StateRecord(index, StateKind.DIRECTORY_CHANGE, "directory stack restore")
                continue

            if command == "pushd":
                if len(tokens) != 2:
                    mark_opaque(index, "unsupported pushd option or operand")
                    continue
                target = tokens[1]
                if target.startswith(("+", "-")):
                    mark_opaque(index, "unsupported pushd directory-stack option")
                    continue
                if any(char in target for char in "$`*?[]{}~"):
                    mark_opaque(index, "dynamic pushd target")
                    continue
                target_tokens = [target]
            else:
                target_tokens = tokens[1:]
                while target_tokens and target_tokens[0] in {"-L", "-P"}:
                    target_tokens = target_tokens[1:]
                end_of_options = False
                if target_tokens[:1] == ["--"]:
                    end_of_options = True
                    target_tokens = target_tokens[1:]
                if len(target_tokens) > 1:
                    mark_opaque(index, "unsupported cd option or operand")
                    continue
                target = target_tokens[0] if target_tokens else None
                if (
                    target is not None
                    and target.startswith("-")
                    and target != "-"
                    and not end_of_options
                ):
                    mark_opaque(index, "unsupported cd option")
                    continue

            dynamic_target = (
                target is None
                or target == "-"
                or any(char in target for char in "$`*?[]{}~")
            )

            if dynamic_target:
                previous_anchor = cwd_anchor
                if cwd_anchor is not None:
                    link(cwd_anchor, index, "directory context")
                if target == "-":
                    use_variable("OLDPWD", index, "OLDPWD directory state")
                elif command == "cd":
                    if target is None or (target is not None and target.startswith("~")):
                        use_variable("HOME", index, "HOME directory state")
                    for name in _visible_references(line):
                        use_variable(name, index, f"variable {name} directory target")
                    # A dynamic target may resolve to a relative directory, in
                    # which case Bash can consult CDPATH. Do not expand it here.
                    if target is None or not target.startswith("/"):
                        use_variable("CDPATH", index, "CDPATH directory lookup")
                record_directory_state(index, previous_anchor)
                cwd_anchor = index
                states[index] = StateRecord(index, StateKind.OPAQUE, f"dynamic {command} target")
                continue

            assert target is not None
            previous_anchor = cwd_anchor
            absolute = target.startswith("/")
            if not absolute and cwd_anchor is not None:
                link(cwd_anchor, index, "relative directory change")
            if command == "cd" and not absolute:
                use_variable("CDPATH", index, "CDPATH directory lookup")
            if command == "pushd":
                directory_stack.append((cwd_anchor, index))
            record_directory_state(index, previous_anchor)
            cwd_anchor = index
            states[index] = StateRecord(index, StateKind.DIRECTORY_CHANGE, command)
            continue

        if command in {"source", "."}:
            if _is_venv_activation(tokens):
                previous_activation = active_activation
                if active_activation is not None:
                    link(active_activation, index, "nested activation region")
                activation_variables = ("PATH", "VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "PS1")
                previous_environment = {
                    name: current_variable_event.get(name) for name in activation_variables
                }
                for name, event in previous_environment.items():
                    link(event, index, f"activation input variable {name}")
                active_activation = index
                activation_stack.append((index, previous_environment))
                for name in activation_variables:
                    current_variable_event[name] = index
                    current_variable_parent[name] = previous_environment[name]
                states[index] = StateRecord(index, StateKind.VENV_ACTIVATE, "conventional bin/activate path")
            else:
                mark_opaque(index, "arbitrary sourced script")
            continue

        if command == "deactivate":
            if len(tokens) != 1:
                mark_opaque(index, "deactivate with arguments")
                continue
            if active_activation is None:
                mark_opaque(index, "deactivate without recognized activation")
            else:
                link(active_activation, index, "virtual environment activation region")
                _, restored_environment = activation_stack.pop()
                active_activation = activation_stack[-1][0] if activation_stack else None
                for name in ("PATH", "VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "PS1"):
                    current_variable_event[name] = index
                    current_variable_parent[name] = restored_environment[name]
                states[index] = StateRecord(index, StateKind.VENV_DEACTIVATE, "recognized activation scope end")
            continue

        assignment_tokens = tokens[1:] if command == "export" else tokens
        parsed_assignments = [_literal_assignment(token) for token in assignment_tokens]
        if command == "export" and assignment_tokens and all(
            _ASSIGNMENT.fullmatch(token) for token in assignment_tokens
        ):
            if any(value is None for value in parsed_assignments):
                mark_opaque(index, "complex exported value")
                continue
            states[index] = StateRecord(index, StateKind.EXPORT, "simple exported value")
            for value in parsed_assignments:
                assert value is not None
                current_variable_event[value[0]] = index
                current_variable_parent[value[0]] = None
            continue

        if command == "export" and assignment_tokens and all(
            re.fullmatch(_NAME, token) for token in assignment_tokens
        ):
            states[index] = StateRecord(index, StateKind.EXPORT, "export existing variable")
            for name in assignment_tokens:
                use_variable(name, index, f"exported variable {name}")
                current_variable_event[name] = index
                current_variable_parent[name] = None
            continue

        if command == "export":
            mark_opaque(index, "unsupported export form")
            continue

        if command == "unset" and len(tokens) > 1 and all(
            re.fullmatch(_NAME, token) for token in tokens[1:]
        ):
            states[index] = StateRecord(index, StateKind.VARIABLE_UNSET, "simple unset")
            for name in tokens[1:]:
                current_variable_event[name] = index
                current_variable_parent[name] = None
            continue

        if command == "unset":
            mark_opaque(index, "unsupported unset form")
            continue

        if all(_ASSIGNMENT.fullmatch(token) for token in tokens):
            values = [_literal_assignment(token) for token in tokens]
            if any(value is None for value in values):
                mark_opaque(index, "complex assignment")
                continue
            states[index] = StateRecord(index, StateKind.VARIABLE_SET, "simple shell assignment")
            for value in values:
                assert value is not None
                current_variable_event[value[0]] = index
                current_variable_parent[value[0]] = None
            continue

        if len(tokens) > 1 and _ASSIGNMENT.fullmatch(tokens[0]):
            mark_opaque(index, "command-prefixed assignment")
            continue
        if command in {"builtin", "command", "env"}:
            mark_opaque(index, f"command wrapper: {command}")
            continue

        cwd_dependency = _uses_current_directory(tokens, command)
        if cwd_dependency is None:
            mark_opaque(index, f"unsupported {command} option or expression")
            continue

        states[index] = StateRecord(index, StateKind.ORDINARY)
        for name in _visible_references(line):
            use_variable(name, index, f"variable {name}")

        if cwd_anchor is not None and cwd_dependency:
            link(cwd_anchor, index, "relative path or working-directory use")

        if active_activation is not None and command in _VENV_COMMANDS:
            link(active_activation, index, "virtual environment command")

    # Collect members and edge reasons by final root after all overlapping
    # dependencies have been merged.
    final_members: dict[int, set[int]] = {}
    for index in indices:
        root = dsu.find(index)
        final_members.setdefault(root, set()).add(index)
    final_reasons: dict[int, set[str]] = {root: set() for root in final_members}
    for left, _, reason in edges:
        final_reasons[dsu.find(left)].add(reason)

    groups = tuple(
        DependencyGroup(tuple(sorted(members)), tuple(sorted(final_reasons[root])))
        for root, members in sorted(final_members.items(), key=lambda item: min(item[1]))
        if len(members) > 1
    )
    return ShellStateAnalysis(
        records=tuple(states[record.index] for record in record_list),
        groups=groups,
    )
