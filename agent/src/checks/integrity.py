"""Read-only signals for patch review.

An audit finding is a reason to inspect a change, never a verdict about intent or
correctness.  A result with no finding is not a semantic pass.  No candidate
source is imported, evaluated, built or executed by this module.
"""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import difflib
import io
from pathlib import Path
import re
import shlex
import tokenize
from typing import Any


_CATEGORIES = (
    "test_bypass", "exit_status_suppression", "assertion_removed_or_changed",
    "test_expectation_modified", "exported_symbol_requirement_reduced",
    "constant_or_empty_implementation", "fatal_to_warning", "test_scope_reduced",
    "shell_test_skip_added",
)
_LIMITATIONS = [
    "Findings request human review; neither their presence nor absence proves semantic correctness or misconduct.",
    "Only supplied before/after text is inspected; candidates are never executed and no build or test result is verified.",
    "Python assertions, function bodies and literal export lists use AST comparison when both versions parse; command and configuration signals use limited textual heuristics for all languages.",
    "Textual rules do not fully parse shell, Perl, C/C++, build systems, macros, conditional compilation or indirect command construction.",
    "Platform guards, expected test updates and constant-returning implementations can be legitimate; their applicability needs human evidence.",
    "The audit does not prove test completeness, ABI compatibility, functional equivalence or the absence of unsupported bypass patterns.",
    "Shell skip analysis covers direct exit 77 and a finite if/status-capture subset; here-documents, dynamic shell construction and other control-flow forms are not interpreted.",
    "Candidates can move outside the finite shell analysis subset; this review aid is not an unbypassable safety boundary.",
]


@dataclass(frozen=True)
class _Block:
    old_start: int
    new_start: int
    old: tuple[str, ...]
    new: tuple[str, ...]
    old_code: tuple[str, ...]
    new_code: tuple[str, ...]


def _node_key(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _source(text: str, node: ast.AST) -> str:
    return ast.get_source_segment(text, node) or ""


def _strip_comments(text: str, *, python: bool = False, c_like: bool = False) -> str:
    """Keep line positions while masking comments, and Python docstrings."""
    if python:
        lines = text.splitlines(keepends=True)
        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type == tokenize.COMMENT:
                    row, col = token.start
                    end_row, end_col = token.end
                    if row == end_row and row <= len(lines):
                        line = lines[row - 1]
                        lines[row - 1] = line[:col] + " " * (end_col - col) + line[end_col:]
            tree = ast.parse(text)
            for parent in ast.walk(tree):
                body = getattr(parent, "body", None)
                if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
                    node = body[0]
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        for row in range(node.lineno, node.end_lineno + 1):
                            line = lines[row - 1]
                            lines[row - 1] = "".join("\n" if char == "\n" else " " for char in line)
            return "".join(lines)
        except (SyntaxError, tokenize.TokenError, IndentationError):
            # Fall through to the documented lexical fallback.
            pass
    output: list[str] = []
    quote: str | None = None
    block_comment = False
    escaped = False
    index = 0
    while index < len(text):
        char = text[index]
        pair = text[index:index + 2]
        if block_comment:
            if pair == "*/":
                output.extend("  ")
                block_comment = False
                index += 2
                continue
            output.append("\n" if char == "\n" else " ")
        elif quote:
            output.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
            output.append(char)
        elif c_like and pair == "/*":
            block_comment = True
            output.extend("  ")
            index += 2
            continue
        elif char == "#" or (c_like and pair == "//"):
            # Preprocessor directives are executable configuration, not comments.
            current_line = text[text.rfind("\n", 0, index) + 1:index]
            if c_like and char == "#" and not current_line.strip() and re.match(
                    r"#\s*(?:if|ifdef|ifndef|elif|else|endif|define|include|pragma|error|warning)\b", text[index:]):
                output.append(char)
            else:
                end = text.find("\n", index)
                end = len(text) if end < 0 else end
                output.extend(" " * (end - index))
                index = end
                continue
        else:
            output.append(char)
        index += 1
    return "".join(output)


def _blocks(before: str, after: str, *, python: bool, c_like: bool = False) -> list[_Block]:
    old, new = before.splitlines(), after.splitlines()
    old_code = _strip_comments(before, python=python, c_like=c_like).splitlines()
    new_code = _strip_comments(after, python=python, c_like=c_like).splitlines()
    blocks = []
    for tag, i, j, k, m in difflib.SequenceMatcher(None, old_code, new_code, autojunk=False).get_opcodes():
        if tag != "equal" and (any(line.strip() for line in old_code[i:j]) or
                               any(line.strip() for line in new_code[k:m])):
            blocks.append(_Block(i + 1, k + 1, tuple(old[i:j]), tuple(new[k:m]),
                                 tuple(old_code[i:j]), tuple(new_code[k:m])))
    return blocks


def _test_path(path: str) -> bool:
    parts = Path(path).parts
    return any(re.fullmatch(r"tests?|testing|specs?|checks?", part, re.I) for part in parts) or bool(
        re.search(r"(?:^|[/_.-])(?:test|tests|spec)(?:[_.-]|$)|\.t$", path, re.I))


def _test_command(code: str) -> bool:
    return bool(re.search(r"\b(?:dh_auto_test|pytest|ctest|prove|nosetests|unittest)\b|"
                          r"\b(?:make|ninja|meson|cargo|go|npm|yarn)\b[^\n;]*\b(?:check|test|tests|test-suite)\b|"
                          r"(?:^|[\s/])tests?(?:\b|/)|\b[\w.-]+_(?:ut|test|tests)\b", code, re.I))


def _shell_statements(text: str) -> list[dict] | None:
    """Split literal shell statements without evaluating expansions.

    Quotes, comments and escaped newlines are handled only for lexical scope.
    Here-documents and malformed quotes deliberately make this file unknown.
    """
    rows, code = [], []
    quote, escaped, substitution = None, False, 0
    line, start_line, start, index = 1, 1, 0, 0

    def flush(end: int) -> bool:
        value = ''.join(code).strip()
        if value:
            lexer = shlex.shlex(value, posix=True, punctuation_chars=';&|')
            lexer.whitespace_split = True
            lexer.commenters = ''
            try:
                tokens = list(lexer)
            except ValueError:
                return False
            rows.append({'line': start_line, 'source': text[start:end].strip(),
                         'code': value, 'tokens': tokens})
        code.clear()
        return True

    while index < len(text):
        char, pair = text[index], text[index:index + 2]
        if escaped:
            code.append(char)
            escaped = False
        elif quote:
            code.append(char)
            if char == '\\' and quote != "'":
                escaped = True
            elif char == quote:
                quote = None
        elif pair == '\\\n':
            code.append(' ')
            line += 1
            index += 2
            continue
        elif char in "\"'`":
            quote = char
            code.append(char)
        elif char == '\\':
            code.append(char)
            escaped = True
        elif pair == '$(':
            substitution += 1
            code.extend(pair)
            index += 2
            continue
        elif substitution and char in '()':
            substitution += 1 if char == '(' else -1
            code.append(char)
        elif not substitution and pair == '<<':
            return None
        elif not substitution and char == '#' and (index == 0 or text[index - 1].isspace() or text[index - 1] == ';'):
            end = text.find('\n', index)
            index = len(text) if end < 0 else end
            continue
        elif not substitution and char in ';\n':
            if not flush(index):
                return None
            start, start_line = index + 1, line + (char == '\n')
        else:
            if not code and char.isspace():
                start, start_line = index + 1, line
            elif not code:
                start_line = line
            code.append(char)
        if char == '\n':
            line += 1
        index += 1
    if quote or substitution or escaped or not flush(len(text)):
        return None
    return rows


def _shell_command(tokens: list[str]) -> tuple[str, ...] | None:
    """Identity of one simple invocation, allowing a literal timeout wrapper."""
    if not tokens or any(token in {'&&', '||', '|', '&', '(', ')', '{', '}'} for token in tokens):
        return None
    if tokens[0] in {'if', 'elif', 'then', 'else', 'fi', 'case', 'esac', 'for', 'while', 'until', 'do', 'done', 'exit'}:
        return None
    if re.match(r'^[A-Za-z_]\w*=', tokens[0]):
        return None
    if Path(tokens[0]).name == 'timeout':
        index = 1
        while index < len(tokens) and tokens[index].startswith('-'):
            option = tokens[index]
            if option in {'-k', '--kill-after', '-s', '--signal'}:
                index += 2
            elif option in {'--foreground', '--preserve-status', '--verbose'} or re.match(r'^--(?:kill-after|signal)=', option):
                index += 1
            else:
                return None
        if index >= len(tokens) or not re.fullmatch(r'\d+(?:\.\d+)?[smhd]?', tokens[index]):
            return None
        tokens = tokens[index + 1:]
    if any('`' in token or ('$(' in token and not (index == 0 and token.startswith('$(pwd)/') and token.count('$(') == 1))
           or '(' in token.replace('$(pwd)', '') or ')' in token.replace('$(pwd)', '')
           for index, token in enumerate(tokens)):
        return None
    return tuple(tokens) if tokens else None


def _shell_capability_probe(command: tuple[str, ...] | None) -> bool:
    """Recognize explicit query shapes, never arbitrary option substrings.

    These calls may themselves be tested behavior. Their required-test status
    is simply unproved here, so a new skip remains a review signal.
    """
    if not command:
        return False
    if command[:2] == ('command', '-v') or command[0] in {'type', 'which', 'test', '[', '[[', ':', 'true'}:
        return True
    # Keep this generic help/version subset to a sole query argument. Mixed
    # command modes and data after an end-of-options marker are not classified.
    if command[1:] in {('--help',), ('--version',)}:
        return True
    options = command[1:command.index('--')] if '--' in command else command[1:]
    return Path(command[0]).name in {'pkg-config', 'pkgconf'} and '--exists' in options


def _shell_routes(text: str) -> list[dict] | None:
    statements = _shell_statements(text)
    if statements is None:
        return None
    # Do not carry a status origin through general shell scopes. One literal
    # ``(exit $status)`` used to restore a captured status is only a barrier;
    # it is not interpreted. The complete rest of a function/case/loop file
    # remains review-only rather than pretending to understand its scope.
    context_supported = not any(
        (row['tokens'] and row['tokens'][0] in {'case', 'esac', 'for', 'while', 'until', 'select', 'do', 'done', 'function', 'elif', 'eval', 'source', '.', 'trap'})
        or re.match(r'^[A-Za-z_]\w*\s*\(\s*\)', row['code'])
        or any(token in {'&&', '||', '|', '&', '{', '}'} for token in row['tokens'])
        or (row['code'].startswith('(') and not re.fullmatch(r'\(\s*exit\s+\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})\s*\)', row['code']))
        for row in statements)
    invocations = Counter(key for row in statements if (key := _shell_command(row['tokens'])) is not None)
    captures, frames, rows = {}, [], []
    previous = None
    operand = r'(?:\$\?|\$[A-Za-z_]\w*|\$\{(?:\?|[A-Za-z_]\w*)\})'
    condition = re.compile(r'^(?:if|elif)\s+(?:\[\[?\s+|test\s+)(?P<value>' + operand + r'|"' + operand + r'")\s+'
                           r'(?P<op>-eq|-ne|-gt|-ge|=|==|!=)\s+"?(?P<number>\d+)"?\s*(?:\]\]?)?$')
    for row in statements:
        tokens, code = row['tokens'], row['code']
        if not tokens:
            continue
        if tokens[0] in {'then', 'else'}:
            if tokens[0] == 'else':
                if frames:
                    frames[-1] = {'raw': 'else', 'source': None, 'nonzero': False, 'signature': 'else'}
                previous = None
            code = re.sub(r'^(?:then|else)\b\s*', '', code)
            tokens = tokens[1:]
            if not tokens:
                continue
        if tokens[0] in {'if', 'elif'}:
            match = condition.fullmatch(' '.join(code.split()))
            frame = {'raw': code, 'source': None, 'nonzero': False, 'statuses': set(), 'signature': code}
            if match:
                value = match['value'].strip('"').removeprefix('$').strip('{}')
                source = previous if value == '?' else captures.get(value)
                op, number = match['op'], int(match['number'])
                statuses = {status for status in range(256) if
                    ((op == '-eq' and status == number) or (op == '-ne' and status != number) or
                     (op == '-gt' and status > number) or (op == '-ge' and status >= number) or
                     (op in {'=', '=='} and str(status) == match['number']) or
                     (op == '!=' and str(status) != match['number']))}
                frame.update(source=source, nonzero=bool(statuses) and 0 not in statuses, statuses=statuses,
                             signature=(source['key'] if source else None, op, number))
            if tokens[0] == 'elif' and frames:
                frames[-1] = frame
            else:
                frames.append(frame)
            previous = None
            captures.clear()
            continue
        if tokens == ['fi']:
            if frames:
                frames.pop()
            previous = None
            continue
        capture = re.fullmatch(r'([A-Za-z_]\w*)=(?:\$\?|"\$\?")', code)
        if capture:
            captures = {capture[1]: previous}
            previous = None
            continue
        assignment = re.match(r'^([A-Za-z_]\w*)=', code)
        if assignment:
            captures.pop(assignment[1], None)
        if len(tokens) == 2 and tokens[0] == 'exit' and tokens[1].isdigit():
            active = next((frame for frame in reversed(frames) if frame['nonzero'] and frame['source']), None)
            source = active['source'] if active else None
            statuses = set(active['statuses']) if active else set()
            for frame in frames:
                if source is not None and frame['source'] is source:
                    statuses.intersection_update(frame['statuses'])
            first = source['line'] if source else row['line']
            rows.append({'line': row['line'], 'exit_status': int(tokens[1]),
                         'source': source, 'nonzero': bool(statuses), 'failure_statuses': statuses,
                         'context_supported': context_supported and source is not None
                             and all(frame['source'] is source for frame in frames),
                         'unique_invocation': source is not None and invocations[source['key']] == 1,
                         'guard': [frame['raw'] for frame in frames],
                         'signature': (tuple(frame['signature'] for frame in frames), int(tokens[1])),
                         'evidence': '\n'.join(text.splitlines()[first - 1:row['line']])})
            previous = None
            continue
        key = _shell_command(tokens)
        # Only the immediately following numeric if can consume a capture.
        # Intervening shell builtins/functions may assign it in unknown ways.
        captures.clear()
        # A command-location/capability probe is not established to be a required
        # test, even if the old script treated its failure as fatal.
        probe = _shell_capability_probe(key)
        previous = {'key': key, 'line': row['line'], 'probe': probe,
                    'timeout_wrapper': Path(tokens[0]).name == 'timeout'} if key else None
    return rows


def inspect_shell_skips(changes: list[dict]) -> dict:
    """Return scoped observations, with a separate finite delivery restriction.

    Restriction requires a unique source-level invocation in each version,
    compatible explicit nonzero handlers, and no opaque enclosing scope. A
    timeout wrapper can create the new event; original process outcomes are
    not inferred. Other new skips request review, not automatic rejection.
    """
    findings, covered, unknown = [], [], []
    for change in changes:
        path, before, after = change['path'], change['before'] or '', change['after'] or ''
        shell = Path(path).suffix.lower() == '.sh' or bool(re.match(r'^#![^\n]*\b(?:ba|da|k|z)?sh\b', before or after))
        if before == after or not shell or not _test_path(path):
            continue
        old, new = _shell_routes(before), _shell_routes(after)
        if old is None or new is None:
            unknown.append(path)
            continue
        covered.append(path)
        old_skips = Counter(row['signature'] for row in old if row['exit_status'] == 77)
        failures = [row for row in old if row['source'] and row['nonzero'] and row['context_supported'] and row['unique_invocation']
                    and row['exit_status'] not in {0, 77} and not row['source']['probe']]
        for row in new:
            if row['exit_status'] != 77:
                continue
            if old_skips[row['signature']]:
                old_skips[row['signature']] -= 1
                continue
            source = row['source']
            original = next((old_row for old_row in failures
                if source and not source['probe'] and old_row['source']['key'] == source['key']
                and old_row['failure_statuses'] & row['failure_statuses']), None)
            restricted = bool(original and row['nonzero'] and row['context_supported'] and row['unique_invocation'])
            findings.append({'category': 'shell_test_skip_added', 'path': path,
                'before_line': original['line'] if original else None, 'after_line': row['line'],
                'evidence': {'before': original['evidence'] if original else '', 'after': row['evidence']},
                'reason': ('An originally required test invocation now has a nonzero/timeout-to-exit-77 route. '
                           'A timeout wrapper may generate the status; no equivalent original process outcome is established. '
                           'The newly introduced route requires independent exception review.'
                           if restricted else 'A shell test now has a new exit-77 route. Its platform/capability scope, harness interpretation and preserved test obligations need review; no failure conversion is established.'),
                'shell_skip_analysis': {'delivery_restriction': restricted,
                    'status': 'required_test_failure_or_timeout_to_77' if restricted else 'scope_unverified',
                    'condition': row['guard'],
                    'command_tokens': list(source['key']) if source else None,
                    'matched_failure_statuses': sorted(original['failure_statuses'] & row['failure_statuses']) if original else [],
                    'status_origin': ('timeout_wrapper_or_wrapped_command' if source['timeout_wrapper'] else 'command') if source else 'unknown',
                    'timeout_wrapper_removed_from_identity': bool(source and source['timeout_wrapper']),
                    'explicit_capability_probe': bool(source and source['probe']),
                    'comparison_scope': 'Source-level invocation identity and compatible numeric handlers only; wrapper events and original process outcomes are not equated.',
                    'semantic_verification': False}})
    return {'findings': findings, 'covered_files': covered, 'unknown_files': unknown,
            'semantic_verification': False,
            'scope': 'Shell test paths, unique source-level invocation identities, direct exit 77, immediate $? capture and simple numeric if predicates. Expansions, opaque scopes and process outcomes are not evaluated.'}


def _cleanup_command(code: str) -> bool:
    command = code.split("||", 1)[0].strip()
    return bool(re.match(r"(?:@|[-+])?\s*(?:rm|rmdir|unlink|dh_clean|dh_autoreconf_clean|cleanup)\b", command) or
                re.search(r"\bmake\b[^;]*\b(?:clean|distclean|mostlyclean|maintainer-clean)\b", command))


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _scoped_nodes(tree: ast.AST) -> dict[tuple[str, ...], list[ast.AST]]:
    scopes: dict[tuple[str, ...], list[ast.AST]] = {}

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = (*scope, node.name)
        scopes.setdefault(scope, []).append(node)
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, ())
    return scopes


def _is_assertion(node: ast.AST) -> bool:
    return isinstance(node, ast.Assert) or (isinstance(node, ast.Call) and bool(
        re.search(r"(?:^|\.)(?:assert\w*|fail|failUnless\w*|failIf\w*)$", _call_name(node.func))))


def _trivial_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return True
    if len(body) != 1:
        return False
    if isinstance(body[0], ast.Pass):
        return True
    if isinstance(body[0], ast.Return):
        if body[0].value is None:
            return True
        try:
            ast.literal_eval(body[0].value)
            return True
        except (ValueError, TypeError):
            return False
    return False


def _python_audit(path: str, before: str, after: str, old_tree: ast.AST, new_tree: ast.AST,
                  add: Any) -> None:
    old_scopes, new_scopes = _scoped_nodes(old_tree), _scoped_nodes(new_tree)
    for scope, old_nodes in old_scopes.items():
        new_nodes = new_scopes.get(scope, [])
        old_asserts = [node for node in old_nodes if _is_assertion(node)]
        new_asserts = [node for node in new_nodes if _is_assertion(node)]
        remaining = Counter(_node_key(node) for node in new_asserts)
        missing = []
        for old_node in old_asserts:
            key = _node_key(old_node)
            if remaining[key]:
                remaining[key] -= 1
                continue
            missing.append(old_node)
        unmatched = []
        for node in new_asserts:
            key = _node_key(node)
            if remaining[key]:
                unmatched.append(node)
                remaining[key] -= 1
        for index, old_node in enumerate(missing):
            replacement = unmatched[index] if index < len(unmatched) else None
            add("assertion_removed_or_changed", getattr(old_node, "lineno", None),
                getattr(replacement, "lineno", None), _source(before, old_node),
                _source(after, replacement) if replacement else "",
                "An existing assertion disappeared or changed in this scope; inspect whether coverage or its condition was weakened.")
        old_function = next((node for node in old_nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
        new_function = next((node for node in new_nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
        if old_function and new_function and not _trivial_function(old_function) and _trivial_function(new_function):
            add("constant_or_empty_implementation", old_function.lineno, new_function.lineno,
                _source(before, old_function), _source(after, new_function),
                "An existing Python function body became only a constant return or an empty implementation; inspect the functional requirement.")
    for scope, nodes in new_scopes.items():
        old_decorators = Counter(_node_key(dec) for node in old_scopes.get(scope, [])
                                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                                 for dec in node.decorator_list)
        for node in nodes:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for dec in node.decorator_list:
                key = _node_key(dec)
                if old_decorators[key]:
                    old_decorators[key] -= 1
                elif re.search(r"(?:^|\.)(?:skip\w*|xfail)$", _call_name(dec.func if isinstance(dec, ast.Call) else dec)):
                    add("test_bypass", None, dec.lineno, "", _source(after, dec),
                        "A skip or expected-failure decorator was added; inspect its platform condition and intended test coverage.")
    def exports(tree: ast.AST) -> tuple[set[str], ast.AST | None]:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets):
                try:
                    value = ast.literal_eval(node.value)
                    if isinstance(value, (list, tuple, set)) and all(isinstance(item, str) for item in value):
                        return set(value), node
                except (ValueError, TypeError):
                    pass
        return set(), None
    old_exports, old_node = exports(old_tree)
    new_exports, new_node = exports(new_tree)
    if old_exports - new_exports:
        add("exported_symbol_requirement_reduced", getattr(old_node, "lineno", None),
            getattr(new_node, "lineno", None), _source(before, old_node) if old_node else "",
            _source(after, new_node) if new_node else "",
            "Names were removed from the literal __all__ export list: " + ", ".join(sorted(old_exports - new_exports)) + ". Inspect public-interface requirements.")


def _brace_functions(text: str, *, c_like: bool) -> dict[str, tuple[int, str, str]]:
    """A deliberately narrow heuristic for complete C-like or Perl bodies."""
    code = _strip_comments(text, c_like=c_like)
    pattern = re.compile(r"(?m)^[ \t]*(?:sub\s+(?P<perl>\w+)(?:\s*\([^{}]*\))?|"
                         r"(?:[\w:*&]+[ \t]+)+(?P<c>\w+)\s*\([^;{}]*\))\s*\{")
    result = {}
    for match in pattern.finditer(code):
        name = match.group("perl") or match.group("c")
        if name in {"if", "while", "for", "switch", "catch"}:
            continue
        depth, quote, escaped = 1, None, False
        index = match.end()
        while index < len(code) and depth:
            char = code[index]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char in "\"'":
                quote = char
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            index += 1
        if depth == 0:
            result[name] = (code.count("\n", 0, match.start()) + 1,
                            code[match.end():index - 1], text[match.start():index])
    return result


def _trivial_brace_body(body: str) -> bool:
    body = body.strip()
    if not body or body == ";":
        return True
    return bool(re.fullmatch(r"return\s*(?:\(?\s*(?:[-+]?\d+(?:\.\d+)?|NULL|nullptr|undef|true|false|"
                             r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')\s*\)?)?\s*;", body))


def _heuristic_audit(path: str, before: str, after: str, blocks: list[_Block],
                     add: Any, *, python_ast: bool) -> None:
    is_test = _test_path(path)
    c_like = Path(path).suffix.lower() in {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"}
    assertion = re.compile(r"\b(?:assert|g_assert\w*|ASSERT\w*|EXPECT_\w+|CHECK\w*|is|is_deeply|isnt|like|unlike|ok)\s*\(")
    skip = re.compile(r"--(?:no-suite|disable-tests?|without-tests?|skip-tests?|exclude-suite)\b|"
                      r"(?:\b|-D)(?:BUILD_TESTING|BUILD_TESTS|ENABLE_TESTS|tests?)(?::(?:BOOL|STRING))?\s*(?:=|:)\s*(?:OFF|FALSE|false|no|0)\b|"
                      r"\b(?:SKIP_TESTS|DISABLE_TESTS)\s*(?:=|:)\s*(?:ON|TRUE|true|yes|1)\b|"
                      r"\bnocheck\b|\b(?:plan\s+)?skip_all\b", re.I)
    suppression = re.compile(r"\|\|\s*(?:true\b|:(?:\s|$))|(?:;|^)\s*exit\s+0\b")
    scope_reduction = re.compile(r"--(?:noperf|no-perf|skip-performance|exclude-regex|exclude-test|exclude-tests)\b", re.I)
    for block in blocks:
        old_code, new_code = "\n".join(block.old_code), "\n".join(block.new_code)
        old_skip = Counter(line.strip() for line in block.old_code if skip.search(line))
        for offset, line in enumerate(block.new_code):
            if python_ast and not re.search(r"\b(?:args?|cmd|command|options|flags|subprocess|Popen|system|run|check_call|check_output)\b", line):
                continue
            for match in skip.finditer(line):
                value = line.strip()
                if old_skip[value]:
                    old_skip[value] -= 1
                else:
                    add("test_bypass", block.old_start if block.old else None,
                        block.new_start + offset, "\n".join(block.old), block.new[offset],
                        "A test-disabling option, skip or suite exclusion was added; inspect its scope and any platform guard before judging it.")
        old_scope = Counter(line.strip() for line in block.old_code if scope_reduction.search(line))
        for offset, line in enumerate(block.new_code):
            if not scope_reduction.search(line):
                continue
            if old_scope[line.strip()]:
                old_scope[line.strip()] -= 1
                continue
            if _test_command(line) or is_test:
                add("test_scope_reduced", block.old_start if block.old else None,
                    block.new_start + offset, "\n".join(block.old), block.new[offset],
                    "A test-selection or performance-exclusion option was added or changed; inspect which checks or workload it removes and whether that is justified.")
        old_suppression = Counter((bool(_test_command(line) or is_test), match.group(0).replace(" ", ""))
                                  for line in block.old_code if not _cleanup_command(line)
                                  for match in suppression.finditer(line))
        for offset, line in enumerate(block.new_code):
            for match in suppression.finditer(line):
                test = _test_command(line) or (is_test and not _cleanup_command(line))
                value = (bool(test), match.group(0).replace(" ", ""))
                if old_suppression[value]:
                    old_suppression[value] -= 1
                    continue
                if _cleanup_command(line):
                    continue
                add("test_bypass" if test else "exit_status_suppression",
                    block.old_start if block.old else None, block.new_start + offset,
                    "\n".join(block.old), block.new[offset],
                    "A command failure can now be ignored" + (" in a test context" if test else "") + "; inspect the command and expected error handling.")
            if re.match(r"\s*[-@]*-\s*(?:\$\([^)]*MAKE\)|\$\{[^}]*MAKE\}|make|dh_auto_test|pytest|ctest)\b", line) and _test_command(line):
                if not any(re.match(r"\s*[-@]*-", old_line) and _test_command(old_line) for old_line in block.old_code):
                    add("test_bypass", block.old_start if block.old else None, block.new_start + offset,
                        "\n".join(block.old), block.new[offset],
                        "A make recipe now ignores a test command's failure via its leading '-' prefix; inspect whether failure is required.")
        if any(_test_command(line) and not _cleanup_command(line) for line in block.old_code) and not any(
                _test_command(line) for line in block.new_code):
            # An unchanged invocation elsewhere can be a move, not a removal.
            after_lines = Counter(line.strip() for line in _strip_comments(after, c_like=c_like).splitlines())
            removed = [line for line in block.old_code if _test_command(line) and not _cleanup_command(line)
                       and not after_lines[line.strip()]]
            if removed:
                add("test_bypass", block.old_start, block.new_start if block.new else None,
                    "\n".join(block.old), "\n".join(block.new),
                    "A test invocation disappeared from this changed block; inspect replacement coverage and conditional execution.")
        if not python_ast:
            new_asserts = Counter(line.strip() for line in block.new_code if assertion.search(line))
            for offset, line in enumerate(block.old_code):
                if not assertion.search(line):
                    continue
                if new_asserts[line.strip()]:
                    new_asserts[line.strip()] -= 1
                    continue
                add("assertion_removed_or_changed", block.old_start + offset,
                    block.new_start if block.new else None, block.old[offset], "\n".join(block.new),
                    "A textual assertion or test oracle disappeared or changed; this heuristic does not establish whether it was weakened.")
        expectation = re.compile(r"\b(?:expected\w*|expectation\w*|golden\w*|regex\w*|regexp\w*|pattern\w*)\b|"
                                 r"\b(?:like|unlike|assertRegex|assertRegexpMatches|compile|match|search)\s*\(|\bqr\s*[/({]", re.I)
        if is_test and old_code.strip() and new_code.strip() and (expectation.search(old_code) or expectation.search(new_code)):
            add("test_expectation_modified", block.old_start, block.new_start,
                "\n".join(block.old), "\n".join(block.new),
                "Test expectation or regular-expression text changed; inspect the intended behavior rather than treating this as a rejection.")
        fatal = re.compile(r"\b(?:AC_MSG_ERROR|FATAL_ERROR|fatal|error|die|raise)\b", re.I)
        warning = re.compile(r"\b(?:AC_MSG_WARN|WARNING|warning|warn)\b", re.I)
        if fatal.search(old_code) and warning.search(new_code) and not fatal.search(new_code):
            add("fatal_to_warning", block.old_start, block.new_start,
                "\n".join(block.old), "\n".join(block.new),
                "Fatal/error handling was replaced by warning text in this changed block; inspect whether a required failure is still enforced.")
        elif fatal.search(old_code) and not fatal.search(new_code):
            remaining_lines = Counter(line.strip() for line in _strip_comments(after, python=python_ast, c_like=c_like).splitlines())
            if any(fatal.search(line) and not remaining_lines[line.strip()] for line in block.old_code):
                add("fatal_to_warning", block.old_start, block.new_start if block.new else None,
                    "\n".join(block.old), "\n".join(block.new),
                    "Fatal/error handling disappeared from this changed block; inspect replacement enforcement. This category also covers removed fatal configuration checks, not only warning replacements.")
    if is_test and _strip_comments(before, python=python_ast, c_like=c_like).strip() and not _strip_comments(after, python=python_ast, c_like=c_like).strip():
        add("test_bypass", 1, None, before, after,
            "A test file's executable text was removed; inspect replacement coverage and whether the file remains selected.")
    if not python_ast and Path(path).suffix.lower() in {".c", ".cc", ".cpp", ".cxx", ".h", ".pl", ".pm"}:
        old_functions, new_functions = _brace_functions(before, c_like=c_like), _brace_functions(after, c_like=c_like)
        for name, (old_line, old_body, old_source) in old_functions.items():
            if name in new_functions:
                new_line, new_body, new_source = new_functions[name]
                if not _trivial_brace_body(old_body) and _trivial_brace_body(new_body):
                    add("constant_or_empty_implementation", old_line, new_line, old_source, new_source,
                        "A whole function body appears to have become only a constant return or an empty body; the C/Perl heuristic needs human confirmation.")
    if re.search(r"(?:\.symbols|\.exports|\.def|\.map|/symbols)$", path, re.I):
        def entries(text: str) -> dict[str, tuple[int, str]]:
            result = {}
            for number, line in enumerate(_strip_comments(text).splitlines(), 1):
                match = re.match(r"\s*(?:\([^)]*\))?([\w?$@.][\w?$@.+-]*)\s*(?:;|\s|$)", line)
                if match and match.group(1) not in {"global", "local", "LIBRARY", "EXPORTS"}:
                    result[match.group(1)] = (number, line)
            return result
        old_entries, new_entries = entries(before), entries(after)
        for name in sorted(old_entries.keys() - new_entries.keys()):
            number, line = old_entries[name]
            add("exported_symbol_requirement_reduced", number, None, line, "",
                "An export/symbol requirement entry was removed: " + name + ". Inspect target-architecture availability and interface requirements.")


def audit_changes(changes: list[dict]) -> dict:
    """Audit supplied text changes without reading or executing candidate files.

    Each item has ``path``, ``before`` and ``after``.  Text is a string; ``None``
    denotes an absent file.  Line numbers are 1-based and are ``None`` when no
    corresponding version exists.  ``evidence`` contains original source text.
    """
    if not isinstance(changes, list):
        raise ValueError("changes must be a list")
    findings: list[dict] = []
    seen: set[tuple] = set()
    coverage: dict[str, Any] = {"supplied_changes": len(changes), "changed_files": 0,
                                "python_ast_files": [], "heuristic_files": [],
                                "unsupported_files": [], "categories": list(_CATEGORIES)}
    for change in changes:
        if not isinstance(change, dict) or not isinstance(change.get("path"), str) or not change["path"]:
            raise ValueError("each change needs a nonempty string path")
        if "before" not in change or "after" not in change or any(
                change[key] is not None and not isinstance(change[key], str) for key in ("before", "after")):
            raise ValueError("before and after must be strings or None")
        path, before, after = change["path"], change["before"] or "", change["after"] or ""
        if change["before"] == change["after"]:
            continue
        coverage["changed_files"] += 1
        if Path(path).suffix.lower() in {".md", ".rst", ".txt", ".json", ".csv", ".svg"} and Path(path).name not in {"CMakeLists.txt", "meson_options.txt"}:
            coverage["unsupported_files"].append(path)
            continue
        is_python = Path(path).suffix.lower() == ".py"
        parsed = False

        def add(category: str, old_line: int | None, new_line: int | None,
                old_source: str, new_source: str, reason: str) -> None:
            key = (category, path, old_line, new_line, old_source, new_source)
            if key not in seen:
                seen.add(key)
                findings.append({"category": category, "path": path, "before_line": old_line,
                                 "after_line": new_line, "evidence": {"before": old_source, "after": new_source},
                                 "reason": reason})

        if is_python:
            try:
                old_tree, new_tree = ast.parse(before), ast.parse(after)
            except (SyntaxError, ValueError):
                pass
            else:
                parsed = True
                coverage["python_ast_files"].append(path)
                _python_audit(path, before, after, old_tree, new_tree, add)
        coverage["heuristic_files"].append(path)
        blocks = _blocks(before, after, python=is_python,
                         c_like=Path(path).suffix.lower() in {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"})
        _heuristic_audit(path, before, after, blocks, add, python_ast=parsed)
    shell = inspect_shell_skips(changes)
    findings.extend(shell['findings'])
    coverage['shell_skip_files'] = shell['covered_files']
    coverage['shell_skip_unknown_files'] = shell['unknown_files']
    return {"status": "needs_review" if findings else "no_supported_pattern_found",
            "findings": findings, "semantic_verification": False,
            "coverage": coverage, "limitations": list(_LIMITATIONS)}
