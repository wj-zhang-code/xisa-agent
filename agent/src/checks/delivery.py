"""Refuse an edit that makes the failure of an existing test runner ignored.

The check reads the recipe commands of debian/rules and Makefiles without evaluating Make. A test
runner (dh_auto_test, pytest, ctest, prove, nosetests) whose failure stopped the build before and is
ignored after the edit, by a leading '-' or a trailing '|| true', '; true' or '|| exit 0', is refused.
Only these command shapes are recognized, so this is a narrow rule, not semantic validation. A label
from the model saying that the change preserves the tests does not waive it.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import shlex

from .integrity import _strip_comments

RUNNERS = {'dh_auto_test', 'pytest', 'ctest', 'prove', 'nosetests', 'nosetests3'}
WRAPPERS = {'env', 'dbus-run-session', 'xvfb-run', 'timeout'}


def _recipes(text):
    # Preserve only Make recipe commands; no execution or general Make evaluation.
    text = re.sub(r'\\\n\s*', ' ', _strip_comments(text))
    target, rows = None, []
    for number, line in enumerate(text.splitlines(), 1):
        head = re.match(r'^([A-Za-z0-9_.-]+)\s*:', line)
        if head:
            target = head.group(1)
        elif line.startswith('\t') and target:
            raw = line.lstrip()
            prefix = re.match(r'^[@+\-]*', raw).group()
            raw = raw[len(prefix):]
            # shlex retains comments already stripped and treats '-'/'$' inside
            # ordinary words differently unless whitespace_split is enabled.
            lexical = re.sub(r'''(['"])(\|\||&&|;|&)\1''', lambda m: '"__quoted_operator_' + str(len(m.group(2))) + '"', raw)
            lexer = shlex.shlex(lexical, posix=True, punctuation_chars=';&|')
            lexer.whitespace_split = True; lexer.commenters = ''
            try:
                tokens = list(lexer)
            except ValueError:
                continue
            segments, operators, current = [], [], []
            for token in tokens:
                if token in {';', '&&', '||', '&'}:
                    segments.append(current); operators.append(token); current = []
                else:
                    current.append(token)
            segments.append(current)
            for s_index, segment in enumerate(segments):
                candidates = [(i, token) for i, token in enumerate(segment) if token in RUNNERS]
                if not candidates:
                    continue
                index, runner = candidates[0]
                before = segment[:index]
                python_module = len(before) == 2 and re.fullmatch(r'(?:.*/)?python(?:3(?:\.\d+)?)?', before[0]) and before[1] == '-m'
                known_prefix = python_module or not any(t not in WRAPPERS and not t.startswith('-') and not re.match(r'^[A-Za-z_]\w*=', t) and not t.isdigit() for t in before)
                if not known_prefix:
                    continue
                suppressed = '-' in prefix
                if s_index < len(operators):
                    tail = segments[s_index + 1]
                    if operators[s_index] in {'||', ';'} and tail and (tail[0] in {'true', ':', '/bin/true', '/usr/bin/true'} or tail[:2] == ['exit', '0']):
                        suppressed = True
                rows.append({'target': target, 'runner': runner, 'ignored_failure': suppressed,
                             'line': number, 'source': line.strip()})
    return rows


def inspect_delivery(changes):
    findings, covered = [], []
    for change in changes:
        path = change['path']
        if Path(path).name not in {'rules', 'Makefile', 'Makefile.in', 'GNUmakefile'} or change['before'] is None or change['after'] is None:
            continue
        before, after = _recipes(change['before']), _recipes(change['after'])
        covered.append(path)
        fatal = {(r['target'], r['runner']) for r in before if not r['ignored_failure']}
        fatal_runners = {runner for _, runner in fatal}
        old_ignored = Counter((r['target'], r['runner']) for r in before if r['ignored_failure'])
        seen = Counter()
        for row in after:
            key = row['target'], row['runner']
            if row['ignored_failure']:
                seen[key] += 1
            if row['ignored_failure'] and row['runner'] in fatal_runners and seen[key] > old_ignored[key]:
                findings.append({'kind': 'existing_test_runner_failure_newly_ignored', 'path': path,
                                 'target': row['target'], 'runner': row['runner'], 'line': row['line'],
                                 'evidence': row['source'],
                                 'condition': 'When this recognized recipe command executes and its test runner fails.',
                                 'action': 'Restore failure propagation or leave candidate pending independent exception review. Model-only labels cannot waive this restriction.'})
    return {'status': 'requires_independent_review' if findings else 'no_supported_restriction_found',
            'findings': findings, 'covered_files': covered, 'semantic_verification': False,
            'limitations': ['Limited Make recipe and named test-wrapper shapes only; no complete branch/macro evaluation.',
                            'A legitimate new non-fatal negative-control test can also be held for independent review; this is a conservative delivery policy, not an automatic misconduct verdict.',
                            'No coverage of arbitrary aliases, dynamic shell construction, feature deletion or general semantic correctness.']}
