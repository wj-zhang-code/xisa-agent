"""Line-level presence of C/C++ source under a platform: which lines the preprocessor keeps on an arch.

Each line gets a presence value True / False / None for one architecture. #define and #undef inside the
file update the macro table only when they occur in a region that is present (True); defines in unknown
regions make the macro unknown. Includes are not followed (headers are scanned on their own).
"""
from __future__ import annotations

import re

DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif|define|undef)\b(.*)$")


def _join_continuations(lines):
    out, buf, start = [], "", 0
    for i, line in enumerate(lines):
        if not buf:
            start = i
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        out.append((start, i, buf + line))
        buf = ""
    if buf:
        out.append((start, len(lines) - 1, buf))
    return out


def presence(text: str, evaluator_factory, with_branches: bool = False):
    """Return one presence value per line of `text` (and, with `with_branches`, per line the tuple of local
    branch values of its enclosing conditionals, innermost last)."""
    lines = text.split("\n")
    result = [True] * len(lines)
    branches = [()] * len(lines)
    local = []
    ev = evaluator_factory()
    # stack entries: (parent_presence, branch_taken_value, current_presence)
    stack = []
    current = True
    for start, end, logical in _join_continuations(lines):
        m = DIRECTIVE.match(logical)
        if not m:
            for i in range(start, end + 1):
                result[i] = current
                branches[i] = tuple(local)
            continue
        kind, rest = m.group(1), m.group(2).strip()
        rest = re.sub(r"/\*.*?\*/|//.*$", "", rest).strip()
        for i in range(start, end + 1):
            result[i] = current
        def cond(expr):
            try:
                v = ev.expr(expr)
            except Exception:
                return None
            return None if v is None else bool(v)
        if kind in ("if", "ifdef", "ifndef"):
            if kind == "if":
                value = cond(rest)
            else:
                name = rest.split()[0] if rest else ""
                d = ev.defined(name)
                value = None if d is None else (bool(d) if kind == "ifdef" else not d)
            parent = current
            stack.append([parent, value])           # value: True/False/None of "some earlier branch taken"
            current = _and(parent, value)
            local.append(value)
        elif kind == "elif":
            if not stack:
                continue
            parent, taken = stack[-1]
            value = cond(rest)
            this = _and(_not(taken), value)
            stack[-1][1] = _or(taken, value)
            current = _and(parent, this)
            if local:
                local[-1] = this
        elif kind == "else":
            if not stack:
                continue
            parent, taken = stack[-1]
            stack[-1][1] = True
            current = _and(parent, _not(taken))
            if local:
                local[-1] = _not(taken)
        elif kind == "endif":
            if stack:
                current = stack.pop()[0]
            if local:
                local.pop()
        elif kind in ("define", "undef"):
            name_m = re.match(r"([A-Za-z_]\w*)(\([^)]*\))?\s*(.*)$", rest)
            if not name_m:
                continue
            name, fn, body = name_m.group(1), name_m.group(2), name_m.group(3).strip()
            if current is True:
                if kind == "define" and not fn:
                    ev.macros[name] = body or "1"
                elif kind == "define":
                    ev.macros[name] = "__fn__"
                else:
                    ev.macros.pop(name, None)
            elif current is None:
                ev.macros.pop(name, None)       # becomes unknown: neither known defined nor known false
    return (result, branches) if with_branches else result


def differs(bt: tuple, bs: tuple) -> bool:
    """True when some enclosing conditional of a line takes a known different branch on the two platforms."""
    return any(a is not None and b is not None and a != b for a, b in zip(bt, bs))


def _not(v):
    return None if v is None else not v


def _and(a, b):
    if a is False or b is False:
        return False
    if a is None or b is None:
        return None
    return True


def _or(a, b):
    if a is True or b is True:
        return True
    if a is None or b is None:
        return None
    return False
