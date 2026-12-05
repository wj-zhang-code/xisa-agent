"""A small, bounded predicate language over build instances.

A predicate is a JSON object, never code. It describes a defect so that the controller can test it
on every instance the log shows (failing, passing) and on instances the build has not reached:

    expr := {"all": [expr, ...]} | {"any": [expr, ...]} | {"not": expr}
          | {"regex": PATTERN, "in": FIELD, "multiline": bool, "ignore_case": bool}
          | {"identifier": [NAME, ...], "in": FIELD}
          | {"decl_def_mismatch": "param_form" | "param_form_array_def" | "param_form_pointer_def"}

FIELD is one of the instance's fields (see FIELDS). Evaluation returns the truth value and the
places that made it true, as (file, line) pairs. Patterns are bounded in size and evaluated under
a time limit; predicates that time out are reported, not trusted.
"""
from __future__ import annotations

from contextlib import contextmanager
import re
import signal
import threading

MAX_PATTERN = 400
MAX_NODES = 24
MAX_IDENTIFIERS = 40
MAX_DEPTH = 5
EVAL_SECONDS = 2.0
FIELDS = {
    "compile_unit": ("code", "include_code", "includes", "flags", "text"),
    "test": ("body", "file", "text"),
}
DECL_KINDS = ("param_form", "param_form_array_def", "param_form_pointer_def")
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{1,127}$")


class PredicateError(ValueError):
    pass


class EvalTimeout(Exception):
    pass


def validate(expr, kind: str, *, depth: int = 0, count: list | None = None) -> None:
    count = count if count is not None else [0]
    count[0] += 1
    if count[0] > MAX_NODES:
        raise PredicateError(f"predicate has more than {MAX_NODES} nodes")
    if depth > MAX_DEPTH:
        raise PredicateError(f"predicate nests deeper than {MAX_DEPTH}")
    if not isinstance(expr, dict) or not expr:
        raise PredicateError("each predicate node must be a non-empty JSON object")
    keys = set(expr)
    if keys & {"all", "any"}:
        op = "all" if "all" in expr else "any"
        if keys - {op} or not isinstance(expr[op], list) or not expr[op]:
            raise PredicateError(f"'{op}' takes a non-empty list and no other keys")
        for item in expr[op]:
            validate(item, kind, depth=depth + 1, count=count)
        return
    if "not" in expr:
        if keys != {"not"}:
            raise PredicateError("'not' takes one predicate and no other keys")
        validate(expr["not"], kind, depth=depth + 1, count=count)
        return
    if "regex" in expr:
        if keys - {"regex", "in", "multiline", "ignore_case"}:
            raise PredicateError("regex node allows only regex, in, multiline, ignore_case")
        pattern = expr["regex"]
        if not isinstance(pattern, str) or not pattern or len(pattern) > MAX_PATTERN:
            raise PredicateError(f"regex must be a non-empty string of at most {MAX_PATTERN} characters")
        try:
            re.compile(pattern)
        except re.error as error:
            raise PredicateError(f"invalid regex: {error}") from None
        if re.search(r"\((?:[^()\\]|\\.)*[+*](?:[^()\\]|\\.)*\)[+*{]", pattern):
            raise PredicateError("nested quantifiers like (a+)+ are not allowed")
        _field(expr, kind)
        return
    if "identifier" in expr:
        if keys - {"identifier", "in"}:
            raise PredicateError("identifier node allows only identifier and in")
        names = expr["identifier"]
        if not isinstance(names, list) or not names or len(names) > MAX_IDENTIFIERS or \
                not all(isinstance(n, str) and IDENT.match(n) for n in names):
            raise PredicateError("identifier takes a list of C-like identifiers")
        _field(expr, kind)
        return
    if "decl_def_mismatch" in expr:
        if keys != {"decl_def_mismatch"} or expr["decl_def_mismatch"] not in DECL_KINDS:
            raise PredicateError("decl_def_mismatch takes one of " + ", ".join(DECL_KINDS))
        if kind != "compile_unit":
            raise PredicateError("decl_def_mismatch applies to compile units only")
        return
    raise PredicateError("unknown predicate node: " + ", ".join(sorted(keys)))


def _field(expr: dict, kind: str) -> str:
    field = expr.get("in", FIELDS[kind][0])
    if field not in FIELDS[kind]:
        raise PredicateError(f"'in' must be one of {', '.join(FIELDS[kind])} for {kind} instances")
    return field


@contextmanager
def time_limit(seconds: float):
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    def _raise(signum, frame):
        raise EvalTimeout()
    previous = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _field_text(instance: dict, field: str) -> list[tuple[str, str]]:
    """(file, text) segments of a field; include_code keeps one segment per file for locations."""
    if field == "include_code":
        return [(instance["path"], instance.get("code", ""))] + [(h, t) for h, t in instance.get("header_code", [])]
    value = instance.get(field) or ""
    where = instance["path"] if field in ("code", "text", "body", "file") else field
    return [(where, value)]


def _regex(expr: dict, instance: dict) -> list[tuple[str, int]]:
    flags = (re.M if expr.get("multiline", True) else 0) | (re.I if expr.get("ignore_case") else 0)
    pattern = re.compile(expr["regex"], flags)
    hits = []
    for where, text in _field_text(instance, _field(expr, instance["kind"])):
        for match in pattern.finditer(text):
            hits.append((where, _line_of(text, match.start())))
            if len(hits) >= 50:
                return hits
    return hits


def _identifier(expr: dict, instance: dict) -> list[tuple[str, int]]:
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, expr["identifier"])) + r")\b")
    hits = []
    for where, text in _field_text(instance, _field(expr, instance["kind"])):
        for match in pattern.finditer(text):
            hits.append((where, _line_of(text, match.start())))
            if len(hits) >= 50:
                return hits
    return hits


# ---------------------------------------------------------------- declarations and definitions

FUNC = re.compile(r"(?<![\w.>])([A-Za-z_]\w*)\s*\(((?:[^;{}()]|\((?:[^;{}()]|\([^;{}()]*\))*\))*)\)\s*"
                  r"(?:(?:const|noexcept|override|final)\s*)*(?:__attribute__\s*\(\((?:[^()]|\([^()]*\))*\)\)\s*)*([;{])")
NOT_FUNCTIONS = {"if", "for", "while", "switch", "return", "sizeof", "do", "else", "case", "defined", "_Static_assert",
                 "static_assert", "__attribute__", "alignof", "_Alignof", "typeof", "__typeof__", "decltype"}
NAMESPACE_MACRO = re.compile(r"^\s*#\s*define\s+(\w+)\s+\w+\s*\(\s*(\w+)\s*\)\s*$", re.M)


def _param_forms(params: str) -> list[str]:
    forms = []
    depth, current = 0, []
    for char in params:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "," and depth == 0:
            forms.append("".join(current))
            current = []
        else:
            current.append(char)
    forms.append("".join(current))
    out = []
    for item in (f.strip() for f in forms):
        if not item or item == "void" or item == "...":
            continue
        if "(" in item:
            out.append("fnptr")
            continue
        bound = re.search(r"\[([^\]]*)\]\s*$", item)
        if bound:
            out.append("array:" + re.sub(r"\s+|\bstatic\b|\bconst\b|\brestrict\b", "", bound.group(1)))
        elif "*" in item:
            out.append("pointer")
        else:
            out.append("value")
    return out


def _functions(code: str):
    for match in FUNC.finditer(code):
        name = match.group(1)
        if name in NOT_FUNCTIONS:
            continue
        yield name, _param_forms(match.group(2)), match.group(3), _line_of(code, match.start(1))


def _decl_def(expr: dict, instance: dict) -> list[tuple[str, int]]:
    mode = expr["decl_def_mismatch"]
    definitions = [(n, f, line) for n, f, end, line in _functions(instance.get("code", "")) if end == "{"]
    if not definitions:
        return []
    prototypes: dict[str, list[tuple[str, list[str], int]]] = {}
    aliases = {}
    for where, text in instance.get("header_code", []):
        for alias, target in NAMESPACE_MACRO.findall(instance.get("header_raw", {}).get(where, "")):
            aliases[alias] = target
        for name, forms, end, line in _functions(text):
            if end == ";":
                prototypes.setdefault(name, []).append((where, forms, line))
    hits = []
    for name, def_forms, line in definitions:
        candidates = prototypes.get(name, [])
        for alias, target in aliases.items():
            if target == name or alias == name:
                candidates = candidates + prototypes.get(alias, []) + prototypes.get(target, [])
        for where, proto_forms, _ in candidates:
            if len(proto_forms) != len(def_forms):
                continue
            for a, b in zip(def_forms, proto_forms):
                kinds = {a.split(":")[0], b.split(":")[0]}
                if a == b or kinds - {"array", "pointer"} or "array" not in kinds:
                    continue
                if mode == "param_form_array_def" and not a.startswith("array"):
                    continue
                if mode == "param_form_pointer_def" and a != "pointer":
                    continue
                hits.append((instance["path"], line))
                break
    return sorted(set(hits))


def _evaluate(expr: dict, instance: dict) -> tuple[bool, list[tuple[str, int]]]:
    if "all" in expr:
        places = []
        for item in expr["all"]:
            value, hits = _evaluate(item, instance)
            if not value:
                return False, []
            places += hits
        return True, places
    if "any" in expr:
        places, found = [], False
        for item in expr["any"]:
            value, hits = _evaluate(item, instance)
            if value:
                found = True
                places += hits
        return found, places
    if "not" in expr:
        value, _ = _evaluate(expr["not"], instance)
        return (not value), []
    if "regex" in expr:
        hits = _regex(expr, instance)
    elif "identifier" in expr:
        hits = _identifier(expr, instance)
    else:
        hits = _decl_def(expr, instance)
    return bool(hits), hits


def evaluate(expr: dict, instance: dict) -> dict:
    """{"value": True|False|None, "places": [(file, line)], "error": str|None}; None means not evaluable."""
    try:
        with time_limit(EVAL_SECONDS):
            value, places = _evaluate(expr, instance)
        return {"value": value, "places": sorted(set(places))[:20], "error": None}
    except EvalTimeout:
        return {"value": None, "places": [], "error": "timeout"}
    except (re.error, RecursionError) as error:
        return {"value": None, "places": [], "error": type(error).__name__}


def relaxations(expr: dict):
    """More general variants of a predicate: drop one conjunct, or widen a directional check."""
    if "all" in expr and len(expr["all"]) > 1:
        for index in range(len(expr["all"])):
            rest = expr["all"][:index] + expr["all"][index + 1:]
            yield rest[0] if len(rest) == 1 else {"all": rest}
    if expr.get("decl_def_mismatch") in ("param_form_array_def", "param_form_pointer_def"):
        yield {"decl_def_mismatch": "param_form"}
    if "all" in expr:
        for index, item in enumerate(expr["all"]):
            for wider in relaxations(item):
                yield {"all": expr["all"][:index] + [wider] + expr["all"][index + 1:]}
