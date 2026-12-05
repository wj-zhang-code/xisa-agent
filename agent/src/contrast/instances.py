"""Instances of the failing build step, read from the target failure log.

A build log is a partial execution on the target architecture. Inside the step that failed, the
log usually shows instances of the same kind that failed (compile units with errors, failing
tests, disappeared symbols) and instances that passed (units compiled cleanly, tests that passed,
symbols that matched). Instances after the failure point never ran. This module extracts these
groups mechanically; it labels nothing as a root cause.
"""
from __future__ import annotations

from collections import OrderedDict
import os
import re

HEAD_BYTES = 8 << 20
TAIL_BYTES = 32 << 20
SCAN_BACK = 20000
OBS_PREFIX = re.compile(r"^\[\s*\d+s\] ")

SRC = r"(?:c|cc|cpp|cxx|C|c\+\+|m|mm|f|f90|F90|f95|f03|F|S|s|cu|vala|pyx)"
HDR = r"(?:h|hh|hpp|hxx|H|inl|tcc|ipp|inc)"
COMPILE_ERROR = re.compile(r"(?:^|\s)((?:/<<\w+>>/)?[^\s:'\"()]+?\.(?:" + SRC + "|" + HDR + r")):(\d+)(?::\d+)?: (?:fatal )?error\b")
WARN_AS_ERROR = re.compile(r"\[-Werror(?:=([\w+=-]+))?\]")
COMPILER = re.compile(r"(?:^|[\s/'\"])(?:[\w.+-]*-linux-gnu-)?(?:gcc|g\+\+|cc|c\+\+|clang|clang\+\+|gfortran|mpicc|mpicxx|"
                      r"mpif90|nvcc|f95)(?:-\d+(?:\.\d+)*)?(?=\s)")
SRC_TOKEN = re.compile(r"(?:^|\s)['\"]?([^\s'\"]+?\." + SRC + r")['\"]?(?=\s|$)")
UNIT_PROGRESS = (
    re.compile(r"Building (?:C|CXX|Fortran|ASM|CUDA|OBJC|OBJCXX) object \S*?([^\s]+?\." + SRC + r")\.o\b"),
    re.compile(r"^\[\d+/\d+\] (?:Compiling|Building) \w+(?:\+\+)? object \S*?([^\s]+?\." + SRC + r")\.o\b"),
    re.compile(r"^\s+(?:CC|CXX|FC|F77|CCAS|CPPAS|OBJC)\s+(\S+?)\.(?:l?o)\s*$"),
)
NINJA = re.compile(r"^\[(\d+)/(\d+)\] ")
FAILED_TARGET = re.compile(r"^FAILED: \S*?([^\s]+?\." + SRC + r")\.o\b")
MAKE_TARGET = re.compile(r"\*\*\* \[[^\]]*?:\d+: ([^\s\]]+?\." + SRC + r")\.o\] Error")
SYMBOLS_ERROR = re.compile(r"dpkg-gensymbols: (?:warning|error): some (?:new )?symbols")
SYMBOLS_FILE = re.compile(r"doesn't match completely (\S+)")
# (pattern, verdict group, name group, pass verdicts, skip verdicts)
TEST_LINES = (
    (re.compile(r"^(PASS|FAIL|XFAIL|XPASS|ERROR|SKIP): (\S.*)$"), 1, 2, {"PASS", "XFAIL"}, {"SKIP"}),
    (re.compile(r"Test +#\d+: (\S+) .*?(Passed|\*\*\*Failed|\*\*\*Exception|\*\*\*Timeout|\*\*\*Not Run|Failed)\b"), 2, 1,
     {"Passed"}, {"***Not Run"}),
    (re.compile(r"^\s*--- (PASS|FAIL|SKIP): (\S+)"), 1, 2, {"PASS"}, {"SKIP"}),
    (re.compile(r"^test (\S.*?) \.\.\. (ok|FAILED|failed|ignored)\s*$"), 2, 1, {"ok"}, {"ignored"}),
    (re.compile(r"^(\S+ \(\S+\)) \.\.\. (ok|FAIL|ERROR|skipped.*|expected failure)\s*$"), 2, 1, {"ok", "expected failure"}, set()),
    (re.compile(r"^(\S+::\S+) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b"), 2, 1, {"PASSED", "XFAIL"}, {"SKIPPED"}),
    (re.compile(r"^\s*\d+/\d+ +(\S.*?)\s+(OK|FAIL|TIMEOUT|EXPECTEDFAIL|UNEXPECTEDPASS|SKIP)\s"), 2, 1, {"OK", "EXPECTEDFAIL"}, {"SKIP"}),
    (re.compile(r"^(\S+:\S+)\s+->\s+(passed|failed|broken|skipped|expected_failure)\b"), 2, 1, {"passed", "expected_failure"}, {"skipped"}),
    (re.compile(r"^(t/\S+\.t) \.+ (ok|Failed|Dubious|skipped)"), 2, 1, {"ok"}, {"skipped"}),
)
STEP = re.compile(r"^\s*(dh_[a-z_]+)\b|^\s*debian/rules\s+(\S+)\s*$|^\s*(?:/usr/bin/)?make -f debian/rules\d? (\S+)")
FATAL = (re.compile(r"^(dh_[a-z_]+): error: "), re.compile(r"make(?:\[\d+\])?: \*\*\* \[debian/rules[^\]]*\] "))
FATAL_FALLBACK = (re.compile(r"^dpkg-buildpackage: error: "), re.compile(r"^E: Build failure"))
RULES_CALL = re.compile(r"^\s*(?:fakeroot\s+)?debian/rules\s+(binary(?:-arch|-indep)?|build(?:-arch|-indep)?)\s*$")
BUILD_COMMAND = re.compile(r"^Command: dpkg-buildpackage .*?\s-([bBAS])\b")
LINK_ERROR = re.compile(r"undefined reference to|relocation R_\S+ against|can not be used when making a (?:shared|PIE) object|"
                        r"collect2: error: ld returned|ld(?:\.\w+)?: (?:error|cannot find)")


def read_log(path) -> list[str]:
    size = os.path.getsize(path)
    with open(path, "rb") as stream:
        if size <= HEAD_BYTES + TAIL_BYTES:
            raw = stream.read()
        else:
            raw = stream.read(HEAD_BYTES) + b"\n"
            stream.seek(size - TAIL_BYTES)
            raw += stream.read()
    return [OBS_PREFIX.sub("", line) for line in raw.decode("utf-8", "replace").splitlines()]


def _first_fatal(lines: list[str]) -> int | None:
    found = [next((i for i, line in enumerate(lines) if rx.search(line)), None) for rx in FATAL]
    found = [i for i in found if i is not None]
    if found:
        return min(found)
    for rx in FATAL_FALLBACK:
        for i, line in enumerate(lines):
            if rx.search(line):
                return i
    return None


def _strip_build_dir(path: str) -> str:
    path = re.sub(r"(?:^|/)CMakeFiles/[^/]+\.dir/", "/", path).lstrip("/") if "CMakeFiles/" in path else path
    path = re.sub(r"(?:^|/)[^/]+\.p/", "/", path).lstrip("/") if ".p/" in path else path
    path = re.sub(r"^/<<\w+>>/[^/]*?/", "", path)
    path = re.sub(r"^/<<\w+>>/", "", path)
    path = re.sub(r"^/usr/src/packages/BUILD/", "", path)
    return re.sub(r"^(?:\.\./)+|^\./", "", path)


def _unit_of(line: str) -> str | None:
    for rx in UNIT_PROGRESS:
        match = rx.search(line)
        if match:
            return _strip_build_dir(match.group(1))
    if " -c " in line + " " and COMPILER.search(line):
        tokens = [t for t in (m.group(1) for m in SRC_TOKEN.finditer(line)) if not t.startswith("-")]
        if tokens:
            return _strip_build_dir(tokens[-1])
    return None


def build_scope(lines: list[str]) -> str:
    calls = {m.group(1) for line in lines for m in [RULES_CALL.match(line)] if m}
    flags = {m.group(1) for line in lines for m in [BUILD_COMMAND.match(line)] if m}
    if calls & {"binary", "build"} or "b" in flags:
        return "full"
    if any(c.endswith("-arch") for c in calls) or "B" in flags:
        return "arch_only"
    return "unknown"


def _compile_instances(lines, start, fatal):
    errors = OrderedDict()
    for line in lines[start:fatal + 1]:
        match = COMPILE_ERROR.search(line)
        if match:
            path = _strip_build_dir(match.group(1))
            entry = errors.setdefault(path, {"path": path, "lines": [], "warnings": set(), "messages": []})
            entry["lines"].append(int(match.group(2)))
            warn = WARN_AS_ERROR.search(line)
            if warn and warn.group(1):
                entry["warnings"].add(warn.group(1).rstrip("="))
            if len(entry["messages"]) < 3:
                entry["messages"].append(line.strip()[:240])
    if not errors:
        return None
    failed_units = {_strip_build_dir(m.group(1)) for line in lines[start:fatal + 1]
                    for m in [FAILED_TARGET.match(line) or MAKE_TARGET.search(line)] if m}
    compiled, total, done = OrderedDict(), None, 0
    for line in lines[:fatal + 1]:
        unit = _unit_of(line)
        if unit:
            compiled.setdefault(unit, None)
        ninja = NINJA.match(line)
        if ninja:
            done, total = max(done, int(ninja.group(1))), int(ninja.group(2))
    failing = [e for e in errors.values()]
    fail_names = {os.path.basename(e["path"]) for e in failing} | {os.path.basename(u) for u in failed_units}
    passed = [u for u in compiled if os.path.basename(u) not in fail_names]
    return {"kind": "compile",
            "failing": [{"id": e["path"], "lines": e["lines"][:8], "warnings": sorted(e["warnings"]), "messages": e["messages"]}
                        for e in failing],
            "failing_units": sorted(failed_units),
            "passing": [{"id": u} for u in passed],
            "unreached_count": (total - done) if total else None}


def _test_instances(lines, start, fatal):
    verdicts = OrderedDict()
    for line in lines[start:fatal + 1]:
        for rx, vg, ng, ok, skip in TEST_LINES:
            match = rx.search(line)
            if match:
                verdict, name = match.group(vg), (match.group(ng) or "").strip()
                if verdict in skip or verdict.startswith("skipped") or not name:
                    break
                outcome = "pass" if verdict in ok else "fail"
                if verdicts.get(name) != "fail":
                    verdicts[name] = outcome
                break
    if not verdicts:
        return None
    return {"kind": "test",
            "failing": [{"id": n} for n, v in verdicts.items() if v == "fail"],
            "passing": [{"id": n} for n, v in verdicts.items() if v == "pass"],
            "unreached_count": None}


def _symbol_instances(lines, start, fatal):
    at = next((i for i in range(start, fatal + 1) if SYMBOLS_ERROR.search(lines[i])), None)
    if at is None:
        return None
    target = next((m.group(1) for line in lines[at:at + 4] for m in [SYMBOLS_FILE.search(line)] if m), None)
    failing, passing, started = [], [], False
    for line in lines[at:fatal + 1]:
        if line.startswith("+++ "):
            started = True
            continue
        if not started or line.startswith(("@@", "--- ")):
            continue
        if line.startswith(" "):
            passing.append({"id": line.strip().split()[0]})
        elif line.startswith("-"):
            failing.append({"id": line[1:].strip().split()[0], "change": "disappeared"})
        elif line.startswith("+"):
            text = line[1:].strip()
            if text.startswith("#MISSING"):
                continue
            failing.append({"id": text.split()[0], "change": "new"})
        elif line.strip():
            break
    return {"kind": "symbols", "symbols_file": _strip_build_dir(target or ""), "failing": failing, "passing": passing,
            "unreached_count": None}


def failing_step(log_path) -> dict:
    """The first fatal step of the log and its failing, passing and unreached instances."""
    lines = read_log(log_path)
    scope = build_scope(lines)
    fatal = _first_fatal(lines)
    if fatal is None:
        return {"kind": "none", "scope": scope, "failing": [], "passing": []}
    step, start = None, max(0, fatal - SCAN_BACK)
    for i in range(fatal - 1, max(0, fatal - SCAN_BACK), -1):
        match = STEP.match(lines[i])
        if match:
            step, start = match.group(1) or match.group(2) or match.group(3), i
            break
    direct = FATAL[0].search(lines[fatal])
    if direct:
        step = direct.group(1)
    result = (_symbol_instances(lines, start, fatal) or _compile_instances(lines, start, fatal)
              or _test_instances(lines, start, fatal))
    if result is None:
        kind = "link" if any(LINK_ERROR.search(l) for l in lines[start:fatal + 1]) else "other"
        result = {"kind": kind, "failing": [], "passing": [], "unreached_count": None}
    result.update(step=step, scope=scope, fatal_line=fatal + 1, step_start_line=start + 1)
    result["calibratable"] = bool(result["failing"]) and len(result["passing"]) >= 2
    return result
