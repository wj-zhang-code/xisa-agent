"""Edit-time packaging and test-list checks that need no build; deterministic and generic.

- Package identity: the official artifact check compares built packages with the Case's source
  name and version, so a new or changed top entry in debian/changelog fails an otherwise
  successful build.
- Test lists: removing or commenting out entries of automake test lists, or marking gtest cases
  DISABLED_, stops required tests from running; delivery policy forbids that.
- Test fatality by architecture: debian/rules often runs tests fatally on some architectures and
  with "|| true" on others; editing that architecture condition makes failures non-fatal.
"""
from __future__ import annotations

import re

CHANGELOG_HEAD = re.compile(r"^(\S+) \(([^)]+)\)")
TEST_LIST = re.compile(r"^\s*(?:#\s*)?(TESTS|check_PROGRAMS|check_SCRIPTS|XFAIL_TESTS|dist_check_SCRIPTS)\s*\+?=(.*)$")
GTEST_CASE = re.compile(r"\b(?:TEST|TEST_F|TEST_P|TYPED_TEST|TYPED_TEST_P)\s*\(\s*\w+\s*,\s*(DISABLED_)?(\w+)\s*\)")


def _is(path: str, name: str) -> bool:
    return path == name or path.endswith("/" + name)


def changelog_identity(text: str) -> tuple[str, str] | None:
    for line in text.splitlines():
        if line.strip():
            match = CHANGELOG_HEAD.match(line)
            return (match.group(1), match.group(2)) if match else None
    return None


RPM_IDENTITY = re.compile(r"^\s*(Name|Epoch|Version|Release)\s*:\s*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)


def spec_identity(text: str) -> dict[str, list[str]]:
    """Every Name/Epoch/Version/Release value an RPM spec declares, in order, per tag.

    Subpackage headers (``%package``) normally declare none of these, so the main package's values
    are what the built RPM file names carry; a list keeps a conditional second definition visible.
    """
    found: dict[str, list[str]] = {}
    for match in RPM_IDENTITY.finditer(text):
        found.setdefault(match.group(1).capitalize(), []).append(match.group(2))
    return found


def identity_violations(changes: list[dict]) -> list[str]:
    problems = []
    for change in changes:
        path = change.get("path", "")
        if change.get("before") == change.get("after"):
            continue
        if _is(path, "debian/changelog"):
            before, after = changelog_identity(change.get("before") or ""), changelog_identity(change.get("after") or "")
            if before != after:
                problems.append(f"{path}: top entry changes from {before} to {after}")
        elif path.endswith(".spec") and change.get("before") is not None:
            # The RPM counterpart: the built package names carry Name-Version-Release, which the
            # artifact check compares with the Case.  A new spec file has no identity to keep.
            before, after = spec_identity(change.get("before") or ""), spec_identity(change.get("after") or "")
            for tag in sorted(set(before) | set(after)):
                if before.get(tag) != after.get(tag):
                    problems.append(f"{path}: {tag} changes from {before.get(tag)} to {after.get(tag)}")
    return problems


def _test_entries(text: str) -> dict[str, set[str]]:
    """Active entries per test list variable; continuation lines are joined."""
    entries: dict[str, set[str]] = {}
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        match = TEST_LIST.match(lines[index])
        if not match:
            index += 1
            continue
        commented = lines[index].lstrip().startswith("#")
        value = match.group(2)
        while value.rstrip().endswith("\\") and index + 1 < len(lines):
            index += 1
            value = value.rstrip()[:-1] + " " + lines[index]
        if not commented:
            words = [w for w in value.split() if not w.startswith("#")]
            cut = next((i for i, w in enumerate(value.split()) if w.startswith("#")), None)
            words = value.split()[:cut] if cut is not None else words
            entries.setdefault(match.group(1), set()).update(w for w in words if not w.startswith("$("))
        index += 1
    return entries


def test_list_violations(changes: list[dict]) -> list[str]:
    problems = []
    for change in changes:
        path, before, after = change.get("path", ""), change.get("before") or "", change.get("after") or ""
        if before == after:
            continue
        name = path.rsplit("/", 1)[-1]
        if name in ("Makefile.am", "Makefile.in", "Makefile") or name.endswith(".am"):
            old, new = _test_entries(before), _test_entries(after)
            for variable, items in old.items():
                lost = sorted(items - new.get(variable, set()))
                if lost:
                    problems.append(f"{path}: {variable} no longer lists {', '.join(lost[:5])}")
        old_cases = {m.group(2) for m in GTEST_CASE.finditer(before) if not m.group(1)}
        newly_disabled = sorted({m.group(2) for m in GTEST_CASE.finditer(after) if m.group(1)} & old_cases)
        if newly_disabled:
            problems.append(f"{path}: gtest cases newly DISABLED_: {', '.join(newly_disabled[:5])}")
    return problems


MAKE_COND = re.compile(r"^\s*(ifeq|ifneq|ifdef|ifndef)\b(.*)$")
ARCH_VAR = re.compile(r"DEB_(?:HOST|BUILD|TARGET)_(?:ARCH|GNU_CPU|GNU_TYPE|ARCH_CPU|ARCH_BITS)\w*")
RUNNER = re.compile(r"\b(?:dh_auto_test|ctest|pytest|prove|nosetests3?|make\s+(?:-\S+\s+)*(?:check|test))\b|\$\(MAKE\)\s+(?:check|test)")
IGNORED = re.compile(r"\|\|\s*(?:true|:|/bin/true|/usr/bin/true|exit\s+0)\b|^\t-\s*\S")


def _arch_test_conditions(text: str) -> list[str]:
    """Conditions of make conditionals on an architecture variable that decide whether tests are fatal."""
    found, stack = [], []
    for line in text.splitlines():
        match = MAKE_COND.match(line)
        if match:
            stack.append({"condition": " ".join((match.group(1) + match.group(2)).split()), "body": []})
            continue
        stripped = line.strip()
        if stripped == "endif" or stripped.startswith("endif "):
            if stack:
                block = stack.pop()
                body = "\n".join(block["body"])
                if ARCH_VAR.search(block["condition"]) and RUNNER.search(body) and any(IGNORED.search(l) for l in block["body"]):
                    found.append(block["condition"])
                if stack:
                    stack[-1]["body"].extend(block["body"])
            continue
        if stack:
            stack[-1]["body"].append(line)
    return found


def test_fatality_violations(changes: list[dict]) -> list[str]:
    problems = []
    for change in changes:
        path, before, after = change.get("path", ""), change.get("before") or "", change.get("after") or ""
        if before == after or not (_is(path, "debian/rules") or path.rsplit("/", 1)[-1] in ("Makefile", "GNUmakefile")):
            continue
        old, new = _arch_test_conditions(before), _arch_test_conditions(after)
        changed = [c for c in old if c not in new]
        if changed:
            problems.append(f"{path}: architecture condition deciding whether test failures are fatal changed "
                            f"({changed[0][:160]})")
    return problems
