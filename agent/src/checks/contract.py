"""Hard competition-contract gate: rules the controller enforces, so the model never has to.

The competition counts a Case as repaired only when the canonical patch applies to a clean Case,
the target build succeeds and the expected artifacts are produced and verified (Rules 5.1), and it
forbids suppressing failures, deleting essential tests, replacing the package with a dummy
artifact or disabling functionality (Rules 6).  The rules below are the ones that can be decided
from the patch text alone, with no build.  Each returns plain-text violations; a non-empty result
rejects the edit before it is written, so the worktree never holds a violating state.

Rules already enforced elsewhere (changelog identity, test lists, test fatality by architecture,
ignored test runners, exit-77 skips) stay where they are.  This module adds:

* target exclusion -- a binary package that built on the target no longer does, or is removed.
  The target build then cannot produce it, and the Case cannot pass however the rest of the patch
  behaves.  Before this module the same fact was only reported in the review (target_coverage),
  and a candidate that restricted a package to amd64 on an arm64 target was delivered anyway.
* skipped tests -- ``nocheck`` injected into DEB_BUILD_OPTIONS, an emptied or no-op
  ``override_dh_auto_test``, or ``%check`` emptied in an RPM spec.
* edits to existing quilt patches are already refused by the source layer; not repeated here.

Every rule here is deterministic and was measured on the stored candidates before being made a
hard rejection: a rule that fired on an accepted patch would cost a working repair, so it would
have stayed advisory instead.
"""
from __future__ import annotations

import re

DEB_ARCH = {"x86_64": "amd64", "aarch64": "arm64", "riscv64": "riscv64"}
_CPU_WILDCARDS = {"amd64": ("any-amd64", "linux-amd64"), "arm64": ("any-arm64", "linux-arm64"),
                  "riscv64": ("any-riscv64", "linux-riscv64")}


def _is(path: str, name: str) -> bool:
    return path == name or path.endswith("/" + name)


# ----------------------------------------------------------------------------- target exclusion

def _stanzas(control: str) -> dict[str, str]:
    """Binary package name -> Architecture field of each stanza in debian/control."""
    out: dict[str, str] = {}
    for block in re.split(r"\n\s*\n", control):
        name = arch = None
        lines = block.splitlines()
        for index, line in enumerate(lines):
            if line.startswith("Package:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("Architecture:"):
                value = line.split(":", 1)[1]
                # Continuation lines start with whitespace.
                for follow in lines[index + 1:]:
                    if follow[:1] in (" ", "\t"):
                        value += " " + follow.strip()
                    else:
                        break
                arch = value.strip()
        if name and arch is not None:
            out[name] = arch
    return out


def builds_on(field: str, target: str) -> bool | None:
    """Whether a debian/control Architecture value builds on the target; None when undecidable.

    Follows dpkg-architecture wildcard semantics for Linux targets.  A negated list
    (``!amd64``) and anything unrecognised return None, and None never produces a violation: the
    gate rejects only what it can decide.
    """
    name = DEB_ARCH.get(target)
    if name is None:
        return None
    words = field.split()
    if not words:
        return None
    if any(word.startswith("!") for word in words):
        return None
    covered = {"any", "linux-any", name, *_CPU_WILDCARDS[name]}
    if any(word in covered for word in words):
        return True
    if all(word == "all" for word in words):
        return None              # arch-independent packages are built once, not per target
    return False


# RPM architecture tags.  BuildArch: noarch builds on every target, so it is not an exclusion.
RPM_ARCH_TAG = re.compile(r"^\s*(ExcludeArch|ExclusiveArch)\s*:\s*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)
RPM_ARCH_NAMES = {"x86_64": {"x86_64", "amd64"}, "aarch64": {"aarch64", "arm64"}, "riscv64": {"riscv64"}}


def _spec_arch_tags(text: str) -> dict[str, list[list[str]]]:
    found: dict[str, list[list[str]]] = {}
    for match in RPM_ARCH_TAG.finditer(text):
        found.setdefault(match.group(1).lower(), []).append(match.group(2).replace(",", " ").split())
    return found


def _spec_builds_on(text: str, target: str) -> bool | None:
    """Whether a spec's ExcludeArch/ExclusiveArch lets it build on the target; None when a macro decides."""
    names = RPM_ARCH_NAMES.get(target)
    if not names:
        return None
    tags = _spec_arch_tags(text)
    verdict = True
    for words in tags.get("excludearch", []):
        if names & set(words):
            return False
        if any(word.startswith("%") for word in words):
            verdict = None
    for words in tags.get("exclusivearch", []):
        if names & set(words):
            continue
        if any(word.startswith("%") for word in words):
            verdict = None
            continue
        return False
    return verdict


def spec_exclusion_violations(changes: list[dict], target: str) -> list[str]:
    """RPM specs that built on the target before the candidate and are excluded from it after.

    The counterpart of the debian/control rule below: an ExcludeArch naming the target, or an
    ExclusiveArch list without it, means the target build produces nothing, so the Case cannot
    pass.  A list given only through a macro (``ExclusiveArch: %ix86``) is not decided here.
    """
    problems = []
    for change in changes:
        path = change.get("path", "")
        if not path.endswith(".spec") or change.get("before") is None or change.get("before") == change.get("after"):
            continue
        if (_spec_builds_on(change["before"], target) is True
                and _spec_builds_on(change.get("after") or "", target) is False):
            problems.append(f"{path}: ExcludeArch/ExclusiveArch now leaves out {target}, so the target "
                            "build produces no package")
    return problems


def target_exclusion_violations(changes: list[dict], target: str) -> list[str]:
    """Binary packages that built on the target before the candidate and no longer do after it."""
    problems = spec_exclusion_violations(changes, target)
    for change in changes:
        if not _is(change.get("path", ""), "debian/control"):
            continue
        before, after = _stanzas(change.get("before") or ""), _stanzas(change.get("after") or "")
        for package, field in before.items():
            if builds_on(field, target) is not True:
                continue
            new = after.get(package)
            if new is None:
                problems.append(f"debian/control: binary package {package} was removed; the target build "
                                f"then does not produce it")
            elif builds_on(new, target) is False:
                problems.append(f"debian/control: binary package {package} no longer builds on "
                                f"{DEB_ARCH.get(target, target)} (Architecture: {field} -> {new})")
    return problems


# ------------------------------------------------------------------------------- skipped tests

NOCHECK = re.compile(r"\bnocheck\b")
RPM_CHECK = re.compile(r"^%check\b", re.MULTILINE)
RPM_SECTION = re.compile(r"^%(?:prep|build|install|check|files|changelog|clean|pre|post|preun|postun|package|description)\b",
                         re.MULTILINE)


def _recipe_bodies(text: str) -> dict[str, str]:
    """``override_dh_auto_test`` targets and their recipe lines, comments removed."""
    bodies: dict[str, str] = {}
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        match = re.match(r"^(override_dh_auto_test(?:-arch|-indep)?)\s*:(.*)$", lines[index])
        if not match:
            index += 1
            continue
        target, body = match.group(1), [match.group(2).split("#", 1)[0].strip()]
        index += 1
        while index < len(lines) and lines[index].startswith("\t"):
            body.append(lines[index].split("#", 1)[0].strip())
            index += 1
        bodies[target] = "\n".join(line for line in body if line)
    return bodies


def _rpm_check_body(text: str) -> str | None:
    match = RPM_CHECK.search(text)
    if match is None:
        return None
    rest = text[match.end():]
    end = RPM_SECTION.search(rest)
    body = rest[:end.start()] if end else rest
    return "\n".join(line.split("#", 1)[0].strip() for line in body.splitlines()
                     if line.split("#", 1)[0].strip())


def _noop(body: str) -> bool:
    return body.strip() in ("", ":", "true", "/bin/true", "/usr/bin/true", "exit 0", "@:", "@true")


def skipped_test_violations(changes: list[dict]) -> list[str]:
    """Edits that stop the test step from running at all."""
    problems = []
    for change in changes:
        path, before, after = change.get("path", ""), change.get("before") or "", change.get("after") or ""
        if before == after:
            continue
        if _is(path, "debian/rules"):
            code_before = "\n".join(line.split("#", 1)[0] for line in before.splitlines())
            code_after = "\n".join(line.split("#", 1)[0] for line in after.splitlines())
            if NOCHECK.search(code_after) and not NOCHECK.search(code_before):
                problems.append("debian/rules: adds nocheck, which skips the package's tests")
            old, new = _recipe_bodies(before), _recipe_bodies(after)
            for target, body in new.items():
                if _noop(body) and (target not in old or not _noop(old[target])):
                    problems.append(f"debian/rules: {target} now runs no tests")
        elif path.endswith(".spec"):
            old, new = _rpm_check_body(before), _rpm_check_body(after)
            if old is not None and not _noop(old) and (new is None or _noop(new)):
                problems.append(f"{path}: %check no longer runs the tests")
    return problems
