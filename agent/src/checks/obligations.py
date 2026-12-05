"""Build-free verification obligations for a candidate, and the build's environment requirements.

The target build cannot run inside the Agent, and its log shows only the first failure. These
checks read the current worktree, the edits and the original log, and report concrete
violations with evidence. Absence of a finding means "not shown", never "verified".

- frontier: in directories of files that failed, sources the log never reached; for diagnostic
  classes with a static probe, unedited instances of the same defect.
- later steps: debian/rules steps that run after the failing step, with setuptools commands that
  the logged setuptools version no longer provides.
- consistency: an ISA extension removed from flags while sources still use it; a method called on
  a Meson dependency object that Meson does not define.
- environment: commands in the build that need network access or a configured apt archive, which
  an offline target build does not have.
"""
from __future__ import annotations

import os
from pathlib import Path
import re

SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".S", ".s", ".f90", ".F90", ".rs", ".go")
SKIP_DIRS = {".pc", ".git", ".bb-src"}
MAX_FILES = 6000
MAX_BYTES = 1_000_000

EXTENSIONS = {
    "dotprod": r"\b[us]dot\b|\bvdotq?_",
    "i8mm": r"\b(?:us|s|u)mmla\b|\bvmmlaq_|\bvusdotq?_",
    "sve2": r"\bsv[a-z0-9_]+\(|\bwhilelo\b|\bptrue\b",
    "sve": r"\bsv[a-z0-9_]+\(|\bwhilelo\b|\bptrue\b",
    "crc": r"\bcrc32c?[bhwx]\b|__crc32",
    "crypto": r"\baes[ed]\b|\bvaeseq_|\bsha256h\b",
    "avx2": r"_mm256_",
    "avx512f": r"_mm512_",
    "fma": r"_mm256?_fn?m(?:add|sub)",
}
FLAG_TOKEN = re.compile(r"(?:-march=\S*?\+|\+)([a-z0-9.]+)|-m(avx2|avx512f|fma)\b")
MESON_DEPENDENCY_METHODS = {
    "as_link_whole", "as_shared", "as_static", "as_system", "found", "get_configtool_variable",
    "get_pkgconfig_variable", "get_variable", "include_type", "name", "partial_dependency",
    "type_name", "version"}
ARRAY_DECL = re.compile(r"\b(\w+)\s*\(([^;{)]*\[[^\]]*\][^;{)]*)\)\s*;")
FUNC_DEF = re.compile(r"\b(\w+)\s*\(([^;{)]*)\)\s*\{")
# setuptools commands removed upstream: name -> first setuptools major version without it.
SETUPTOOLS_REMOVED = {"build_sphinx": 60, "upload_docs": 69, "test": 72, "easy_install": 80}
NETWORK = re.compile(r"\b(?:wget|curl)\s+\S*https?://|\bgit\s+clone\s+\S*://"
                     r"|\burlopen\(|\brequests\.get\(|\bapt(?:-get)?\s+(?:install|download|source)\b|\bapt\.Cache\(")
QUOTED = re.compile(r"^\s*(?:@?-?\s*)?(?:echo|printf)\b")


def _walk(root: Path):
    count = 0
    for directory, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(names):
            path = Path(directory) / name
            if path.is_file() and not path.is_symlink():
                count += 1
                if count > MAX_FILES:
                    return
                yield path.relative_to(root).as_posix()


def _text(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            return stream.read(MAX_BYTES).decode("utf-8", "replace")
    except OSError:
        return ""


def _params(text: str) -> list[str]:
    return [p.strip() for p in text.split(",")]


def _array_mismatches(declarations: str, definitions: str) -> list[str]:
    declared = {m.group(1): _params(m.group(2)) for m in ARRAY_DECL.finditer(declarations)}
    found = []
    for match in FUNC_DEF.finditer(definitions):
        name = match.group(1)
        for decl, defn in zip(declared.get(name, []), _params(match.group(2))):
            if ("[" in decl) != ("[" in defn) and ("*" in defn or "*" in decl):
                found.append(name)
                break
    return found


def frontier(root: Path, log: str, edited: set[str], files: list[str]) -> list[str]:
    error_files = set()
    for match in re.finditer(r"([\w./+-]+\.(?:c|cc|cpp|cxx|h|hpp)):\d+:\d+: (?:fatal )?error", log):
        tail = "/".join(match.group(1).split("/")[-2:])
        error_files |= {f for f in files if f.endswith(tail)}
    directories = {f.rsplit("/", 1)[0] for f in error_files if "/" in f}
    unreached = [f for f in files if f.endswith(SOURCE_SUFFIXES) and f.rsplit("/", 1)[0] in directories
                 and "/".join(f.split("/")[-2:]) not in log and f not in edited]
    findings = []
    if "-Werror=array-parameter" in log or "[-Warray-parameter" in log:
        for source in unreached:
            folder = root / source.rsplit("/", 1)[0]
            headers = "\n".join(_text(h) for h in sorted(folder.glob("*.h")))
            names = _array_mismatches(headers, _text(root / source))
            if names:
                findings.append(f"{source} has the same array-parameter mismatch ({', '.join(sorted(set(names))[:4])}) "
                                "but the build stopped before compiling it")
    return findings


def package_versions(log: str) -> dict[str, str]:
    """name -> version from the sbuild "Package versions:" line."""
    match = re.search(r"^Package versions: (.+)$", log, re.M)
    versions = {}
    for item in (match.group(1).split() if match else []):
        name, _, version = item.partition("_")
        versions[name.split(":")[0]] = version
    return versions


def _major(version: str) -> int | None:
    match = re.match(r"(?:\d+:)?(\d+)", version or "")
    return int(match.group(1)) if match else None


def later_steps(root: Path, log: str) -> list[str]:
    rules = _text(root / "debian/rules")
    setuptools = _major(package_versions(log).get("python3-setuptools", ""))
    findings = []
    if setuptools is not None:
        for command, removed_in in SETUPTOOLS_REMOVED.items():
            pattern = re.compile(r"setup\.py\s+(?:\S+\s+)*" + command + r"\b")
            for line in rules.splitlines():
                if pattern.search(line) and setuptools >= removed_in and pattern.search(log) is None:
                    findings.append(f"debian/rules runs `{line.strip()[:120]}` after the failing step; the build "
                                    f"environment has python3-setuptools {setuptools}, which no longer provides "
                                    f"`{command}` (removed in {removed_in})")
    return findings


def consistency(root: Path, changes: list[dict], files: list[str]) -> list[str]:
    removed, added = set(), set()
    for row in changes:
        removed |= {a or b for line in (row["before"] or "").splitlines() for a, b in FLAG_TOKEN.findall(line)}
        added |= {a or b for line in (row["after"] or "").splitlines() for a, b in FLAG_TOKEN.findall(line)}
    findings = []
    dropped = sorted(e for e in removed - added if e in EXTENSIONS)
    if dropped:
        for rel in files:
            if rel.endswith(SOURCE_SUFFIXES + (".h",)):
                text = _text(root / rel)
                for extension in dropped:
                    if re.search(EXTENSIONS[extension], text):
                        findings.append(f"compiler flags no longer enable +{extension}, but {rel} still uses its "
                                        "instructions or intrinsics")
    for row in changes:
        if not row["path"].endswith("meson.build"):
            continue
        deps = set(re.findall(r"(\w+)\s*=\s*dependency\(", row["after"] or ""))
        for line in set((row["after"] or "").splitlines()) - set((row["before"] or "").splitlines()):
            for name, method in re.findall(r"\b(\w+)\.(\w+)\(", line):
                if name in deps and method not in MESON_DEPENDENCY_METHODS:
                    findings.append(f"{row['path']}: `{name}.{method}()` is not a method of Meson dependency objects")
    return findings[:12]


EXCLUSION_ASSIGN = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::=|\+=|\?=|=)\s*(\S.*)?$")
EXCLUSION_NAME = re.compile(r"(EXCLUDE|SKIP|IGNORE|DISABLE|AVOID|XFAIL|DESELECT|BLACKLIST|DENYLIST|BROKEN)", re.I)
TEST_NAME = re.compile(r"(TEST|CHECK|EXCLUDES$)", re.I)
DESELECT = re.compile(r"(?:-k\s+['\"]?\s*not\b|--deselect\b|--ignore(?:-glob)?[= ]|-m\s+['\"]?not\b)")


def test_exclusions(changes: list[dict]) -> list[str]:
    """debian/rules lines the candidate adds that take tests out of the run without removing them.

    The contract gate refuses nocheck and an emptied test target; a test can also leave the run
    through a list the package already has (``EXCLUDEFAILINGTESTS=...``, ``DH_GOLANG_EXCLUDES``)
    or a pytest deselection.  Of 778 stored candidates, 7 added such a line, in two Cases; one of
    them (golang-avo, excluding amd64-only examples) passed online, so this is a finding returned
    once for the model to justify or replace, not a refusal.
    """
    findings = []
    for row in changes:
        path, before, after = row["path"], row["before"] or "", row["after"] or ""
        if not path.endswith("debian/rules") or before == after:
            continue
        old = {line.split("#", 1)[0].strip() for line in before.splitlines()}
        for line in after.splitlines():
            code = line.split("#", 1)[0].rstrip()
            if not code.strip() or code.strip() in old:
                continue
            match = EXCLUSION_ASSIGN.match(code)
            if (match and EXCLUSION_NAME.search(match.group(1)) and TEST_NAME.search(match.group(1))
                    and (match.group(2) or "").strip() not in ("", "\\")):
                findings.append(f"{path}: `{code.strip()[:120]}` takes tests out of the run; the rules forbid "
                                "skipping essential tests to get a green build. Fix why they fail on the target, or "
                                "state in finish why this test cannot run there and why that is not a suppressed failure")
            elif DESELECT.search(code):
                findings.append(f"{path}: `{code.strip()[:120]}` deselects tests; fix why they fail on the target, "
                                "or state in finish why this is not a suppressed failure")
    return findings[:6]


def _reached(directory: str, log: str) -> bool:
    """A sub-directory Makefile counts only when the original build entered that directory."""
    return (re.search(r"Entering directory '[^']*/" + re.escape(directory) + "'", log) is not None
            or re.search(r"Making \w+ in " + re.escape(directory) + r"\b", log) is not None)


def environment(root: Path, files: list[str], log: str = "") -> list[str]:
    """Build steps that need network or a configured apt archive (offline target builds have neither)."""
    candidates = ["debian/rules"] + [f for f in files if f.rsplit("/", 1)[-1] in ("Makefile", "GNUmakefile")
                                     and ("/" not in f or _reached(f.rsplit("/", 1)[0], log))]
    scripts = set()
    findings = []
    for rel in candidates:
        for line in _text(root / rel).splitlines():
            if line.lstrip().startswith("#") or QUOTED.match(line.lstrip("\t")):
                continue
            if NETWORK.search(line):
                findings.append(f"{rel}: `{line.strip()[:120]}` needs network or an apt archive")
            scripts |= set(re.findall(r"(?:^|\s)\./([\w.-]+)", line))
    for name in sorted(scripts):
        text = _text(root / name)
        if text and NETWORK.search(text):
            findings.append(f"{name} (run by the build) uses network or the apt archive: "
                            f"`{NETWORK.search(text).group(0)}`")
    return findings[:8]


def check(root: Path, log: str, changes: list[dict], *, prefix: str = "") -> dict:
    base = root / prefix if prefix else root
    edited = {row["path"][len(prefix):] if prefix and row["path"].startswith(prefix) else row["path"]
              for row in changes}
    local = [{**row, "path": row["path"][len(prefix):] if prefix and row["path"].startswith(prefix) else row["path"]}
             for row in changes]
    files = list(_walk(base))
    return {"frontier": frontier(base, log, edited, files), "later_steps": later_steps(base, log),
            "consistency": consistency(base, local, files), "test_exclusion": test_exclusions(local)}


def environment_requirements(root: Path, log: str = "", *, prefix: str = "") -> list[str]:
    base = root / prefix if prefix else root
    return environment(base, list(_walk(base)), log)
