"""Deterministic failure digest and architecture-divergence map, computed before the first model call.

Both are bounded textual extractions that point the model at likely evidence. They are cues, not
root-cause labels: the model still reads the full log and sources through the ordinary tools.
"""
from __future__ import annotations

import os
from pathlib import Path
import re

MAX_LOG_BYTES = 64 * 1024 * 1024
MAX_DIAGNOSTICS = 24
MAX_TEXT = 300
MAX_FILES_WALKED = 20000
MAX_SCAN_FILES = 80
MAX_SCAN_BYTES = 1024 * 1024
MAX_HITS = 40
MAX_HITS_PER_FILE = 6

SECTION = re.compile(r"^\| (\S.*?)\s{2,}")
FAIL_STAGE = re.compile(r"^Fail-Stage: (\S+)")
ARCH_LINE = re.compile(r"^(Build|Host) Architecture: (\S+)")
DH_ERROR = re.compile(r"^(dh_\w+): error: (.*)")
DETAIL_KINDS = {"cmake": 3, "python": 2, "configure": 1, "toolchain": 1, "tool": 2}
RUST_LOCATION = re.compile(r"^\s*--> (?P<file>[^\s:]+):(?P<line>\d+)")
MAKE_ERROR = re.compile(r"make(?:\[\d+\])?: \*\*\* \[([^\]]+)\] (?:Error \d+|Segmentation fault|Killed)")

# (kind, pattern); the first matching pattern labels the line. Groups named "file"/"line" locate sources.
DIAGNOSTICS = [
    ("compiler", re.compile(r"^(?:In file included from )?(?P<file>[^\s:()]+\.\w+):(?P<line>\d+)(?::\d+)?: (?:fatal )?error: (?P<msg>.*)")),
    ("compiler", re.compile(r"^(?P<file>[^\s:()]+\.\w+):(?P<line>\d+)(?::\d+)?: (?:warning|note): .*\[-Werror")),
    ("toolchain", re.compile(r"internal compiler error|assertion fail|Please submit a full bug report")),
    ("tool", re.compile(r"^error(?:\[E\d+\])?: (?P<msg>.*)")),
    ("linker", re.compile(r"undefined reference to|multiple definition of|relocation \S+ against|relocation truncated|"
                          r"cannot find -l\S+|collect2: error|hidden symbol .* is referenced by DSO|final link failed|(?:^|[/\s])ld(?:\.\w+)?: .*(?:error|failed)|ld returned \d+ exit status")),
    ("cmake", re.compile(r"^CMake Error(?: at (?P<file>[^\s:()]+):(?P<line>\d+)| in (?P<file2>[^\s:()]+):)?")),
    ("configure", re.compile(r"^configure: error: |^(?P<file>meson\.build):(?P<line>\d+):\d+: ERROR: |^ERROR: ")),
    ("symbols", re.compile(r"dpkg-gensymbols: (?:error|warning): ")),
    ("install", re.compile(r"^dh_(?:install|missing)\w*: (?:error|warning): |cp: cannot stat ")),
    ("test", re.compile(r"^FAIL:? |^FAILED |^not ok \d+|^--- FAIL: |\.\.\. FAILED$|\(Failed\)$|^Test suite \S+: FAIL|"
                        r"(?<![\d.])[1-9]\d* (?:tests? )?failed\b|^Some tests failed|Errors while running CTest|test result: FAILED|^E\s+\w*(?:Error|assert)")),
    ("python", re.compile(r"^(?:\w+\.)*\w*(?:Error|Exception): |^Traceback \(most recent call last\)")),
    ("fortran", re.compile(r"^Error: ")),
    ("runtime", re.compile(r"Illegal instruction|Segmentation fault|Bus error|core dumped|SIGSEGV|SIGILL|SIGBUS|"
                           r"\bAborted\b|\bKilled\b|timed out|Timeout")),
    ("java", re.compile(r"^\[ERROR\] |^\S+\.java:\d+: error: ")),
    ("generic", re.compile(r"^(?:\S+: )?(?:error|Error|ERROR): |^E: |^fatal: ")),
]
# Cheap screen: a line can only be a diagnostic if it contains one of these words.
PREFILTER = re.compile(r"error|fail|undefined|relocation|assert|traceback|exception|segmentation|illegal|bus error|core dumped|"
                       r"sig(?:segv|ill|bus)|abort|killed|timed? ?out|cannot|not ok|^e: |fatal|hidden symbol|dpkg-gensymbols|"
                       r"cp: |warning: |bug report|\*\*\*", re.I)
CONTEXT_LINES = 12
NOISE = re.compile(r"^(?:Get:\d|Unpacking |Selecting |Setting up |Preparing to |Package versions:|Merged Build-Depends|"
                   r"Filtered Build-Depends|Reading |Building dependency|dpkg-buildpackage: error: debian/rules)|^\s*\d+\s*\|")
COMMAND = re.compile(r"^\s*(?:\S*/)?(?:\S+-linux-gnu-)?(?:gcc|g\+\+|cc|c\+\+|clang\+?\+?|gfortran|f95|ld|ar|nvcc|rustc|"
                     r"cargo|go|python3?(?:\.\d+)?|pytest|cmake|ctest|meson|ninja|javac|ghc|ocamlfind|ocamlopt|perl|"
                     r"/bin/(?:ba)?sh \S*libtool|libtool)(?=\s+[^\s:])|^\[\s*\d+%\] |^\s*\[\d+/\d+\] ")

PACKAGING_ARCH = re.compile(r"\b(?:amd64|arm64|x86_64|aarch64|i386|armhf|armel|ppc64el|s390x|riscv64|any-amd64|any-arm64|any-riscv64|"
                            r"DEB_(?:HOST|BUILD|TARGET)_(?:ARCH|GNU_TYPE|GNU_CPU|MULTIARCH)\w*)\b")
# riscv64 is one of the three competition architectures, so its conditions are listed too.
SOURCE_ARCH = re.compile(r"__x86_64__|__amd64__|__i386__|_M_X64|_M_IX86|__aarch64__|__arm__|__ARM_NEON\w*|__SSE\w*__|"
                         r"__riscv\w*|riscv_vector\.h|"
                         r"__AVX\w*__|immintrin\.h|xmmintrin\.h|emmintrin\.h|smmintrin\.h|x86intrin\.h|arm_neon\.h|cpuid\.h|"
                         r"__builtin_ia32\w*|\basm\s*(?:volatile\s*)?\(|__asm__|__int128|long double|__float128")
BUILD_ARCH = re.compile(r"CMAKE_(?:HOST_)?SYSTEM_PROCESSOR|\b(?:host|target|build)_cpu\b|platform\.machine|uname -m|"
                        r"-m(?:sse\d*(?:\.\d)?|avx\w*|fpmath=\w+|arch=\S+|tune=\S+|cpu=\S+|abi=\S+)|\b(?:x86_64|aarch64|amd64|arm64|riscv64)\b")
BUILD_FILES = ("configure.ac", "configure.in", "CMakeLists.txt", "meson.build", "setup.py", "pyproject.toml",
               "Makefile.am", "Makefile", "Cargo.toml", "build.rs", "SConstruct", "Makefile.PL",
               "Build.PL", "setup.cfg", "dune-project", "*.cabal", "go.mod")
AUTOCONF_SUBST = re.compile(r"^\s*\w+\s*=\s*@\w+@\s*$")
SOURCE_SUFFIXES = (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".S", ".s", ".rs", ".go", ".f90", ".F90",
                   ".f", ".py", ".pyx", ".pxd", ".java", ".hs", ".ml", ".cmake", ".am", ".ac", ".m4", ".mk", ".txt")


def _clip(text: str) -> str:
    text = text.rstrip("\n")
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "…"


def _normalise(text: str) -> str:
    text = re.sub(r"/<<(?:PKG)?BUILDDIR>>/\S*?/|/build/\S+?/", "", text)
    text = re.sub(r"0x[0-9a-fA-F]+", "H", text)
    text = re.sub(r"\d+", "N", text)
    return re.sub(r"\s+", " ", text).strip()[:200]


OBS_PREFIX = re.compile(r"^\[\s*\d+s\] ?")
# The OBS worker's own lines: "----- building libunwind_1.8.1-0.1.dsc (user abuild)" opens the
# package build (every validator log has it, no Launchpad log does), and
# "<12 hex> failed "build <recipe>" at <date>." closes a failed one.  Lines before the first are
# chroot setup -- the hosted hello log's "ERROR: not all operations were successful." is a
# permissions warning from installing dependencies -- and the second restates that the build
# failed; both became diagnostics the model then had to account for in its closure.
OBS_BUILD_START = re.compile(r"^-{5} building \S")
OBS_FAILED = re.compile(r'^[0-9a-f]{12} failed "build [^"]+" at ')


def _log_lines(raw: bytes) -> list[str]:
    """Log lines without the ``[  137s] `` prefix the OBS-based validator writes on every line.

    The hosted run hands the Agent the validator's own build.log as initial-build.log, prefix and
    all; local development used Launchpad logs, which have none.  Every rule here is anchored at the
    line start, so a prefixed ``error[E0308]:`` or ``error: Bad exit status`` matched nothing: on
    37 failed validator logs, 22 lost diagnostics (rust-subversion 0 of 4).  Line numbers stay those
    of the file, so read_log windows still land on the same lines.
    """
    return [OBS_PREFIX.sub("", line) for line in raw.decode("utf-8", "replace").splitlines()]


def _build_lines(log: Path) -> tuple[list[tuple[int, str]], dict]:
    """Lines of the sbuild "Build" section (whole log if no sections), plus summary facts.

    An OBS validator log has no sbuild sections; its package build starts at the worker's
    "----- building" line, and the worker's closing "failed" line is not part of the build.
    """
    facts, lines, section, saw_sections = {}, [], None, False
    with log.open("rb") as stream:
        raw = stream.read(MAX_LOG_BYTES)
    text = _log_lines(raw)
    obs_start = next((index for index, line in enumerate(text) if OBS_BUILD_START.match(line)), None)
    for number, line in enumerate(text, start=1):
        if obs_start is not None and (number <= obs_start + 1 or OBS_FAILED.match(line)):
            continue
        heading = SECTION.match(line)
        if heading and line.endswith("|"):
            section, saw_sections = heading.group(1).strip(), True
            continue
        if match := FAIL_STAGE.match(line):
            facts["fail_stage"] = match.group(1)
        elif match := ARCH_LINE.match(line):
            facts[match.group(1).lower() + "_architecture"] = match.group(2)
        if section == "Build" or not saw_sections:
            lines.append((number, line))
    if saw_sections and not lines:
        lines = [(n, l) for n, l in enumerate(_log_lines(raw), start=1)]
    facts["log_truncated_at_bytes"] = MAX_LOG_BYTES if len(raw) >= MAX_LOG_BYTES else None
    return lines, facts


def failure_digest(log: Path) -> dict:
    lines, facts = _build_lines(log)
    diagnostics, seen, files = [], {}, []
    failing_step = None
    make_chain = []
    for position, (number, line) in enumerate(lines):
        if match := DH_ERROR.match(line):
            failing_step = {"line": number, "step": match.group(1), "text": _clip(line)}
            continue
        if match := MAKE_ERROR.search(line):
            make_chain.append({"line": number, "target": _clip(match.group(1))})
            continue
        if not PREFILTER.search(line) or NOISE.match(line):
            continue
        for kind, pattern in DIAGNOSTICS:
            match = pattern.search(line)
            if not match:
                continue
            key = (kind, _normalise(line))
            if key in seen:
                seen[key]["count"] += 1
                break
            groups = match.groupdict()
            entry = {"kind": kind, "line": number, "text": _clip(line.strip()), "count": 1}
            name = groups.get("file") or groups.get("file2")
            if name:
                entry["file"], entry["file_line"] = name, int(groups.get("line") or 0) or None
                files.append(name)
            if kind in DETAIL_KINDS:
                detail = [l.strip() for _, l in lines[position + 1: position + 8] if l.strip()][:DETAIL_KINDS[kind]]
                entry["detail"] = [_clip(l) for l in detail]
                location = next((m for l in detail for m in [RUST_LOCATION.match(l)] if m), None)
                if location and not name:
                    entry["file"], entry["file_line"] = location.group("file"), int(location.group("line"))
                    files.append(location.group("file"))
            seen[key] = entry
            diagnostics.append(entry)
            break
    # Keep the earliest diagnostics of each kind first; overall order stays by line.
    kept = sorted(diagnostics, key=lambda d: (d["kind"] == "generic", d["line"]))[:MAX_DIAGNOSTICS]
    kept.sort(key=lambda d: d["line"])
    for index, entry in enumerate(kept, start=1):
        entry["id"] = f"D{index}"
    command = None
    anchor = next((d for d in kept if d["kind"] in ("compiler", "linker", "toolchain", "tool", "fortran", "java")),
                  kept[0] if kept else None)
    if anchor is not None:
        by_number = dict(lines)
        for number in range(anchor["line"] - 1, max(0, anchor["line"] - 400), -1):
            text = by_number.get(number)
            if text is not None and COMMAND.search(text):
                command = {"line": number, "text": text.strip()[:1500]}
                break
    context = None
    if make_chain:
        # Output just before the first make error is often the only evidence when no diagnostic pattern matched.
        stop = next(i for i, (number, _) in enumerate(lines) if number == make_chain[0]["line"])
        before = [(n, l) for n, l in lines[max(0, stop - 200):stop] if l.strip()][-CONTEXT_LINES:]
        context = {"before_line": make_chain[0]["line"], "lines": [{"line": n, "text": _clip(l)} for n, l in before]}
    return {"policy": "mechanical extraction from the build section; cues, not root causes; may include noise",
            **{k: v for k, v in facts.items() if v is not None},
            "build_section_lines": [lines[0][0], lines[-1][0]] if lines else None,
            "failing_step": failing_step, "make_targets": make_chain[:6],
            "diagnostics": kept, "diagnostics_total_distinct": len(diagnostics),
            "context_before_first_make_error": context,
            "command_before_first_diagnostic": command, "mentioned_files": list(dict.fromkeys(files))[:20]}


def _walk(root: Path) -> list[str]:
    found = []
    for directory, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in (".git", ".pc", ".bb-src") and not os.path.islink(os.path.join(directory, d)))
        for name in sorted(names):
            path = os.path.join(directory, name)
            if not os.path.islink(path):
                found.append(os.path.relpath(path, root).replace(os.sep, "/"))
            if len(found) >= MAX_FILES_WALKED:
                return found
    return found


def _resolve(mentioned: list[str], files: list[str]) -> list[str]:
    resolved = []
    by_name = {}
    for rel in files:
        by_name.setdefault(rel.rsplit("/", 1)[-1], []).append(rel)
    for item in mentioned:
        item = re.sub(r"^/<<(?:PKG)?BUILDDIR>>/[^/]*/?|^(?:\.\./)+|^\./", "", item)
        candidates = [rel for rel in by_name.get(item.rsplit("/", 1)[-1], []) if rel.endswith(item) or item.endswith(rel)]
        candidates = candidates or by_name.get(item.rsplit("/", 1)[-1], [])
        if len(candidates) <= 3:
            resolved += candidates
    return list(dict.fromkeys(resolved))[:12]


def divergence_map(root: Path, digest: dict, prefix: str = "") -> dict:
    files = _walk(root)
    implicated = _resolve(digest.get("mentioned_files", []), files)
    directories = {rel.rsplit("/", 1)[0] if "/" in rel else "" for rel in implicated}
    plan = [(rel, "implicated", SOURCE_ARCH) for rel in implicated]
    plan += [(rel, "same_directory", SOURCE_ARCH) for rel in files if (rel.rsplit("/", 1)[0] if "/" in rel else "") in directories
             and rel not in implicated and rel.endswith(SOURCE_SUFFIXES)]
    plan += [(rel, "packaging", PACKAGING_ARCH) for rel in files if rel.startswith("debian/") and "/" not in rel[7:]
             and (rel in ("debian/rules", "debian/control") or ".symbols" in rel or rel.endswith((".install", ".mk")))]
    plan += [(rel, "build_system", BUILD_ARCH) for rel in files if rel.count("/") <= 1 and not rel.startswith("debian/")
             and any(rel.rsplit("/", 1)[-1] == name or (name.startswith("*") and rel.endswith(name[1:])) for name in BUILD_FILES)]
    hits, scanned, seen = [], 0, set()
    for rel, reason, pattern in plan:
        if rel in seen or scanned >= MAX_SCAN_FILES or len(hits) >= MAX_HITS:
            continue
        seen.add(rel)
        path = root / rel
        try:
            if path.stat().st_size > MAX_SCAN_BYTES:
                continue
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        scanned += 1
        count = 0
        for number, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line) and not AUTOCONF_SUBST.search(line):
                hits.append({"path": prefix + rel, "line": number, "reason": reason, "text": _clip(line.strip())})
                count += 1
                if count >= MAX_HITS_PER_FILE or len(hits) >= MAX_HITS:
                    break
    return {"policy": "architecture-dependent constructs near the failure; cues for where the architectures diverge, "
                      "not proof of the cause",
            "implicated_files": [prefix + rel for rel in implicated], "files_scanned": scanned,
            "files_walked": len(files), "walk_truncated": len(files) >= MAX_FILES_WALKED,
            "hits": hits, "hits_truncated": len(hits) >= MAX_HITS}
