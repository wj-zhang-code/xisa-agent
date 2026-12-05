"""Source features of build instances: where an instance named in the log lives in the worktree,
its text, the local headers it includes and the compile command the log shows for it."""
from __future__ import annotations

import fnmatch
import os
import re

MAX_FILE_BYTES = 1 << 20
MAX_INCLUDE_BYTES = 2 << 20
INCLUDE_DEPTH = 3
MAX_TREE_FILES = 60000
C_FAMILY = (".c", ".cc", ".cpp", ".cxx", ".C", ".c++", ".m", ".mm", ".cu")
HEADERS = (".h", ".hh", ".hpp", ".hxx", ".H", ".inl", ".tcc", ".ipp", ".inc")
FORTRAN = (".f", ".f90", ".F90", ".f95", ".f03", ".F")
ASSEMBLY = (".S", ".s")
UNIT_SUFFIXES = C_FAMILY + FORTRAN + ASSEMBLY + (".vala", ".pyx")
SKIP_DIRS = {".git", ".pc", ".bb-src"}
INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)
INCLUDE_DIR = re.compile(r"(?:^|\s)-I\s*(\S+)")
CMAKE_DIR = re.compile(r"CMakeFiles/[^/]+\.dir/")
BUILD_FILE_NAMES = ("CMakeLists.txt", "Makefile.am", "Makefile.in", "Makefile", "meson.build", "SConstruct", "SConscript",
                    "setup.py", "Kbuild", "configure.ac")
BUILD_FILE_SUFFIXES = (".mk", ".cmake", ".pro", ".pri", ".gyp", ".bzl")
SOURCE_GLOB = re.compile(r"((?:\$[({][^)}\s]*[)}]/)?[\w./${}()-]*\*[\w.*/-]*\.(?:c|cc|cpp|cxx|C|S|s|f90|F90|m|mm|cu))(?![\w])")


def strip_c_comments(text: str) -> str:
    """Remove comments and the contents of string/char literals, keeping line structure."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            out.append("\n" * text.count("\n", i, end))
            i = end
        elif c == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + c)
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _read(path: str, limit: int = MAX_FILE_BYTES) -> str:
    try:
        with open(path, "rb") as stream:
            return stream.read(limit).decode("utf-8", "replace")
    except OSError:
        return ""


class SourceTree:
    """Read-only view of the worktree used to resolve and describe instances."""

    def __init__(self, root):
        self.root = os.path.realpath(str(root))
        self.files: list[str] = []
        for directory, dirs, names in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not os.path.islink(os.path.join(directory, d)))
            for name in sorted(names):
                path = os.path.join(directory, name)
                if not os.path.islink(path):
                    self.files.append(os.path.relpath(path, self.root).replace(os.sep, "/"))
            if len(self.files) >= MAX_TREE_FILES:
                break
        self.truncated = len(self.files) >= MAX_TREE_FILES
        self.by_name: dict[str, list[str]] = {}
        for rel in self.files:
            self.by_name.setdefault(rel.rsplit("/", 1)[-1], []).append(rel)
        self._text: dict[str, str] = {}
        self._code: dict[str, str] = {}
        self._build_text: str | None = None

    def text(self, rel: str) -> str:
        if rel not in self._text:
            self._text[rel] = _read(os.path.join(self.root, rel))
        return self._text[rel]

    def code(self, rel: str) -> str:
        if rel not in self._code:
            text = self.text(rel)
            self._code[rel] = strip_c_comments(text) if rel.endswith(C_FAMILY + HEADERS) else text
        return self._code[rel]

    def resolve(self, name: str, hint_dirs: tuple[str, ...] = ()) -> list[str]:
        """Tree paths a log path may denote; exact suffix matches first."""
        name = CMAKE_DIR.sub("", name.strip().replace("\\", "/"))
        name = re.sub(r"^(?:\./|\.\./)+", "", name)
        if name in self.by_name.get(name.rsplit("/", 1)[-1], []):
            return [name]
        base = name.rsplit("/", 1)[-1]
        candidates = self.by_name.get(base, [])
        suffix = [rel for rel in candidates if rel.endswith("/" + name) or name.endswith("/" + rel) or rel == name]
        if suffix:
            return suffix
        for directory in hint_dirs:
            rel = os.path.normpath(os.path.join(directory, name)).replace(os.sep, "/")
            if rel in candidates:
                return [rel]
        return candidates

    def include_dirs(self, flags: str) -> tuple[str, ...]:
        dirs = []
        for raw in INCLUDE_DIR.findall(flags or ""):
            raw = re.sub(r"^/<<\w+>>/[^/]*?/|^/<<\w+>>/|^/usr/src/packages/BUILD/", "", raw).rstrip("/")
            if raw.startswith("/"):
                continue
            dirs.append(re.sub(r"^(?:\./|\.\./)+", "", raw))
        return tuple(dict.fromkeys(dirs))

    def includes(self, rel: str) -> list[tuple[str, str]]:
        return [(kind, name) for kind, name in INCLUDE.findall(self.code_with_includes_raw(rel))]

    def code_with_includes_raw(self, rel: str) -> str:
        return self.text(rel)

    def local_headers(self, rel: str, flags: str = "") -> list[str]:
        """Local files reached through #include, breadth first, bounded depth and size."""
        dirs = self.include_dirs(flags)
        seen, order, frontier, total = {rel}, [], [rel], 0
        for _ in range(INCLUDE_DEPTH):
            following = []
            for current in frontier:
                here = current.rsplit("/", 1)[0] if "/" in current else ""
                for kind, name in INCLUDE.findall(self.text(current)):
                    hits = []
                    if kind == '"':
                        candidate = os.path.normpath(os.path.join(here, name)).replace(os.sep, "/")
                        if candidate in self.by_name.get(candidate.rsplit("/", 1)[-1], []):
                            hits = [candidate]
                    if not hits:
                        for directory in dirs:
                            candidate = os.path.normpath(os.path.join(directory, name)).replace(os.sep, "/")
                            if candidate in self.by_name.get(candidate.rsplit("/", 1)[-1], []):
                                hits = [candidate]
                                break
                    if not hits and kind == '"':
                        same = self.resolve(name)
                        hits = same if len(same) == 1 else []
                    for hit in hits:
                        if hit not in seen:
                            seen.add(hit)
                            order.append(hit)
                            following.append(hit)
                            total += len(self.text(hit))
                            if total > MAX_INCLUDE_BYTES:
                                return order
            frontier = following
        return order

    def build_text(self) -> str:
        if self._build_text is None:
            parts, globs, total = [], [], 0
            for rel in self.files:
                name = rel.rsplit("/", 1)[-1]
                if name in BUILD_FILE_NAMES or name.endswith(BUILD_FILE_SUFFIXES) or rel == "debian/rules":
                    text = self.text(rel)
                    parts.append(text)
                    base = rel.rsplit("/", 1)[0] if "/" in rel else ""
                    for pattern in SOURCE_GLOB.findall(text):
                        pattern = re.sub(r"^(?:\$[({][^)}]*[)}]/?)+|^\./", "", pattern)
                        globs.append(os.path.normpath(os.path.join(base, pattern)).replace(os.sep, "/") if base else pattern)
                    total += len(text)
                    if total > 16 << 20:
                        break
            self._build_text = "\n".join(parts)
            self._globs = sorted(set(globs))
        return self._build_text

    def named_in_build_files(self, rel: str) -> bool:
        """True when a build file names the unit, its object, or a wildcard that matches it."""
        base = rel.rsplit("/", 1)[-1]
        stem = base.rsplit(".", 1)[0]
        text = self.build_text()
        if re.search(r"(?<![\w.-])" + re.escape(base) + r"(?![\w-])", text) or \
                re.search(r"(?<![\w.-])" + re.escape(stem) + r"\.(?:o|lo|obj)\b", text):
            return True
        return any(fnmatch.fnmatchcase(rel, pattern) or fnmatch.fnmatchcase(rel, pattern.replace("**/", ""))
                   for pattern in self._globs)


def unit_commands(lines: list[str], fatal_line: int) -> dict[str, str]:
    """Map a unit basename to the last compile command before the failure that names it."""
    from .instances import COMPILER, SRC_TOKEN, _strip_build_dir
    commands = {}
    for line in lines[:fatal_line]:
        if " -c " not in line + " " or not COMPILER.search(line):
            continue
        tokens = [t for t in (m.group(1) for m in SRC_TOKEN.finditer(line)) if not t.startswith("-")]
        if tokens:
            commands[_strip_build_dir(tokens[-1])] = line.strip()[:4000]
    return commands
