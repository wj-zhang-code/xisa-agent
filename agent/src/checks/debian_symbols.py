"""Format hints for edited Debian symbols files (deb-symbols(5)); advisory only.

A symbol line starts with whitespace and reads ``[(tag[|tag...])]name minimal-version [dep-id]``.
Tags such as ``(optional)`` or ``(arch=amd64)`` must come before the symbol name; dpkg-gensymbols
does not honour them after the version.
"""
from __future__ import annotations

import re

TRAILING_TAG = re.compile(r"\s\((?:optional|arch=[^)]*|c\+\+|regex|symver|ignore-blacklist|arch-bits=\d+|arch-endian=\w+)[^)]*\)\s*$")
SYMBOL_LINE = re.compile(r"^\s+(?:\([^)]*\))*\"?[^\s\"]+\"?\s+\S+(?:\s+\d+)?\s*$")


def is_symbols_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return "/debian/" in "/" + path and (name == "symbols" or name.endswith(".symbols") or ".symbols." in name)


def inspect_symbols(changes: list[dict]) -> list[dict]:
    """Return findings for added or changed lines of edited symbols files."""
    findings = []
    for change in changes:
        path = change.get("path", "")
        if not is_symbols_file(path) or change.get("after") is None:
            continue
        before = set((change.get("before") or "").splitlines())
        for number, line in enumerate(change["after"].splitlines(), start=1):
            if line in before or not line[:1].isspace() or not line.strip() or line.lstrip().startswith("#"):
                continue
            if TRAILING_TAG.search(line):
                findings.append({"path": path, "line": number, "kind": "symbols_tag_after_version",
                                 "text": line.strip()[:200],
                                 "hint": "Tags like (optional) must precede the symbol name, e.g. ' (optional)name@Base 1.0'; "
                                         "after the version dpkg-gensymbols does not treat the symbol as optional."})
            elif not SYMBOL_LINE.match(line):
                findings.append({"path": path, "line": number, "kind": "symbols_line_format",
                                 "text": line.strip()[:200],
                                 "hint": "Symbol lines are ' [(tags)]name minimal-version [dependency-id]'."})
    return findings
