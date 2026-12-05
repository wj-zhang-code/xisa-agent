"""Static simulation of the dpkg-gensymbols check that fails dh_makeshlibs.

The failure log prints the diff between the package's symbols file and the symbols the target
build actually exports. With the default check level a build fails when a symbol listed in the
file (not optional, not excluded for this architecture) is missing from the library; new symbols
only warn. This module replays that rule on an edited symbols file, using the export set the log
reveals, so a candidate edit can be judged before any build. Tags count only in dpkg syntax: a
"(tag|tag)" prefix before the symbol name (deb-symbols(5)).
"""
from __future__ import annotations

import os
import re

TAGGED = re.compile(r"^ (?:\((?P<tags>[^)]*)\))+(?P<sym>\"[^\"]+\"|\S+)\s+(?P<ver>\S+)(?P<rest>.*)$")
PLAIN = re.compile(r"^ (?P<sym>\"[^\"]+\"|[^\s(]\S*)\s+(?P<ver>\S+)(?P<rest>.*)$")
ARCH_ALIASES = {"x86_64": "amd64", "aarch64": "arm64", "riscv64": "riscv64", "amd64": "amd64", "arm64": "arm64"}
ARCH_BITS = {"amd64": "64", "arm64": "64", "riscv64": "64", "armhf": "32", "i386": "32"}
ARCH_ENDIAN = {"amd64": "little", "arm64": "little", "riscv64": "little", "armhf": "little", "i386": "little"}


def diff_from_log(lines: list[str], fatal: int | None = None) -> dict | None:
    """The first symbols diff before the fatal line: file, disappeared and new symbols."""
    end = fatal if fatal is not None else len(lines)
    start = next((i for i in range(end) if re.search(r"dpkg-gensymbols: (?:warning|error): some (?:new )?symbols", lines[i])), None)
    if start is None:
        return None
    target = None
    for line in lines[start:start + 6]:
        match = re.search(r"doesn't match completely (\S+)", line)
        if match:
            target = re.sub(r"^.*?(debian/)", r"\1", match.group(1))
    disappeared, new, matched, on = [], [], [], False
    for line in lines[start:end]:
        if line.startswith("+++ "):
            on = True
            continue
        if not on or line.startswith(("@@", "--- ")):
            continue
        if line.startswith(" "):
            matched.append(_name(line[1:]))
        elif line.startswith("-"):
            disappeared.append(_name(line[1:]))
        elif line.startswith("+"):
            text = line[1:].strip()
            if text.startswith("#MISSING"):
                continue
            new.append(_name(line[1:]))
        elif line.strip():
            break
    return {"file": target, "disappeared": [s for s in disappeared if s], "new": [s for s in new if s],
            "matched": [s for s in matched if s]}


def _name(entry: str) -> str | None:
    text = entry.strip()
    if not text or text.startswith(("#", "*", "|")):
        return None
    text = re.sub(r"^(?:\([^)]*\))+", "", text)
    if text.startswith('"'):
        end = text.find('"', 1)
        return text[1:end] if end > 0 else None
    return text.split()[0]


def parse_symbols_file(text: str) -> tuple[dict, list]:
    entries, problems = {}, []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.startswith(" ") or not line.strip() or line.strip().startswith("#"):
            continue
        match = TAGGED.match(line) or PLAIN.match(line)
        if not match:
            problems.append({"line": number, "kind": "unparsed", "text": line.strip()[:160]})
            continue
        tags = set()
        for group in re.findall(r"\(([^)]*)\)", line[: line.find(match.group("sym"))]):
            tags |= {t.strip() for t in group.split("|") if t.strip()}
        rest = match.group("rest") or ""
        if re.search(r"\((?:optional|arch=|arch-bits=|arch-endian=|c\+\+|regex|symver)", rest):
            problems.append({"line": number, "kind": "tag_after_version", "text": line.strip()[:160]})
        symbol = match.group("sym").strip('"')
        entries[symbol] = {"tags": tags, "line": number}
    return entries, problems


def _excluded(tags: set, arch: str) -> bool:
    for tag in tags:
        if tag.startswith("arch="):
            values = tag[5:].split()
            positive = [v for v in values if not v.startswith("!")]
            negative = [v[1:] for v in values if v.startswith("!")]
            if arch in negative or (positive and arch not in positive and not any(v in ("any", "linux-any") for v in positive)):
                return True
        if tag.startswith("arch-bits=") and tag[10:] != ARCH_BITS.get(arch, tag[10:]):
            return True
        if tag.startswith("arch-endian=") and tag[12:] != ARCH_ENDIAN.get(arch, tag[12:]):
            return True
    return False


def check(tree_root, observed: dict, target_arch: str) -> dict:
    """Would dpkg-gensymbols still fail on this tree, given the export set the log observed?

    Missing symbols are those the log shows as disappeared; a candidate clears the failure when each
    one is absent from the edited file, optional, or excluded for this architecture. Symbols newly
    exported are only warnings at the default level and are reported, not failed. A new pattern
    (c++/regex tags) is not interpreted: such files get an 'unknown' state.
    """
    arch = ARCH_ALIASES.get(target_arch, target_arch)
    rel = observed.get("file") or ""
    path = os.path.join(str(tree_root), rel)
    if not rel or not os.path.isfile(path):
        return {"state": "unknown", "reason": f"symbols file {rel or '?'} not found in the tree"}
    with open(path, encoding="utf-8", errors="replace") as stream:
        entries, problems = parse_symbols_file(stream.read())
    patterns = [s for s, e in entries.items() if e["tags"] & {"c++", "regex", "symver"}]
    still_required = [s for s in observed["disappeared"]
                      if s in entries and "optional" not in entries[s]["tags"] and not _excluded(entries[s]["tags"], arch)]
    unlisted_new = [s for s in observed["new"] if s not in entries]
    bad = [p for p in problems if p["kind"] == "tag_after_version"]
    if patterns and still_required:
        state = "unknown"
    elif still_required or bad:
        state = "fails"
    else:
        state = "clears"
    return {"state": state, "file": rel, "still_required": still_required[:20], "still_required_count": len(still_required),
            "tag_after_version": bad[:10], "new_symbols_unlisted": len(unlisted_new), "patterns": len(patterns)}
