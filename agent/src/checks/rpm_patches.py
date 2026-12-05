"""Whether the patch files an RPM candidate adds would apply when rpmbuild runs %prep.

rpmbuild applies every PatchN with GNU patch at --fuzz=0 (rpm's %_default_patch_fuzz; the hosted RPM
builds use rpm-build 4.20.1 and patch 2.7.6), inside the top directory %setup or %autosetup unpacked.
A patch the model writes by hand gets no build feedback in the run, and one that does not apply stops
%prep before any compiler runs, which scores the same as no repair.  The candidate's patch files are
replayed here on the source archives extracted for the upstream view, following GNU patch 2.7's
locate_hunk and apply_hunk at fuzz 0:

- a hunk's @@ counts must equal its body, or patch stops with "malformed patch";
- its old lines must occur exactly, searched from the header's line outwards and after the previous
  hunk (an offset is accepted, fuzz is not);
- with fewer context lines after the change than before, a hunk matches only at the end of the file;
  with fewer before than after and a header at line 1, only at the start;
- the file named after -pN stripping must exist below the unpacked top directory.

The spec must declare the file with a PatchN line and %prep must apply it once (%autosetup, %autopatch
or %patch); a %prep line the candidate adds must not use the %patchN form, which rpm 4.20 rejects
("%patchN is obsolete").  Patches the Case already has are replayed first, in %prep order; if one of
them does not apply here, the replay does not model this spec and nothing is reported about applying.
Fuzz 0 is rpm's default and the strictest setting: a patch that applies here applies at any fuzz.
The findings are advisory: shown in the review and returned once at finish.
"""
from __future__ import annotations

import bz2
from collections import Counter
import gzip
import lzma
from pathlib import Path, PurePosixPath
import re
import shlex

from ..debsrc import _lines
from ..tools.upstream import _expand, file_name, spec_macros, spec_source_numbers

PATCH_TAG = re.compile(r"^[ \t]*Patch(\d*)[ \t]*:[ \t]*(\S+)", re.IGNORECASE | re.MULTILINE)
SECTION = re.compile(r"^%(prep|build|install|check|files|changelog|description|package|clean|conf|"
                     r"generate_buildrequires|pre|post|preun|postun|pretrans|posttrans|verifyscript|"
                     r"trigger\w*|filetrigger\w*|transfiletrigger\w*|sourcelist|patchlist)\b")
DIRECTIVE = re.compile(r"^\s*%(autosetup|autopatch|patch)(\d*)(?=\s|$)(.*)$")
FUZZ = re.compile(r"^\s*%(?:define|global)\s+_default_patch_fuzz\s+(\d+)", re.MULTILINE)
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
TIMESTAMP = re.compile(r"\s+\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d.*$")
GIT_ONLY = re.compile(r"^(?:rename from |copy from |GIT binary patch|old mode |new mode )", re.MULTILINE)
PATCH_SUFFIXES = (".patch", ".diff")
MAX_PATCH_BYTES = 2 * 1024 * 1024
MAX_SOURCE_BYTES = 16 * 1024 * 1024
MAX_FINDINGS = 6
MAX_FAILURES_PER_PATCH = 4
METHOD = ("GNU patch 2.7 at --fuzz=0, as rpmbuild %prep runs it, replayed on the extracted source archives; "
          "the Case's own patches first; shell commands in %prep are not run")
CONDITION = re.compile(r"^\s*%(if\w*|else|elif\w*|endif)\b")
SETUP = re.compile(r"^\s*%(setup|autosetup)(?=\s|$)(.*)$")
MACRO_LINE = re.compile(r"^\s*%(?:define|global|undefine)\b")
OTHER_SETUP = re.compile(r"^\s*%\{?\??(\w*setup\w*)")


class _NotModelled(ValueError):
    """The spec applies patches in a way this replay does not reproduce; report nothing about applying."""


class _Malformed(ValueError):
    pass


# ---------------------------------------------------------------- the spec

def _macros(spec: str) -> dict[str, str]:
    return spec_macros(spec)


def declared(spec: str, duplicates: list | None = None) -> dict[int, str]:
    """PatchN number -> file name; an unnumbered Patch: takes one more than the highest number so far,
    as rpm's autonum_patch assigns it."""
    macros, out, last = _macros(spec), {}, -1
    for number, value in PATCH_TAG.findall(spec):
        n = int(number) if number else last + 1
        last = max(last, n)
        if n in out and duplicates is not None:
            duplicates.append(n)
        out[n] = file_name(value, macros)
    return out


def _prep(spec: str) -> list[str]:
    out, inside = [], False
    for line in spec.splitlines():
        match = SECTION.match(line)
        if match:
            inside = match.group(1) == "prep"
            continue
        if inside:
            out.append(line)
    return out


def _tokens(text: str, macros: dict) -> list[str]:
    try:
        tokens = shlex.split(text)
    except ValueError as error:
        raise _NotModelled("a %prep line could not be split") from error
    # A macro the spec does not define stays as written: a number or directory made of it is refused
    # where it is used (_int, -d), and an option value nobody reads (-n, -b) does not matter.
    return [(_expand(token, macros) or token) if "%" in token else token for token in tokens]


def _options(tokens: list[str], valued: str) -> tuple[dict, list[str]]:
    """popt-like: -p1 and -p 1 both give p=1; letters outside `valued` are flags."""
    options, rest, index = {}, [], 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("-") and len(token) > 1 and not token.startswith("--"):
            letter = token[1]
            if letter in valued:
                value = token[2:]
                if not value:
                    index += 1
                    if index >= len(tokens):
                        raise _NotModelled(f"option -{letter} without a value")
                    value = tokens[index]
                options.setdefault(letter, []).append(value)
            else:
                for flag in token[1:]:
                    options.setdefault(flag, []).append("")
        elif token.startswith("--"):
            raise _NotModelled(f"long option {token[:40]} in %prep")
        else:
            rest.append(token)
        index += 1
    return options, rest


def _int(value: str) -> int:
    try:
        return int(value)
    except ValueError as error:
        raise _NotModelled(f"not a number: {value[:40]}") from error


def applications(prep: list[str], numbers: list[int], macros: dict, default_fuzz: int) -> list[dict]:
    """Patch applications in the order %prep runs them: {number, strip, directory, fuzz, line}."""
    out, scm, depth, shell = [], "patch", 0, None
    for line in prep:
        condition = CONDITION.match(line)
        if condition:
            depth += 1 if condition.group(1).startswith("if") else -1 if condition.group(1) == "endif" else 0
            continue
        other = OTHER_SETUP.match(line)
        if other and other.group(1) not in ("setup", "autosetup"):
            raise _NotModelled(f"%prep uses %{other.group(1)}")
        if not line.strip() or line.lstrip().startswith("#") or MACRO_LINE.match(line):
            continue
        if SETUP.match(line) and not line.lstrip().startswith("%autosetup"):
            continue
        match = DIRECTIVE.match(line)
        if match and depth > 0:
            raise _NotModelled("%prep applies patches inside a %if block")
        if not match:
            if re.search(r"patch|quilt|git\s+(?:am|apply)\b", line, re.IGNORECASE):
                # %{PATCH1} through a shell command, a lua loop, quilt or git am: not this replay.
                raise _NotModelled(f"%prep applies patches another way: {line.strip()[:80]}")
            if line.lstrip().startswith("%"):
                # A macro rpm expands here (%goprep, %cargo_prep, %{__sed}, ...) may unpack sources or
                # apply patches itself; whether it does is not known, so nothing is concluded.
                raise _NotModelled(f"%prep uses a macro this replay does not expand: {line.strip()[:60]}")
            # A shell command (cd, cp, sed -i, ...) can change the tree or the directory a later
            # patch sees; the replay does not run it.
            shell = line.strip()[:80]
            continue
        kind, digits, rest = match.groups()
        tokens = _tokens(rest, macros)
        if kind == "autosetup":
            options, _ = _options(tokens, "abnSp")
            scm = options.get("S", [scm])[-1]
            if "N" in options:
                continue
            if scm != "patch":
                raise _NotModelled(f"%autosetup -S {scm}")
            strip = _int(options["p"][-1]) if "p" in options else None
            out += [{"number": n, "strip": strip, "directory": "", "fuzz": default_fuzz, "line": line.strip(),
                     "after_shell": shell} for n in numbers]
        elif kind == "autopatch":
            if scm != "patch":
                raise _NotModelled(f"%autopatch with -S {scm}")
            options, rest_numbers = _options(tokens, "pmM")
            strip = _int(options["p"][-1]) if "p" in options else None
            low = _int(options["m"][-1]) if "m" in options else None
            high = _int(options["M"][-1]) if "M" in options else None
            chosen = ([_int(x) for x in rest_numbers] if rest_numbers else
                      [n for n in numbers if (low is None or n >= low) and (high is None or n <= high)])
            out += [{"number": n, "strip": strip, "directory": "", "fuzz": default_fuzz, "line": line.strip(),
                     "after_shell": shell} for n in chosen]
        else:
            options, rest_numbers = _options(tokens, "PpbzFdo")
            if "R" in options or "o" in options:
                raise _NotModelled("%patch -R or -o")
            chosen = ([_int(digits)] if digits else []) + [_int(x) for x in options.get("P", [])]
            chosen += [_int(x) for x in rest_numbers]
            if not chosen:
                chosen = [0]  # rpm before 4.18 read a bare %patch as Patch0
            strip = _int(options["p"][-1]) if "p" in options else 0
            fuzz = _int(options["F"][-1]) if "F" in options else default_fuzz
            directory = options.get("d", [""])[-1]
            if "%" in directory:
                raise _NotModelled(f"%patch -d {directory[:40]}")
            out += [{"number": n, "strip": strip, "directory": directory, "fuzz": fuzz, "line": line.strip(),
                     "after_shell": shell} for n in chosen]
    return out


def added_directive_findings(before: list[str], after: list[str]) -> list[str]:
    """%prep lines the candidate adds in a form rpm 4.20 rejects."""
    old = Counter(line.strip() for line in before)
    findings = []
    for line in after:
        stripped = line.strip()
        if old[stripped] > 0:
            old[stripped] -= 1
            continue
        match = DIRECTIVE.match(line)
        if not match or match.group(1) != "patch":
            continue
        if match.group(2):
            findings.append(f"the added %prep line `{stripped[:80]}` uses the %patchN form, which rpm 4.20 and "
                            f"later reject (\"%patchN is obsolete\"); write `%patch -P {match.group(2)}"
                            f"{' ' + match.group(3).strip() if match.group(3).strip() else ' -p1'}`")
            continue
        try:
            options, numbers = _options(shlex.split(match.group(3)), "PpbzFdo")
        except (ValueError, _NotModelled):
            continue
        if not options.get("P") and not numbers:
            findings.append(f"the added %prep line `{stripped[:80]}` names no patch number; rpm 4.20 requires "
                            "one: `%patch -P N -p1`")
    return findings


# ---------------------------------------------------------------- the patch text

def _name(line: str) -> str:
    value = line[4:].rstrip("\n").split("\t", 1)[0]
    value = TIMESTAMP.sub("", value).strip()
    if value.startswith('"'):
        raise _NotModelled("a quoted file name in a patch")
    return value


def _strip_blank(value: str) -> str:
    return value[:-1] if value.endswith("\n") else value


def sections(text: str) -> list[dict]:
    """Unified-diff file sections with hunks, parsed as strictly as GNU patch reads them."""
    if GIT_ONLY.search(text):
        raise _NotModelled("git rename, copy, mode or binary sections")
    lines = _lines(text)
    out, index = [], 0
    while index < len(lines):
        line = lines[index]
        if not (line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ ")):
            index += 1
            continue
        section = {"old": _name(line), "new": _name(lines[index + 1]), "line": index + 1, "hunks": []}
        index += 2
        while index < len(lines) and lines[index].startswith("@@"):
            match = HUNK.match(lines[index])
            if not match:
                raise _Malformed(f"line {index + 1} is not a valid @@ header: {lines[index].rstrip()[:80]!r}")
            header = lines[index].rstrip("\n")
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            hunk = {"old_start": int(match.group(1)), "old_count": old_count, "new_count": new_count,
                    "header": header[:80], "body": [], "line": index + 1}
            index += 1
            seen_old = seen_new = 0
            while seen_old < old_count or seen_new < new_count:
                if index >= len(lines):
                    missing_old, missing_new = old_count - seen_old, new_count - seen_new
                    if missing_old == missing_new and missing_old <= 2:
                        # patch(1) assumes trailing blank context lines were chopped off.
                        hunk["body"] += [(" ", "\n")] * missing_old
                        seen_old, seen_new = old_count, new_count
                        break
                    raise _Malformed(f"the patch ends inside hunk `{header[:60]}`: its header promises "
                                     f"{old_count} old and {new_count} new lines, the body has {seen_old} and {seen_new}")
                body = lines[index]
                if body.startswith("\\"):
                    if hunk["body"]:
                        kind, value = hunk["body"][-1]
                        hunk["body"][-1] = (kind, _strip_blank(value))
                    index += 1
                    continue
                if body[:1] in (" ", "-", "+"):
                    kind, value = body[0], body[1:]
                elif body[:1] in ("\n", "\t"):
                    kind, value = " ", body  # patch(1): the leading space got eaten
                else:
                    raise _Malformed(f"line {index + 1} inside hunk `{header[:60]}` starts with neither ' ', "
                                     f"'-' nor '+' ({body.rstrip()[:60]!r}); the header promises {old_count} old "
                                     f"and {new_count} new lines, the body so far has {seen_old} and {seen_new}")
                seen_old += kind in " -"
                seen_new += kind in " +"
                if seen_old > old_count or seen_new > new_count:
                    raise _Malformed(f"hunk `{header[:60]}` has more lines than its header counts "
                                     f"({old_count} old, {new_count} new); recount the @@ line")
                hunk["body"].append((kind, value))
                index += 1
            if index < len(lines) and lines[index].startswith("\\") and hunk["body"]:
                kind, value = hunk["body"][-1]
                hunk["body"][-1] = (kind, _strip_blank(value))
                index += 1
            # A body line right after the counted lines means the @@ counts are short: patch(1) ignores it.
            hunk["overrun"] = (index < len(lines) and lines[index][:1] in (" ", "-", "+")
                               and not lines[index].startswith(("--- ", "+++ "))
                               and lines[index].rstrip() != "--")  # git format-patch's signature line
            kinds = [kind for kind, _ in hunk["body"]]
            changed = [i for i, kind in enumerate(kinds) if kind != " "]
            if not changed:
                raise _Malformed(f"hunk `{header[:60]}` changes nothing")
            hunk["prefix"] = changed[0]
            hunk["suffix"] = len(kinds) - 1 - changed[-1]
            section["hunks"].append(hunk)
        out.append(section)
    return out


# ---------------------------------------------------------------- GNU patch at fuzz 0

def _first(hunk: dict) -> int:
    """pch_first(): the header's old start, one later for a hunk without old lines (append)."""
    return hunk["old_start"] + (1 if hunk["old_count"] == 0 else 0)


def locate(lines: list[str], hunk: dict, in_offset: int, frozen: int) -> int | None:
    """patch 2.7 locate_hunk(fuzz=0): the 1-based line where the hunk's old lines start, or None."""
    pattern = [value for kind, value in hunk["body"] if kind in " -"]
    n, size = len(lines), len(pattern)
    first = _first(hunk)
    guess = first + in_offset
    if not size:
        return guess

    def matches(at: int) -> bool:
        return (1 <= at and at + size - 1 <= n and lines[at - 1] == pattern[0]
                and lines[at - 1:at - 1 + size] == pattern)

    prefix, suffix = hunk["prefix"], hunk["suffix"]
    context = max(prefix, suffix)
    prefix_fuzz, suffix_fuzz = prefix - context, suffix - context
    max_where = n - (size - suffix_fuzz) + 1
    min_where = frozen + 1
    max_pos = max_where - guess
    max_neg = guess - min_where
    max_offset = max(max_pos, max_neg)
    if guess <= max_neg:
        max_neg = guess - 1
    if prefix_fuzz < 0 and first <= 1:
        # Fewer context lines before than after, at line 1: only the start of the file matches.
        return 1 if frozen <= prefix and 1 - guess <= max_pos and matches(1) else None
    if suffix_fuzz < 0:
        # Fewer context lines after than before: only the end of the file matches.
        at = n - size + 1
        return at if guess - at <= max_neg and matches(at) else None
    min_offset = guess - max_where if max_pos < 0 else guess - min_where if max_neg < 0 else 0
    for offset in range(min_offset, max_offset + 1):
        if offset <= max_pos and matches(guess + offset):
            return guess + offset
        if offset <= max_neg and matches(guess - offset):
            return guess - offset
    return None


def apply_hunk(lines: list[str], hunk: dict, where: int, out: list[str], frozen: int) -> int:
    """patch 2.7 apply_hunk for a unified hunk at `where`; returns the new last frozen input line."""
    pattern = [(kind, value) for kind, value in hunk["body"] if kind in " -"]
    replacement = [(kind, value) for kind, value in hunk["body"] if kind in " +"]
    base = where - 1

    def copy_till(last: int) -> None:
        nonlocal frozen
        if frozen > last:
            raise _Malformed("misordered hunks")
        while frozen < last:
            frozen += 1
            if frozen <= len(lines):
                out.append(lines[frozen - 1])

    old = new = 0
    while old < len(pattern):
        if pattern[old][0] == "-":
            copy_till(base + old)
            frozen += 1
            old += 1
        elif new >= len(replacement):
            break
        elif replacement[new][0] == "+":
            copy_till(base + old)
            out.append(replacement[new][1])
            new += 1
        else:
            old += 1
            new += 1
    if new < len(replacement) and replacement[new][0] == "+":
        copy_till(base + old)
        out.extend(value for _, value in replacement[new:])
    return frozen


def _show(line: str | None) -> str:
    return "end of file" if line is None else repr(line.rstrip("\n"))[:160]


def explain(lines: list[str], hunk: dict, in_offset: int, frozen: int) -> str:
    """Why a hunk does not apply, in terms the model can act on."""
    reason = _explain(lines, hunk, in_offset, frozen)
    if hunk.get("overrun"):
        return (f"its @@ line counts {hunk['old_count']} old and {hunk['new_count']} new lines, but more hunk lines "
                "follow them, which patch ignores; recount the @@ line from the body. As read: " + reason)
    return reason


def _explain(lines: list[str], hunk: dict, in_offset: int, frozen: int) -> str:
    pattern = [value for kind, value in hunk["body"] if kind in " -"]
    n, size = len(lines), len(pattern)
    guess = _first(hunk) + in_offset
    starts = [i + 1 for i, line in enumerate(lines) if line == pattern[0]]
    exact = [at for at in starts if lines[at - 1:at - 1 + size] == pattern]
    if exact:
        at = min(exact, key=lambda a: abs(a - guess))
        if at <= frozen:
            return (f"its old lines are at line {at}, inside or before the previous hunk (which ends at line "
                    f"{frozen}); hunks must follow the file's order and not overlap")
        if hunk["suffix"] == hunk["prefix"]:
            return f"its old lines are at line {at}, but GNU patch at fuzz 0 did not place the hunk there"
        side = "end" if hunk["suffix"] < hunk["prefix"] else "start"
        return (f"its old lines are at line {at}, but it has {hunk['prefix']} context line(s) before the change "
                f"and {hunk['suffix']} after; with unequal context GNU patch matches a hunk only at the {side} of "
                "the file. Give it the same number of context lines on both sides (3 is usual)")
    best_at, best_len = None, -1
    for at in [guess] + starts[:2000]:
        length = 0
        while length < size and 0 <= at - 1 + length < n and lines[at - 1 + length] == pattern[length]:
            length += 1
        if length > best_len or (length == best_len and abs(at - guess) < abs(best_at - guess)):
            best_at, best_len = at, length
    if best_len <= 0:
        loose = [i + 1 for i, line in enumerate(lines) if line.split() == pattern[0].split()]
        if loose:
            at = min(loose, key=lambda a: abs(a - guess))
            return (f"its first old line {_show(pattern[0])} is not in the file exactly; line {at} has the same "
                    f"words with different whitespace: {_show(lines[at - 1])}. Copy context lines byte for byte")
        return (f"its first old line {_show(pattern[0])} does not occur in the file; copy the old and context "
                "lines from read_upstream_file exactly")
    line = best_at + best_len
    actual = lines[line - 1] if 1 <= line <= n else None
    return (f"its old lines match from line {best_at} for {best_len} line(s), then line {line} is {_show(actual)} "
            f"where the hunk has {_show(pattern[best_len])}")


# ---------------------------------------------------------------- replay

def _strip(path: str, level: int | None, exists) -> str | None:
    """-pN removes the smallest prefix holding N slashes; without -p, GNU patch 2.7 keeps the base name."""
    def clean(value: str) -> str | None:
        parts = [part for part in value.split("/") if part not in ("", ".")]
        return None if not parts or ".." in parts else "/".join(parts)
    if level is None:
        return clean(PurePosixPath(path).name)
    parts = path.split("/")
    return clean("/".join(parts[level:])) if len(parts) > level else None


def _read_patch(path: Path) -> str:
    data = path.read_bytes()[:MAX_PATCH_BYTES * 4]
    name = path.name.lower()
    try:
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        elif name.endswith(".bz2"):
            data = bz2.decompress(data)
        elif name.endswith((".xz", ".lzma")):
            data = lzma.decompress(data)
    except Exception as error:  # noqa: BLE001 - zlib.error, OSError, EOFError, LZMAError, ValueError
        raise _NotModelled(f"{path.name} could not be decompressed") from error
    if len(data) > MAX_PATCH_BYTES:
        raise _NotModelled(f"{path.name} is larger than this replay reads")
    return data.decode("utf-8", "surrogateescape")


class _Tree:
    """The unpacked top directory with the patches applied so far, in memory."""

    def __init__(self, base: Path):
        self.base, self.files = base, {}

    def exists(self, rel: str) -> bool:
        if rel in self.files:
            return self.files[rel] is not None
        path = self.base / rel
        return path.is_file() and not path.is_symlink()

    def read(self, rel: str) -> list[str]:
        if rel not in self.files:
            path = self.base / rel
            if path.stat().st_size > MAX_SOURCE_BYTES:
                raise _NotModelled(f"{rel} is larger than this replay reads")
            data = path.read_bytes()
            if b"\r" in data:
                raise _NotModelled(f"{rel} has CR line endings, which GNU patch treats specially")
            self.files[rel] = _lines(data.decode("utf-8", "surrogateescape"))
        return self.files[rel]


def replay(text: str, strip: int | None, tree: _Tree, directory: str = "") -> tuple[list[str], int]:
    """Apply one patch to `tree` as GNU patch at fuzz 0; returns (failures, files found)."""
    prefix = directory.strip("/") + "/" if directory.strip("/") else ""
    try:
        parsed = sections(text)
    except _Malformed as error:
        return [f"patch(1) would stop: {error}"], 0
    if not parsed:
        return ["no unified diff in it (--- a/path, +++ b/path, @@ hunks); patch(1) finds only garbage"], 0
    failures, found = [], 0
    for section in parsed:
        def exists(rel, _prefix=prefix):
            return tree.exists(_prefix + rel)
        old = None if section["old"] == "/dev/null" else _strip(section["old"], strip, exists)
        new = None if section["new"] == "/dev/null" else _strip(section["new"], strip, exists)
        target = next((name for name in (old, new) if name and exists(name)), None)
        creates = section["old"] == "/dev/null" or all(
            h["old_start"] == 0 and h["old_count"] == 0 for h in section["hunks"])
        shown = section["new"] if section["new"] != "/dev/null" else section["old"]
        if target is not None and section["old"] == "/dev/null":
            failures.append(f"`{shown}` creates {target}, which already exists in the archive")
            continue
        if target is None and not creates:
            failures.append(_missing(shown, strip, old or new, tree, prefix))
            continue
        if target is None:
            target = new or old
            if target is None:
                failures.append(f"`{shown}` names no file after stripping")
                continue
            lines = []
        else:
            found += 1
            lines = tree.read(prefix + target)
        out, frozen, in_offset = [], 0, 0
        for number, hunk in enumerate(section["hunks"], 1):
            where = locate(lines, hunk, in_offset, frozen)
            if where is not None:
                attempt = list(out)
                try:
                    frozen_after = apply_hunk(lines, hunk, where, attempt, frozen)
                except _Malformed:
                    where = None
                else:
                    out, frozen, in_offset = attempt, frozen_after, where - _first(hunk)
            if where is None:
                failures.append(f"{target}: hunk {number} `{hunk['header']}` does not apply: "
                                + explain(lines, hunk, in_offset, frozen))
        out.extend(lines[frozen:])
        if section["new"] == "/dev/null":
            if any(out):
                failures.append(f"{target}: the deletion leaves content")
            tree.files[prefix + target] = None
        else:
            tree.files[prefix + target] = out
    return failures, found


def _missing(shown: str, strip: int | None, stripped: str | None, tree: _Tree, prefix: str) -> str:
    level = "no -p (GNU patch then uses the base name)" if strip is None else f"-p{strip}"
    where = (tree.base.name + "/" + prefix).rstrip("/")
    hint = ""
    for other in range(0, 4):
        if other == strip:
            continue
        candidate = _strip(shown, other, lambda rel: tree.exists(prefix + rel))
        if candidate and tree.exists(prefix + candidate):
            hint = (f"; the file is {candidate} there: name it a/{candidate} and b/{candidate} and apply the patch "
                    "with -p1" + (" (%autosetup and %autopatch without -p1 strip every directory)" if strip is None else ""))
            break
    return (f"`{shown}` with {level} is {stripped or 'nothing'}, which is not a file in {where}, the "
            f"directory %prep applies patches in{hint}")


def _base(root: Path, archives: list[dict], top: str | None, source0: str | None) -> Path:
    """The directory %prep applies patches in: inside Source0's archive (what %setup and %autosetup
    unpack), %setup's -n name, else that archive's single top directory.  Any other archive would be
    the wrong tree, so when Source0's archive was not extracted nothing is replayed."""
    archive = next((a for a in archives if a["archive"] == source0), None) if source0 else None
    if archive is None and len(archives) == 1 and (source0 is None or "%" in source0):
        # Source0 names its file through a macro the spec does not define; the extractor then took the
        # only archive present (tools/upstream.extract_sources), which is the one %setup unpacks.
        archive = archives[0]
    if archive is None:
        raise _NotModelled(f"Source0 ({source0 or 'not declared'}) is not among the extracted archives")
    directory = root / archive["directory"]
    if top is not None:
        if (directory / top).is_dir() and not (directory / top).is_symlink():
            return directory / top
        raise _NotModelled(f"%setup -n {top} is not a top directory of {source0}")
    children = [child for child in directory.iterdir()] if directory.is_dir() else []
    if len(children) == 1 and children[0].is_dir() and not children[0].is_symlink():
        return children[0]
    raise _NotModelled(f"{source0} has no single top directory")


def _top(prep: list[str], macros: dict) -> str | None:
    """The -n directory of the first %setup or %autosetup; None for the default."""
    lines = [match for match in (SETUP.match(line) for line in prep) if match]
    if len(lines) > 1:
        raise _NotModelled("%prep has more than one %setup or %autosetup")
    for match in lines:
        options, _ = _options(_tokens(match.group(2), macros), "abnSpz")
        if any(flag in options for flag in "abcCTD"):
            raise _NotModelled(f"%{match.group(1)} with -a, -b, -c, -C, -T or -D")
        value = options.get("n", [None])[-1]
        if value is not None and "%" in value:
            raise _NotModelled(f"%{match.group(1)} -n {value[:40]}")
        return value
    return None


def check(input_dir: Path, spec_name: str, upstream_root: Path, archives: list[dict],
          changes: list[dict]) -> dict | None:
    """Replay the candidate's patch files; None when it changes no patch file and no %prep line."""
    spec_rel = "input/" + spec_name
    changed = {row["path"]: row for row in changes}
    spec_row = changed.get(spec_rel)
    if spec_row is not None and spec_row["after"] is None:
        return None
    spec_after = spec_row["after"] if spec_row else (input_dir / spec_name).read_text("utf-8", "replace")
    spec_before = (spec_row["before"] or "") if spec_row else spec_after
    duplicates: list[int] = []
    numbers = declared(spec_after, duplicates)
    before_duplicates: list[int] = []
    declared(spec_before, before_duplicates)
    names: dict[str, list[int]] = {}
    for number, name in numbers.items():
        names.setdefault(name, []).append(number)
    candidate = sorted(path[len("input/"):] for path, row in changed.items()
                       if path.startswith("input/") and "/" not in path[len("input/"):] and row["after"] is not None
                       and (path[len("input/"):] in names or path.lower().endswith(PATCH_SUFFIXES)))
    findings = added_directive_findings(_prep(spec_before), _prep(spec_after))
    nested = sorted(path for path, row in changed.items() if path.startswith("input/") and row["before"] is None
                    and row["after"] is not None and "/" in path[len("input/"):]
                    and path.lower().endswith(PATCH_SUFFIXES))
    findings += [f"{path} is in a sub-directory; rpmbuild reads PatchN files from the spec's directory by base "
                 f"name, so create it as input/{PurePosixPath(path).name}" for path in nested]
    findings += [f"Patch{n} is declared twice in {spec_rel}; rpmbuild stops (\"patch {n} defined multiple times\"). "
                 "Give the new patch an unused number" for n in sorted(set(duplicates) - set(before_duplicates))]
    if not candidate and not findings:
        return None
    result = {"state": "applies", "findings": [], "patches": [], "method": METHOD}
    for name in candidate:
        if name not in names and name not in spec_after:
            # A file the spec names elsewhere (SourceN, a %prep command) may be applied another way.
            findings.append(f"input/{name} is not declared by a PatchN: line in {spec_rel}, so rpmbuild never "
                            f"applies it; add `PatchN: {name}` with an unused N")
    macros = _macros(spec_after)
    fuzz = FUZZ.search(spec_after)
    try:
        applied = applications(_prep(spec_after), list(numbers), macros, int(fuzz.group(1)) if fuzz else 0)
    except _NotModelled as error:
        result.update(state="findings" if findings else "not_modelled", findings=findings[:MAX_FINDINGS],
                      reason=str(error))
        return result
    counts = Counter(item["number"] for item in applied)
    # The same patch applied in two -d directories is two different applications.
    repeated = Counter((item["number"], item["directory"]) for item in applied)
    mine = {number for name in candidate for number in names.get(name, [])}
    for name in candidate:
        for number in names.get(name, []):
            if counts[number] == 0:
                findings.append(f"Patch{number} ({name}) is declared but %prep never applies it; the spec does not "
                                f"use %autosetup or %autopatch, so add `%patch -P {number} -p1` after the existing "
                                "%patch lines (or after %setup) and name files a/<path> in the patch")
            elif any(repeated[(number, d)] > 1 for n, d in repeated if n == number):
                findings.append(f"Patch{number} ({name}) is applied {counts[number]} times by %prep "
                                f"({'; '.join(sorted({i['line'][:50] for i in applied if i['number'] == number}))}): "
                                "%autosetup and %autopatch already apply every PatchN, and a second application "
                                "fails; remove the extra line")
    old_prep = {line.strip() for line in _prep(spec_before)}
    for item in applied:
        if item["number"] not in numbers and item["line"] not in old_prep:
            findings.append(f"`{item['line'][:60]}` applies Patch{item['number']}, which no PatchN: line declares")
    result["patches"] = [{"patch": numbers.get(item["number"]), "number": item["number"], "strip": item["strip"],
                          "applied_by": item["line"][:80]} for item in applied if item["number"] in mine]
    try:
        base = _base(upstream_root, archives, _top(_prep(spec_after), macros),
                     spec_source_numbers(spec_after).get(0))
    except _NotModelled as error:
        result.update(state="findings" if findings else "not_modelled", findings=findings[:MAX_FINDINGS],
                      reason=str(error))
        return result
    outcome = _replay_all(applied, numbers, mine, input_dir, upstream_root, base)
    if outcome["state"] == "not_modelled":
        result["reason"] = outcome["reason"]
        result["state"] = "findings" if findings else "not_modelled"
    else:
        findings += outcome["failures"]
        result["replayed_in"] = outcome.get("base")
        result["state"] = "findings" if findings else "applies"
    result["findings"] = findings[:MAX_FINDINGS]
    return result


def _replay_all(applied, numbers, mine, input_dir, upstream_root, base) -> dict:
    if not mine:
        return {"state": "applies", "failures": []}
    tree, failures = _Tree(base), []
    try:
        for item in applied:
            name = numbers.get(item["number"])
            if name is None:
                continue  # rpmbuild stops on it; reported above when the candidate added the line
            path = input_dir / name
            if not path.is_file() or path.is_symlink():
                raise _NotModelled(f"input/{name} is not in the worktree")
            if item["fuzz"]:
                raise _NotModelled(f"Patch{item['number']} is applied with fuzz {item['fuzz']}")
            if item["after_shell"]:
                raise _NotModelled(f"%prep runs `{item['after_shell']}` before Patch{item['number']}")
            text = _read_patch(path)
            if "\r" in text:
                raise _NotModelled(f"{name} has CR line endings")
            own, _ = replay(text, item["strip"], tree, item["directory"])
            if item["number"] in mine:
                failures += [f"input/{name} (Patch{item['number']}): {f}" for f in own[:MAX_FAILURES_PER_PATCH]]
            elif own:
                # The Case's own patch fails in this replay, so the replay does not model the spec.
                raise _NotModelled(f"the Case's own Patch{item['number']} ({name}) does not apply here: "
                                   f"{own[0][:200]}")
    except _NotModelled as error:
        return {"state": "not_modelled", "reason": str(error)}
    except (OSError, UnicodeError) as error:
        return {"state": "not_modelled", "reason": f"{type(error).__name__} while replaying"}
    return {"state": "findings" if failures else "applies", "failures": failures,
            "base": base.relative_to(upstream_root).as_posix()}
