"""Debian source package layer: unpack a .dsc to an editable tree and rebuild it.

Standard library only. The managed runtime has no dpkg-dev, a read-only root,
a small /tmp and no network, so extraction and repacking run under a scratch
directory beside the repository. The repository's ``input/`` is rewritten in
place only after the rebuilt package has been re-parsed and re-extracted to the
edited tree; any failure restores the original files.
"""
from __future__ import annotations

import bz2
import difflib
import gzip
import hashlib
import io
import lzma
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tarfile

MAX_MEMBERS = 200_000
MAX_TOTAL_BYTES = 3 * 1024 ** 3
MAX_MEMBER_BYTES = 1024 ** 3
PATCH_NAME = "buildbench-repair.patch"
COMPRESSED = (".tar.xz", ".tar.gz", ".tar.bz2", ".tar.lzma", ".tar")


class DebSrcError(ValueError):
    """Unsupported or unsafe source package; the caller keeps the original input."""


# ---------------------------------------------------------------- .dsc parsing

def _strip_signature(text: str) -> str:
    if not text.startswith("-----BEGIN PGP SIGNED MESSAGE-----"):
        return text
    lines = text.splitlines()
    try:
        start = lines.index("") + 1
        end = lines.index("-----BEGIN PGP SIGNATURE-----")
    except ValueError as error:
        raise DebSrcError("malformed signed .dsc") from error
    # RFC 4880 dash-escaping.
    return "\n".join(line[2:] if line.startswith("- ") else line for line in lines[start:end]) + "\n"


def parse_dsc(path: Path) -> dict:
    """Return fields and the referenced files with sizes and hashes."""
    body = _strip_signature(path.read_text(encoding="utf-8"))
    fields: dict[str, str] = {}
    order: list[str] = []
    current = None
    for line in body.splitlines():
        if not line.strip():
            if fields:
                break  # first paragraph only
            continue
        if line[0] in " \t":
            if current is None:
                raise DebSrcError("continuation line before a field")
            fields[current] += "\n" + line
            continue
        name, sep, value = line.partition(":")
        if not sep or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", name):
            raise DebSrcError("malformed .dsc field")
        current = name
        fields[name] = value.strip()
        order.append(name)
    fmt = fields.get("Format", "1.0").strip()
    if fmt not in ("1.0", "3.0 (quilt)", "3.0 (native)"):
        raise DebSrcError(f"unsupported source format {fmt!r}")
    files: dict[str, dict] = {}
    for field, key in (("Files", "md5"), ("Checksums-Sha1", "sha1"), ("Checksums-Sha256", "sha256")):
        for row in fields.get(field, "").splitlines()[1:] if "\n" in fields.get(field, "") else []:
            parts = row.split()
            if len(parts) != 3:
                raise DebSrcError(f"malformed {field} entry")
            digest, size, name = parts
            if "/" in name or name in (".", ".."):
                raise DebSrcError("referenced file must be a plain name")
            entry = files.setdefault(name, {"size": int(size)})
            if entry["size"] != int(size):
                raise DebSrcError("inconsistent sizes across checksum fields")
            entry[key] = digest
    if not files:
        raise DebSrcError(".dsc references no files")
    return {"format": fmt, "fields": fields, "order": order, "files": files,
            "source": fields.get("Source", ""), "version": fields.get("Version", "")}


def verify_files(dsc: dict, directory: Path) -> None:
    for name, entry in dsc["files"].items():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise DebSrcError(f"referenced file missing: {name}")
        data = path.read_bytes()
        if len(data) != entry["size"]:
            raise DebSrcError(f"size mismatch: {name}")
        for key in ("md5", "sha1", "sha256"):
            if key in entry and hashlib.new(key, data).hexdigest() != entry[key]:
                raise DebSrcError(f"{key} mismatch: {name}")


def _upstream_version(version: str) -> str:
    version = version.split(":", 1)[-1]
    return version.rsplit("-", 1)[0] if "-" in version else version


def classify(dsc: dict) -> dict:
    """Name the component archives the way dpkg-source does."""
    names = list(dsc["files"])
    tars = [n for n in names if n.endswith(COMPRESSED) and ".tar" in n]
    debian = [n for n in tars if re.search(r"\.debian\.tar(\.[a-z0-9]+)?$", n)]
    orig_main = [n for n in tars if re.search(r"\.orig\.tar(\.[a-z0-9]+)?$", n)]
    orig_extra = []
    for n in tars:
        match = re.search(r"\.orig-([A-Za-z0-9][-A-Za-z0-9]*)\.tar(\.[a-z0-9]+)?$", n)
        if match:
            orig_extra.append((match.group(1), n))
    diffs = [n for n in names if n.endswith(".diff.gz")]
    fmt = dsc["format"]
    if fmt == "3.0 (quilt)":
        if len(debian) != 1 or len(orig_main) != 1:
            raise DebSrcError("3.0 (quilt) needs one orig and one debian tarball")
        return {"orig": orig_main[0], "extra": sorted(orig_extra), "debian": debian[0]}
    if fmt == "3.0 (native)":
        if len(tars) != 1:
            raise DebSrcError("3.0 (native) needs exactly one tarball")
        return {"native": tars[0]}
    # 1.0: native tar, or orig tar + diff.gz
    if diffs:
        if len(orig_main) != 1 or len(diffs) != 1:
            raise DebSrcError("1.0 non-native needs one orig tar and one diff.gz")
        return {"orig": orig_main[0], "diff": diffs[0]}
    if len(tars) != 1:
        raise DebSrcError("1.0 native needs exactly one tarball")
    return {"native": tars[0]}


# ---------------------------------------------------------------- extraction

def _open_tar(path: Path) -> tarfile.TarFile:
    try:
        return tarfile.open(path, mode="r:*")
    except (tarfile.TarError, lzma.LZMAError, OSError, EOFError) as error:
        raise DebSrcError(f"cannot open archive {path.name}") from error


def _safe_member(name: str) -> PurePosixPath | None:
    clean = name.lstrip("./") if name.startswith("./") else name
    if not clean or clean in (".", "./"):
        return None
    path = PurePosixPath(clean)
    if path.is_absolute() or any(part in ("..",) for part in path.parts) or "\x00" in clean:
        raise DebSrcError("unsafe archive member path")
    return path


class _Budget:
    def __init__(self):
        self.members = 0
        self.bytes = 0

    def add(self, size: int) -> None:
        self.members += 1
        self.bytes += size
        if self.members > MAX_MEMBERS or self.bytes > MAX_TOTAL_BYTES or size > MAX_MEMBER_BYTES:
            raise DebSrcError("source package exceeds extraction budget")


def _extract_tar(path: Path, destination: Path, budget: _Budget, *, strip_top: bool,
                 subdir: str = "") -> None:
    """Extract regular files, directories and in-tree symlinks; drop the top directory like dpkg-source."""
    with _open_tar(path) as archive:
        members = archive.getmembers()
        tops = {(_safe_member(m.name) or PurePosixPath(".")).parts[0] for m in members if _safe_member(m.name)}
        strip = strip_top and len(tops) == 1 and any(
            m.isdir() and _safe_member(m.name) == PurePosixPath(next(iter(tops))) for m in members) or (
            strip_top and len(tops) == 1 and all(len((_safe_member(m.name) or PurePosixPath(".")).parts) > 1
                                                 for m in members if _safe_member(m.name) and not m.isdir()))
        root = destination / subdir if subdir else destination
        root.mkdir(parents=True, exist_ok=True)
        for member in members:
            rel = _safe_member(member.name)
            if rel is None:
                continue
            if strip:
                if len(rel.parts) == 1:
                    continue
                rel = PurePosixPath(*rel.parts[1:])
            target = root.joinpath(*rel.parts)
            _check_parents(destination, target)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                os.chmod(target, (member.mode & 0o777) | 0o700)
                continue
            if member.issym():
                link = PurePosixPath(member.linkname)
                resolved = PurePosixPath(*rel.parts[:-1]) / link
                if link.is_absolute() or _escapes(resolved):
                    raise DebSrcError("archive symlink escapes the source tree")
                budget.add(0)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink() or target.exists():
                    target.unlink()
                os.symlink(member.linkname, target)
                continue
            if member.islnk():
                source_rel = _safe_member(member.linkname)
                if source_rel is None:
                    raise DebSrcError("unsafe hard link")
                if strip:
                    source_rel = PurePosixPath(*source_rel.parts[1:])
                source = root.joinpath(*source_rel.parts)
                if not source.is_file():
                    raise DebSrcError("hard link to missing member")
                budget.add(source.stat().st_size)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                continue
            if not member.isfile():
                raise DebSrcError("archive contains a device, fifo or unknown member")
            budget.add(member.size)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                target.unlink()
            with archive.extractfile(member) as stream, open(target, "wb") as out:
                shutil.copyfileobj(stream, out, 1024 * 1024)
            os.chmod(target, (member.mode & 0o777) | 0o600)


def _escapes(path: PurePosixPath) -> bool:
    depth = 0
    for part in path.parts:
        if part == "..":
            depth -= 1
            if depth < 0:
                return True
        elif part != ".":
            depth += 1
    return False


def _check_parents(root: Path, target: Path) -> None:
    current = root
    for part in target.relative_to(root).parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise DebSrcError("archive writes through a symlinked directory")


# ---------------------------------------------------------------- patches

def _lines(text: str) -> list[str]:
    """Split on LF only, keeping it; CR, VT, FF and Unicode separators stay inside lines like patch(1)."""
    if not text:
        return []
    parts = text.split("\n")
    out = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        out.append(parts[-1])
    return out


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _patch_files(text: str) -> list[dict]:
    """Parse a unified diff into per-file hunks. Accepts quilt, git and plain diff -u output."""
    lines = _lines(text)
    result, index = [], 0
    git = None  # extended headers of the current "diff --git" section
    while index < len(lines):
        line = lines[index]
        if line.startswith("diff --git "):
            _flush_git(git, result)
            git = {"rename_from": None, "rename_to": None, "copy": False, "new_mode": False,
                   "deleted_mode": False, "a": None, "b": None, "has_hunks": False}
            fields = line.rstrip("\n").split(" ")
            if len(fields) == 4:
                git["a"], git["b"] = fields[2], fields[3]
            index += 1
            continue
        if git is not None and not git["has_hunks"]:
            stripped = line.rstrip("\n")
            for key, prefix in (("rename_from", "rename from "), ("rename_to", "rename to "),
                                ("rename_from", "copy from "), ("rename_to", "copy to ")):
                if stripped.startswith(prefix):
                    git[key] = stripped[len(prefix):]
                    git["copy"] = git["copy"] or prefix.startswith("copy")
                    break
            else:
                if stripped.startswith("new file mode"):
                    git["new_mode"] = True
                elif stripped.startswith("deleted file mode"):
                    git["deleted_mode"] = True
        if line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            if git is not None:
                git["has_hunks"] = True
                if git["rename_from"] and git["rename_to"]:
                    result.append({"rename": True, "copy": git["copy"],
                                   "from": git["rename_from"], "to": git["rename_to"]})
            old = line[4:].rstrip("\n").split("\t")[0].strip()
            new = lines[index + 1][4:].rstrip("\n").split("\t")[0].strip()
            index += 2
            hunks = []
            while index < len(lines) and lines[index].startswith("@@"):
                match = _HUNK.match(lines[index])
                if not match:
                    raise DebSrcError("malformed hunk header")
                old_count = int(match.group(2) if match.group(2) is not None else 1)
                new_count = int(match.group(4) if match.group(4) is not None else 1)
                hunk = {"old_start": int(match.group(1)), "body": []}
                index += 1
                seen_old = seen_new = 0
                while index < len(lines) and (seen_old < old_count or seen_new < new_count):
                    body = lines[index]
                    if body.startswith("\\"):
                        if hunk["body"]:
                            kind, value = hunk["body"][-1]
                            hunk["body"][-1] = (kind, value[:-1] if value.endswith("\n") else value)
                        index += 1
                        continue
                    kind = body[:1] if body[:1] in (" ", "+", "-") else (" " if body == "\n" else None)
                    if kind is None:
                        raise DebSrcError("malformed hunk line")
                    value = body[1:] if body[:1] in (" ", "+", "-") else body
                    if kind in (" ", "-"):
                        seen_old += 1
                    if kind in (" ", "+"):
                        seen_new += 1
                    hunk["body"].append((kind, value))
                    index += 1
                if index < len(lines) and lines[index].startswith("\\"):
                    kind, value = hunk["body"][-1]
                    hunk["body"][-1] = (kind, value[:-1] if value.endswith("\n") else value)
                    index += 1
                hunks.append(hunk)
            if git is not None and git["rename_from"] and git["rename_to"]:
                # Hunks of a renamed file apply to the destination after the move.
                old = new
            result.append({"old": old, "new": new, "hunks": hunks})
            continue
        index += 1
    _flush_git(git, result)
    return result


def _flush_git(git: dict | None, result: list[dict]) -> None:
    """Emit header-only git operations: pure renames/copies and empty file creation/deletion."""
    if git is None or git["has_hunks"]:
        return
    if git["rename_from"] and git["rename_to"]:
        result.append({"rename": True, "copy": git["copy"], "from": git["rename_from"], "to": git["rename_to"]})
    elif git["new_mode"] and git["b"]:
        result.append({"old": "/dev/null", "new": git["b"], "hunks": []})
    elif git["deleted_mode"] and git["a"]:
        result.append({"old": git["a"], "new": "/dev/null", "hunks": [], "empty_delete": True})


def _strip(path: str, level: int) -> str | None:
    if path == "/dev/null":
        return None
    parts = PurePosixPath(path).parts
    if len(parts) <= level:
        raise DebSrcError("patch path shorter than strip level")
    stripped = PurePosixPath(*parts[level:])
    if stripped.is_absolute() or _escapes(stripped):
        raise DebSrcError("patch path escapes the tree")
    return stripped.as_posix()


def apply_patch(tree: Path, text: str, level: int = 1) -> list[str]:
    """Apply exactly (no fuzz, no offset search beyond exact context) as dpkg-source requires."""
    touched = []
    for item in _patch_files(text):
        if item.get("rename"):
            # git rename/copy headers carry paths without the a/ b/ prefix.
            source, destination = _strip(item["from"], 0), _strip(item["to"], 0)
            src, dst = tree / source, tree / destination
            _check_parents(tree, src)
            _check_parents(tree, dst)
            if src.is_symlink() or not src.is_file():
                raise DebSrcError(f"rename source missing: {source}")
            if dst.exists() or dst.is_symlink():
                raise DebSrcError(f"rename destination exists: {destination}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if item["copy"]:
                shutil.copy2(src, dst)
            else:
                os.replace(src, dst)
                parent = src.parent
                while parent != tree and not any(parent.iterdir()):
                    parent.rmdir()
                    parent = parent.parent
            touched.extend([source, destination])
            continue
        old, new = _strip(item["old"], level), _strip(item["new"], level)
        rel = new if new is not None else old
        if rel is None:
            raise DebSrcError("patch with no target")
        target = tree / rel
        _check_parents(tree, target)
        if target.is_symlink():
            raise DebSrcError("patch targets a symlink")
        # A 1.0 .diff.gz creates debian/* as "--- pkg.orig/debian/x  +++ pkg/debian/x  @@ -0,0 +1,N @@"
        # (not /dev/null); GNU patch and dpkg-source create the file.  An earlier version refused it,
        # so one Case (geis) could not be unpacked.  Only an absent target with pure-add
        # hunks counts.
        creates = (old is not None and not target.exists() and item["hunks"]
                   and all(hunk["old_start"] == 0 and not any(kind != "+" for kind, _ in hunk["body"])
                           for hunk in item["hunks"]))
        if old is None or creates:
            if target.exists():
                raise DebSrcError(f"patch creates an existing file: {rel}")
            original: list[str] = []
        else:
            if not target.is_file():
                raise DebSrcError(f"patch target missing: {rel}")
            original = _lines(target.read_bytes().decode("utf-8", "surrogateescape"))
        result = _apply_hunks(original, item["hunks"], rel)
        if new is None:
            if any(line for line in result):
                # Covers git header-only deletes too: they are only valid for empty files.
                raise DebSrcError(f"deletion patch leaves content: {rel}")
            target.unlink()
            # patch(1) removes directories emptied by a deletion; dpkg-source trees match that.
            parent = target.parent
            while parent != tree and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            mode = target.stat().st_mode if target.exists() else 0o644
            target.write_bytes("".join(result).encode("utf-8", "surrogateescape"))
            os.chmod(target, stat.S_IMODE(mode))
        touched.append(rel)
    return touched


def _apply_hunks(lines: list[str], hunks: list[dict], rel: str) -> list[str]:
    output, cursor, offset = [], 0, 0
    for hunk in hunks:
        old_block = [value for kind, value in hunk["body"] if kind in (" ", "-")]
        new_block = [value for kind, value in hunk["body"] if kind in (" ", "+")]
        start = max(0, hunk["old_start"] - 1) if old_block else hunk["old_start"]
        position = _locate(lines, old_block, start + offset, cursor)
        if position is None:
            raise DebSrcError(f"patch does not apply cleanly: {rel}")
        output.extend(lines[cursor:position])
        output.extend(new_block)
        cursor = position + len(old_block)
        offset = position - start
    output.extend(lines[cursor:])
    return output


def _locate(lines: list[str], block: list[str], expected: int, floor: int) -> int | None:
    def matches(at: int) -> bool:
        return at >= floor and lines[at:at + len(block)] == block
    if not block:
        return max(floor, min(expected, len(lines)))
    if 0 <= expected <= len(lines) and matches(expected):
        return expected
    # patch(1) and quilt accept an offset with exact context; dpkg-source rejects only fuzz.
    for delta in range(1, max(expected, len(lines)) + 2):
        below, above = expected - delta, expected + delta
        for at in (below, above):
            if floor <= at <= len(lines) - len(block) and matches(at):
                return at
        if below < floor and above > len(lines) - len(block):
            break
    return None


def _series(tree: Path) -> list[str]:
    path = tree / "debian/patches/series"
    if not path.is_file():
        return []
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) > 1 and parts[1] != "-p1":
            raise DebSrcError("only -p1 quilt patches are supported")
        names.append(parts[0])
    return names


# ---------------------------------------------------------------- unpack

def unpack(input_dir: Path, scratch: Path) -> dict:
    """Extract the package under ``scratch/tree`` and keep a pristine copy under ``scratch/clean``."""
    dscs = sorted(p for p in input_dir.iterdir() if p.name.endswith(".dsc") and p.is_file())
    if len(dscs) != 1:
        raise DebSrcError("input must contain exactly one .dsc")
    dsc_path = dscs[0]
    dsc = parse_dsc(dsc_path)
    verify_files(dsc, input_dir)
    parts = classify(dsc)
    if scratch.exists():
        shutil.rmtree(scratch)
    tree = scratch / "tree"
    tree.mkdir(parents=True)
    budget = _Budget()
    if "native" in parts:
        _extract_tar(input_dir / parts["native"], tree, budget, strip_top=True)
    else:
        _extract_tar(input_dir / parts["orig"], tree, budget, strip_top=True)
        for component, name in parts.get("extra", []):
            target = tree / component
            if target.exists():
                shutil.rmtree(target) if target.is_dir() and not target.is_symlink() else target.unlink()
            _extract_tar(input_dir / name, tree, budget, strip_top=True, subdir=component)
        if "debian" in parts:
            if (tree / "debian").exists():
                shutil.rmtree(tree / "debian")
            _extract_tar(input_dir / parts["debian"], tree, budget, strip_top=False)
            for name in _series(tree):
                patch = tree / "debian/patches" / name
                if not patch.is_file():
                    raise DebSrcError(f"series names a missing patch: {name}")
                apply_patch(tree, patch.read_bytes().decode("utf-8", "surrogateescape"))
        else:
            with gzip.open(input_dir / parts["diff"], "rb") as stream:
                apply_patch(tree, stream.read().decode("utf-8", "surrogateescape"))
            rules = tree / "debian/rules"
            if rules.is_file():
                os.chmod(rules, 0o755)
    clean = scratch / "clean"
    shutil.copytree(tree, clean, symlinks=True)
    return {"dsc": dsc_path.name, "format": dsc["format"], "parts": parts, "tree": tree, "clean": clean,
            "source": dsc["source"], "version": dsc["version"], "members": budget.members, "bytes": budget.bytes}


# ---------------------------------------------------------------- repack

def changed_files(clean: Path, tree: Path) -> list[str]:
    """Regular files whose bytes differ, or that the editing tools created (they cannot delete or chmod)."""
    changed = []
    for directory, dirs, names in os.walk(tree, followlinks=False):
        dirs.sort()
        for name in sorted(names):
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(tree).as_posix()
            before = clean / rel
            if before.is_symlink() or (before.exists() and not before.is_file()):
                raise DebSrcError(f"file replaced a non-file in the edited tree: {rel}")
            if not before.exists() or before.read_bytes() != path.read_bytes():
                changed.append(rel)
    return changed


def _unified(clean: Path, tree: Path, paths: list[str]) -> str:
    return _unified_text([{"path": rel,
                           "before": ((clean / rel).read_bytes().decode("utf-8", "surrogateescape")
                                      if (clean / rel).is_file() else None),
                           "after": (tree / rel).read_bytes().decode("utf-8", "surrogateescape")}
                          for rel in paths])


def _unified_text(rows: list[dict]) -> str:
    out = []
    for row in rows:
        rel = row["path"]
        body = list(difflib.unified_diff(_lines(row["before"] or ""), _lines(row["after"] or ""),
                                         fromfile="a/" + rel if row["before"] is not None else "/dev/null",
                                         tofile="b/" + rel if row["after"] is not None else "/dev/null"))
        for index, line in enumerate(body):
            if not line.endswith("\n"):
                body[index] = line + "\n\\ No newline at end of file\n"
        out.extend(body)
    return "".join(out)


# ---------------------------------------------------------------- unpacked trees

def source_format(root: Path) -> str | None:
    """Format of an unpacked Debian source tree, or None when root is not one."""
    debian = root / "debian"
    if debian.is_symlink() or not debian.is_dir() or not (debian / "control").is_file():
        return None
    path = debian / "source/format"
    if path.is_symlink() or not path.is_file():
        return "1.0"
    return path.read_bytes().decode("utf-8", "replace").strip() or "1.0"


def record_quilt_patch(root: Path, changes: list[dict], summary: str = "") -> dict:
    """Record upstream edits of an unpacked 3.0 (quilt) tree as one new patch appended to the series.

    ``changes`` holds {path, before, after} relative to ``root``. The edited files stay as they are:
    dpkg-source -b accepts a tree whose upstream content equals orig plus every series patch, and
    rejects unrecorded upstream edits. Only text files are written, so the canonical diff can carry them.
    """
    upstream = sorted((row for row in changes
                       if row["before"] != row["after"] and not row["path"].startswith("debian/")),
                      key=lambda row: row["path"])
    if not upstream:
        return {"status": "not_needed"}
    patches = root / "debian/patches"
    for part in (root / "debian", patches):
        if part.is_symlink():
            raise DebSrcError("debian/patches must not be a symlink")
    name, number = PATCH_NAME, 2
    while (patches / name).exists() or (patches / name).is_symlink():
        name, number = f"buildbench-repair-{number}.patch", number + 1
    body = _patch_header(summary) + _unified_text(upstream)
    # The patch must turn every recorded "before" into exactly its "after".
    parsed = _patch_files(body)
    if len(parsed) != len(upstream):
        raise DebSrcError("generated patch does not cover every edited file")
    for item, row in zip(parsed, upstream):
        if _strip(item["new"], 1) != row["path"]:
            raise DebSrcError("generated patch path mismatch")
        if "".join(_apply_hunks(_lines(row["before"] or ""), item["hunks"], row["path"])) != row["after"]:
            raise DebSrcError("generated patch does not reproduce the edit: " + row["path"])
    patches.mkdir(parents=True, exist_ok=True)
    (patches / name).write_bytes(body.encode("utf-8", "surrogateescape"))
    series = patches / "series"
    existing = series.read_bytes().decode("utf-8") if series.is_file() else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    series.write_bytes((existing + name + "\n").encode("utf-8"))
    applied = root / ".pc/applied-patches"
    pc_updated = False
    if applied.is_file() and not applied.is_symlink():
        # The edits are already in the tree; quilt-aware tooling must not apply the patch again.
        current = applied.read_bytes().decode("utf-8")
        if current and not current.endswith("\n"):
            current += "\n"
        applied.write_bytes((current + name + "\n").encode("utf-8"))
        pc_updated = True
    return {"status": "recorded", "patch": "debian/patches/" + name,
            "paths": [row["path"] for row in upstream], "pc_applied_updated": pc_updated}


PRIOR_NAME = re.compile(r"^buildbench-repair(?:-\d+)?\.patch$")
PRIOR_LIMIT = 4
PRIOR_PATCH_BYTES = 256 * 1024


def prior_repairs(tree: Path) -> list[dict]:
    """Repair patches an earlier round of this Agent recorded in the series: what was already tried.

    A second round's input is the package the first round delivered, and its log is the build of
    that package.  The tree shows the first round's edits as ordinary source, so without this the
    model cannot tell them from upstream code.  Only patches this Agent writes are listed (the
    file name and the Author header), in series order, newest last.
    """
    try:
        names = _series(tree)
    except (DebSrcError, OSError, UnicodeError):
        return []
    found = []
    for name in names:
        path = tree / "debian/patches" / name
        if not PRIOR_NAME.match(name) or path.is_symlink() or not path.is_file():
            continue
        try:
            raw = path.read_bytes()[:PRIOR_PATCH_BYTES]
            text = raw.decode("utf-8", "replace")
            files = [_strip(item["new"], 1) or _strip(item["old"], 1) for item in _patch_files(text)
                     if "new" in item]
        except (DebSrcError, OSError, ValueError):
            continue
        if "Author: Build-Bench Repair Agent" not in text[:2000]:
            continue
        description = next((line[len("Description: "):].strip() for line in text.splitlines()[:20]
                            if line.startswith("Description: ")), "")
        found.append({"patch": "debian/patches/" + name, "description": description[:300],
                      "files": [f for f in files if f][:20]})
    return found[-PRIOR_LIMIT:]


def _patch_header(summary: str) -> str:
    text = summary.strip().splitlines()[0][:200] if summary.strip() else "Build-Bench repair"
    return ("Description: " + text + "\n"
            "Author: Build-Bench Repair Agent\n"
            "Forwarded: not-needed\n"
            "---\n")


def changelog_epoch(root: Path) -> int:
    """Seconds since the epoch of the newest debian/changelog entry, like SOURCE_DATE_EPOCH; 0 if unknown."""
    from email.utils import parsedate_to_datetime
    path = root / "debian/changelog"
    try:
        text = path.read_bytes()[:65536].decode("utf-8", "replace") if path.is_file() and not path.is_symlink() else ""
    except OSError:
        return 0
    for line in text.splitlines():
        if line.startswith(" -- ") and "  " in line[4:]:
            try:
                return max(0, int(parsedate_to_datetime(line[4:].rsplit("  ", 1)[1].strip()).timestamp()))
            except (TypeError, ValueError, IndexError):
                return 0
    return 0


def _tar_bytes(root: Path, compression: str, *, prefix: str = "", mtime: int = 0) -> bytes:
    """Deterministic tar of ``root`` (files, dirs, symlinks), sorted, fixed mtime, root-owned.

    ``mtime`` should be the changelog date: lintian rejects members dated before 1975."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.GNU_FORMAT) as archive:
        entries = []
        for directory, dirs, names in os.walk(root, followlinks=False):
            dirs.sort()
            for name in sorted(dirs + names):
                entries.append(Path(directory) / name)
        if prefix:
            info = tarfile.TarInfo(prefix)
            info.type, info.mode, info.mtime = tarfile.DIRTYPE, 0o755, mtime
            archive.addfile(info)
        for path in sorted(entries, key=lambda p: p.relative_to(root).as_posix()):
            rel = path.relative_to(root).as_posix()
            info = tarfile.TarInfo((prefix + "/" + rel) if prefix else rel)
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            info.mtime = mtime
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                info.type, info.linkname, info.mode = tarfile.SYMTYPE, os.readlink(path), 0o777
                archive.addfile(info)
            elif stat.S_ISDIR(mode):
                info.type, info.mode = tarfile.DIRTYPE, stat.S_IMODE(mode)
                archive.addfile(info)
            else:
                info.size, info.mode = path.stat().st_size, stat.S_IMODE(mode)
                with open(path, "rb") as stream:
                    archive.addfile(info, stream)
    raw = buffer.getvalue()
    if compression == ".xz":
        return lzma.compress(raw, format=lzma.FORMAT_XZ, preset=6)
    if compression == ".gz":
        return gzip.compress(raw, compresslevel=9, mtime=0)
    if compression == ".bz2":
        return bz2.compress(raw, compresslevel=9)
    if compression == "":
        return raw
    raise DebSrcError("unsupported compression for rebuild")


def _compression(name: str) -> str:
    match = re.search(r"\.tar(\.[a-z0-9]+)?$", name)
    return match.group(1) or "" if match else ""


def _digests(data: bytes) -> dict:
    return {"size": len(data), "md5": hashlib.md5(data).hexdigest(),
            "sha1": hashlib.sha1(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest()}


def _render_dsc(dsc: dict, files: dict[str, dict]) -> str:
    """Rewrite the first paragraph, replacing only the three checksum fields; drop the signature."""
    fields = dict(dsc["fields"])
    names = list(files)
    fields["Files"] = "\n" + "\n".join(f" {files[n]['md5']} {files[n]['size']} {n}" for n in names)
    fields["Checksums-Sha1"] = "\n" + "\n".join(f" {files[n]['sha1']} {files[n]['size']} {n}" for n in names)
    fields["Checksums-Sha256"] = "\n" + "\n".join(f" {files[n]['sha256']} {files[n]['size']} {n}" for n in names)
    order = list(dsc["order"])
    for name in ("Checksums-Sha1", "Checksums-Sha256", "Files"):
        if name not in order:
            order.append(name)
    lines = []
    for name in order:
        value = fields[name]
        lines.append(f"{name}:{value}" if value.startswith("\n") else f"{name}: {value}")
    return "\n".join(lines) + "\n"


def _native_prefix(dsc: dict) -> str:
    return f"{dsc['source']}-{_upstream_version(dsc['version']) if dsc['format'] != '3.0 (native)' else dsc['version'].split(':', 1)[-1]}"


def repack(input_dir: Path, unpacked: dict, *, summary: str = "") -> dict:
    """Write a rebuilt source package into ``input_dir``; on any failure leave it unchanged."""
    tree, clean = unpacked["tree"], unpacked["clean"]
    dsc_path = input_dir / unpacked["dsc"]
    dsc = parse_dsc(dsc_path)
    parts = unpacked["parts"]
    paths = changed_files(clean, tree)
    if not paths:
        return {"status": "unchanged", "changed_paths": []}
    staging = tree.parent / "staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    new_files: dict[str, bytes] = {}
    keep = [n for n in dsc["files"]]
    patch_name, number = PATCH_NAME, 2
    if "debian" in parts:
        # Rebuild debian/ from the pristine debian tarball plus edits under debian/, then
        # carry upstream edits as one quilt patch appended to the series.
        debian = staging / "debian-root"
        _extract_tar(input_dir / parts["debian"], debian, _Budget(), strip_top=False)
        upstream = [p for p in paths if not p.startswith("debian/")]
        for rel in (p for p in paths if p.startswith("debian/")):
            if rel.startswith("debian/patches/"):
                raise DebSrcError("editing existing quilt patches is not supported; edit the patched source")
            target = debian / rel
            if not target.is_file() and (clean / rel).exists():
                raise DebSrcError(f"debian file not in debian tarball: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tree / rel, target)
        if upstream:
            patches = debian / "debian/patches"
            patches.mkdir(parents=True, exist_ok=True)
            # A package an earlier repair round rebuilt already carries buildbench-repair.patch;
            # take the next free name, as record_quilt_patch does for an unpacked tree.  The fixed
            # name made the second round fail as "repair patch name already used" and deliver nothing.
            while (patches / patch_name).exists() or (patches / patch_name).is_symlink():
                patch_name, number = f"buildbench-repair-{number}.patch", number + 1
            (patches / patch_name).write_bytes((_patch_header(summary) + _unified(clean, tree, upstream)).encode("utf-8", "surrogateescape"))
            series = patches / "series"
            existing = series.read_bytes().decode("utf-8") if series.is_file() else ""
            if existing and not existing.endswith("\n"):
                existing += "\n"
            series.write_bytes((existing + patch_name + "\n").encode("utf-8"))
        name = parts["debian"]
        new_files[name] = _tar_bytes(debian, _compression(name), mtime=changelog_epoch(tree))
    elif "diff" in parts:
        # 1.0 non-native: the diff.gz carries every change against the orig tree.
        orig = staging / "orig"
        _extract_tar(input_dir / parts["orig"], orig, _Budget(), strip_top=True)
        diff = _full_diff(orig, tree)
        new_files[parts["diff"]] = gzip.compress(diff.encode("utf-8", "surrogateescape"), compresslevel=9, mtime=0)
    else:
        name = parts["native"]
        new_files[name] = _tar_bytes(tree, _compression(name), prefix=_native_prefix(dsc), mtime=changelog_epoch(tree))
    files = {}
    for name in keep:
        data = new_files.get(name)
        files[name] = _digests(data) if data is not None else {k: v for k, v in dsc["files"][name].items()}
        if data is None and not all(k in files[name] for k in ("md5", "sha1", "sha256")):
            files[name] = _digests((input_dir / name).read_bytes())
    text = _render_dsc(dsc, files)
    # Stage the replacement, prove it round-trips to the edited tree, then swap.
    candidate = staging / "input"
    candidate.mkdir()
    for name in keep:
        if name in new_files:
            (candidate / name).write_bytes(new_files[name])
        else:
            shutil.copyfile(input_dir / name, candidate / name)
    (candidate / dsc_path.name).write_text(text, encoding="utf-8")
    check = unpack(candidate, staging / "roundtrip")
    rebuilt = {row[0]: row for row in _tree_listing(check["tree"])}
    edited = {row[0]: row for row in _tree_listing(tree)}
    # The only allowed additions are the quilt bookkeeping this function wrote.
    expected_extra = {"debian/patches", "debian/patches/series", "debian/patches/" + patch_name}
    extra = set(rebuilt) - set(edited)
    changed_bookkeeping = {k for k in set(rebuilt) & set(edited) if rebuilt[k] != edited[k]}
    if (set(edited) - set(rebuilt) or extra - expected_extra
            or changed_bookkeeping - {"debian/patches/series"}):
        raise DebSrcError("rebuilt package does not reproduce the edited tree")
    backup = staging / "original-input"
    backup.mkdir()
    replaced = [dsc_path.name] + [n for n in new_files]
    for name in replaced:
        shutil.copy2(input_dir / name, backup / name)
    try:
        for name in replaced:
            tmp = input_dir / ("." + name + ".bb-new")
            shutil.copyfile(candidate / name, tmp)
            os.chmod(tmp, 0o644)
            os.replace(tmp, input_dir / name)
    except OSError:
        for name in replaced:
            shutil.copy2(backup / name, input_dir / name)
        raise
    shutil.rmtree(staging / "roundtrip", ignore_errors=True)
    return {"status": "rebuilt", "changed_paths": paths, "rewritten": sorted(replaced),
            "upstream_patch": patch_name if "debian" in parts and any(not p.startswith("debian/") for p in paths) else None,
            "dsc_signature_removed": True}


def _full_diff(orig: Path, tree: Path) -> str:
    out = []
    names = set()
    for root in (orig, tree):
        for directory, dirs, files in os.walk(root, followlinks=False):
            for name in files:
                names.add((Path(directory) / name).relative_to(root).as_posix())
    for rel in sorted(names):
        a, b = orig / rel, tree / rel
        if (a.is_symlink() or b.is_symlink()):
            if a.is_symlink() and b.is_symlink() and os.readlink(a) == os.readlink(b):
                continue
            raise DebSrcError("1.0 diff cannot carry symlink changes")
        before = a.read_bytes() if a.is_file() else None
        after = b.read_bytes() if b.is_file() else None
        if before == after:
            continue
        old = _lines(before.decode("utf-8", "surrogateescape")) if before is not None else []
        new = _lines(after.decode("utf-8", "surrogateescape")) if after is not None else []
        body = list(difflib.unified_diff(old, new, fromfile=("a/" + rel) if before is not None else "/dev/null",
                                         tofile=("b/" + rel) if after is not None else "/dev/null"))
        for index, line in enumerate(body):
            if not line.endswith("\n"):
                body[index] = line + "\n\\ No newline at end of file\n"
        out.extend(body)
    return "".join(out)


def _tree_listing(root: Path) -> list[tuple]:
    rows = []
    for directory, dirs, names in os.walk(root, followlinks=False):
        for name in dirs + names:
            path = Path(directory) / name
            rel = path.relative_to(root).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                rows.append((rel, "l", os.readlink(path)))
            elif stat.S_ISDIR(mode):
                rows.append((rel, "d", ""))
            else:
                rows.append((rel, "f", hashlib.sha256(path.read_bytes()).hexdigest(), bool(mode & 0o111)))
    return sorted(rows)
