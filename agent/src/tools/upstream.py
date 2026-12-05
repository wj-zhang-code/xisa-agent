"""Read-only views of the source tarballs an RPM spec unpacks, so the model can read the upstream code.

An RPM Case's input holds the spec and the archives it names (``Source0: foo-1.0.tar.gz``); the
upstream code exists only inside those archives, so without these views the model would see only
the spec and the log and have to guess the code.  The archives are extracted outside the worktree
(``work/.bb-rpm-sources``), which the platform does not diff, and they are never edited: a repair
still goes through the spec.

Only archives the spec names are extracted (``SourceN:`` with simple ``%{name}`` and ``%{version}``
macros resolved, otherwise matched by file name), with the bounded extractor the Debian unpacker uses.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil

from ..debsrc import DebSrcError, _Budget, _extract_tar

TARBALLS = (".tar.gz", ".tgz", ".tar.xz", ".txz", ".tar.bz2", ".tbz2", ".tar.zst", ".tar.lzma", ".tar")
SOURCE_LINE = re.compile(r"^\s*Source(\d*)\s*:\s*(\S+)", re.IGNORECASE | re.MULTILINE)
TAG = re.compile(r"^\s*(Name|Version|Release)\s*:\s*(\S+)", re.IGNORECASE | re.MULTILINE)
DEFINE = re.compile(r"^\s*%(?:define|global)\s+(\w+)\s+(\S+)", re.MULTILINE)
MACRO = re.compile(r"%\{\??(\w+)\}|%(\w+)")
MAX_ARCHIVES = 4
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_EXTRACTED_FILES = 50_000


def _expand(value: str, macros: dict[str, str]) -> str | None:
    """Resolve %{name}-style macros from the spec's own tags and defines; None if any stays unknown."""
    for _ in range(4):
        unknown = False

        def replace(match):
            nonlocal unknown
            key = (match.group(1) or match.group(2)).lower()
            if key in macros:
                return macros[key]
            unknown = True
            return match.group(0)

        expanded = MACRO.sub(replace, value)
        if expanded == value:
            break
        value = expanded
    return None if "%" in value or unknown else value


def rpm_file_name(value: str) -> str:
    """The file name rpm takes from a SourceN or PatchN value (build/parsePreamble.c newSource): the text
    after the last '/', and after the last '=' in that; so a URL's '#/name' suffix names the file."""
    if "/" not in value:
        return value
    tail = value.rsplit("/", 1)[1]
    return tail.rsplit("=", 1)[1] if "=" in tail else tail


def file_name(value: str, macros: dict[str, str]) -> str:
    """rpm_file_name after macro expansion; an unknown macro before the last '/' (%{url}) does not matter."""
    full = _expand(value, macros)
    if full is not None:
        return rpm_file_name(full)
    tail = _expand(rpm_file_name(value), macros)
    return rpm_file_name(tail) if tail is not None else rpm_file_name(value)


def spec_macros(spec_text: str) -> dict[str, str]:
    macros = {key.lower(): value for key, value in DEFINE.findall(spec_text)}
    for key, value in TAG.findall(spec_text):
        macros.setdefault(key.lower(), value)
    return macros


def spec_source_numbers(spec_text: str) -> dict[int, str]:
    """SourceN number -> file name; an unnumbered Source: takes one more than the highest so far (rpm)."""
    macros, out, last = spec_macros(spec_text), {}, -1
    for number, value in SOURCE_LINE.findall(spec_text):
        n = int(number) if number else last + 1
        last = max(last, n)
        out[n] = file_name(value, macros)
    return out


def spec_sources(spec_text: str) -> list[str]:
    """Archive file names the spec's SourceN lines name, as rpm names them, macros resolved where the
    spec defines them.  An earlier version cut a URL at '#', so `...v1.0.tar.gz#/foo-1.0.tar.gz` named
    v1.0.tar.gz and the archive rpm unpacks was not extracted."""
    names = []
    for name in spec_source_numbers(spec_text).values():
        if name.lower().endswith(TARBALLS) and name not in names:
            names.append(name)
    return names


def extract_sources(input_dir: Path, scratch: Path) -> dict | None:
    """Extract the spec's source tarballs under scratch; None when this is not an RPM spec Case.

    Returns {"spec", "root", "archives": [{"archive", "directory", "files"}], "skipped": [...]}.
    """
    specs = sorted(p for p in input_dir.glob("*.spec") if p.is_file() and not p.is_symlink())
    if len(specs) != 1:
        return None
    spec = specs[0]
    try:
        text = spec.read_bytes()[:1024 * 1024].decode("utf-8", "replace")
    except OSError:
        return None
    wanted = spec_sources(text)
    present = {p.name: p for p in input_dir.iterdir() if p.is_file() and not p.is_symlink()
               and p.name.lower().endswith(TARBALLS)}
    chosen = [present[name] for name in wanted if name in present]
    if not chosen and len(present) == 1:
        # The SourceN line uses a macro the spec does not define; one archive leaves no doubt.
        chosen = list(present.values())
    if not chosen:
        return None
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    archives, skipped = [], []
    budget = _Budget()
    for archive in chosen[:MAX_ARCHIVES]:
        if archive.stat().st_size > MAX_ARCHIVE_BYTES:
            skipped.append({"archive": archive.name, "reason": "archive larger than 256 MiB"})
            continue
        directory = scratch / archive.name.replace("/", "_")
        try:
            _extract_tar(archive, directory, budget, strip_top=False)
        except (DebSrcError, OSError, EOFError, ValueError) as error:
            shutil.rmtree(directory, ignore_errors=True)
            skipped.append({"archive": archive.name, "reason": str(error)[:200]})
            continue
        files = sum(1 for p in directory.rglob("*") if p.is_file() and not p.is_symlink())
        if files > MAX_EXTRACTED_FILES:
            shutil.rmtree(directory, ignore_errors=True)
            skipped.append({"archive": archive.name, "reason": f"more than {MAX_EXTRACTED_FILES} files"})
            continue
        archives.append({"archive": archive.name, "directory": directory.name, "files": files})
    skipped += [{"archive": p.name, "reason": "more than 4 source archives"} for p in chosen[MAX_ARCHIVES:]]
    if not archives:
        shutil.rmtree(scratch, ignore_errors=True)
        return None
    return {"spec": spec.name, "root": scratch, "archives": archives, "skipped": skipped}


class UpstreamTools:
    """list/read/search over the extracted archives, reusing the worktree tools on a read-only root.

    Paths are relative to the extraction root and start with the archive name, for example
    ``foo-1.0.tar.gz/foo-1.0/src/main.c``.  Nothing here can write: the class exposes only the
    three reading actions, and the worktree's edit tools never see this root.
    """

    ACTIONS = {"list_upstream_files": "_list_files", "read_upstream_file": "_read_file",
               "search_upstream_source": "_search_source"}

    def __init__(self, root: Path, log: Path):
        from . import RepairTools
        self.root = Path(root)
        self._tools = RepairTools(self.root, log)

    def execute(self, action: str, arguments: dict) -> dict:
        base = {"list_upstream_files": "list_files", "read_upstream_file": "read_file",
                "search_upstream_source": "search_source"}[action]
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        result = self._tools.execute(base, arguments)
        # The worktree tools report their own edit state; for a read-only view it says nothing.
        for key in ("source_version", "version", "snapshot_hash", "snapshot_scope", "file_hashes"):
            result.pop(key, None)
        result["upstream_view"] = "read-only extraction of the spec's source archives; not part of the worktree"
        return result


def upstream_specs() -> dict:
    """Schemas for the three read-only actions: the worktree tools' own, renamed and re-described."""
    from copy import deepcopy
    from .specs import TOOL_SPECS
    note = (" Read-only view of the source archives the RPM spec unpacks (paths start with the archive "
            "name, as list_upstream_files prints them). These files are not in the worktree: to change "
            "one, add a patch under input/ and apply it from the spec.")
    out = {}
    for name, base in (("list_upstream_files", "list_files"), ("read_upstream_file", "read_file"),
                       ("search_upstream_source", "search_source")):
        spec = deepcopy(TOOL_SPECS[base])
        spec["description"] = spec["description"] + note
        out[name] = spec
    return out
