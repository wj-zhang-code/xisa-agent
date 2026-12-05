"""Versioned exact replacements with transactional writes and rollback."""
from __future__ import annotations

import difflib
import os
from pathlib import Path
import stat
import tempfile
from .common import ARCHIVE_MAGIC, MAX_DIFF_CHARS, MAX_FILE_BYTES, _hash



MAX_NEW_FILES = 8


class EditMixin:
    """Every batch needs current source_version and unique old text.

    An edit with an empty ``old`` creates a new ordinary text file whose content is ``new``.  The
    original state of a created file is recorded as ``None``: it is part of the candidate while it
    exists, and revert_last removes it again.  The canonical patch carries new text files
    (Starter Kit 0.1.0-rc.5 writes ``new file mode``; the validator applies it with git apply).
    """

    def _current(self, name: str) -> bytes | None:
        """Bytes of a touched file now, or None when a created file no longer exists."""
        path = self._confined(name)
        if not path.exists():
            return None
        return self._path(name).read_bytes()

    @property
    def modified_paths(self) -> list[str]:
        changed = []
        for name, original in self._originals.items():
            if self._current(name) != original:
                changed.append(name)
        return sorted(changed)

    @property
    def created_paths(self) -> list[str]:
        """Files this tool instance created and that exist now."""
        return sorted(name for name, original in self._originals.items()
                      if original is None and self._current(name) is not None)

    def _state(self) -> dict:
        # Scope is explicit: untouched source is not claimed to have been hashed.
        hashes = {}
        for name in sorted(self._originals):
            current = self._current(name)
            hashes[name] = _hash(current) if current is not None else None
        material = "\n".join(f"{name}\t{digest}" for name, digest in hashes.items()).encode()
        return {"source_version": self.version, "version": self.version, "snapshot_hash": _hash(material),
                "snapshot_scope": "files touched by this tool instance", "file_hashes": hashes}

    def _require_version(self, args: dict) -> None:
        if args["source_version"] != self.version:
            raise ValueError(f"stale source_version: expected {self.version}")

    def _atomic_write(self, changes: dict[str, dict], target_key: str) -> None:
        """Move every file from its expected state to ``target_key``; None means absent (create/remove)."""
        source_key = "before" if target_key == "after" else "after"
        prepared, removals, replaced, made_dirs = [], [], [], []
        try:
            for name, record in changes.items():
                if self._current(name) != record[source_key]:
                    raise ValueError("file changed outside tools; transaction rejected")
                if record[target_key] is None:
                    removals.append(name)
                    continue
                path = self._confined(name)
                missing = []
                parent = path.parent
                while not parent.exists():
                    missing.append(parent)
                    parent = parent.parent
                for directory in reversed(missing):
                    directory.mkdir()
                    made_dirs.append(directory)
                descriptor, temporary = tempfile.mkstemp(prefix=".bb-text-edit-", dir=path.parent)
                prepared.append((name, Path(temporary)))
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(record[target_key])
                    stream.flush()
                    os.fsync(stream.fileno())
                os.chmod(temporary, record["mode"])
            # All paths and contents are checked again before committing any replacement.
            for name in [n for n, _ in prepared] + removals:
                if self._current(name) != changes[name][source_key]:
                    raise ValueError("file changed while preparing transaction")
            for name, temporary in prepared:
                os.replace(temporary, self._confined(name))
                replaced.append(name)
            for name in removals:
                self._path(name).unlink()
                replaced.append(name)
                self._prune(self._confined(name).parent)
        except BaseException:
            # Ordinary I/O failures roll back every replacement already committed.
            for name in reversed(replaced):
                path = self._confined(name)
                original = changes[name][source_key]
                if original is None:
                    path.unlink(missing_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(original)
                    os.chmod(path, changes[name]["mode"])
            raise
        finally:
            for _, temporary in prepared:
                temporary.unlink(missing_ok=True)
            for directory in reversed(made_dirs):
                self._prune(directory)

    def _prune(self, directory: Path) -> None:
        """Remove directories left empty by a removed created file, never above the allowed prefix."""
        floor = self.repo / self.allowed_prefix if self.allowed_prefix else self.repo
        while directory != floor and directory.is_relative_to(floor) and directory.is_dir() \
                and not directory.is_symlink() and not any(directory.iterdir()):
            directory.rmdir()
            directory = directory.parent

    def _apply_edits(self, args: dict) -> dict:
        self._require_version(args)
        edits = args["edits"]
        if not 1 <= len(edits) <= 32:
            raise ValueError("edits must contain 1 to 32 small replacements")
        changes: dict[str, dict] = {}
        created = {name for name, original in self._originals.items() if original is None}
        replacement_bytes = 0
        for position, edit in enumerate(edits, start=1):
            if not isinstance(edit, dict) or set(edit) != {"path", "old", "new"} or not all(isinstance(value, str) for value in edit.values()):
                # Name the offending edit and what is wrong with it: an earlier version answered only
                # "each edit must contain exactly string path, old, new", and a model that had written
                # "path": null could not tell which of three edits it was.
                found = sorted(edit) if isinstance(edit, dict) else type(edit).__name__
                wrong = ([name for name in ("path", "old", "new")
                          if isinstance(edit, dict) and name in edit and not isinstance(edit[name], str)]
                         if isinstance(edit, dict) else [])
                detail = (f"non-string {', '.join(wrong)}" if wrong else
                          f"fields {found}, missing {sorted({'path', 'old', 'new'} - set(found))}"
                          if isinstance(edit, dict) else "not an object")
                raise ValueError(f"edit {position} of {len(edits)}: {detail}; every edit needs exactly "
                                 "three string fields: path, old, new")
            if edit["old"] == edit["new"]:
                raise ValueError("replacement must change text")
            replacement_bytes += len(edit["old"].encode()) + len(edit["new"].encode())
            if replacement_bytes > 65_536:
                raise ValueError("edit batch exceeds 65536 replacement bytes")
            if edit["old"] == "":
                # An empty old creates a new file whose whole content is new.
                path = self._new_path(edit["path"])
                name = path.relative_to(self.repo).as_posix()
                if name in changes:
                    raise ValueError(f"{name} is already edited in this batch; create a file with one edit")
                created.add(name)
                if len(created) > MAX_NEW_FILES:
                    raise ValueError(f"at most {MAX_NEW_FILES} new files can be created in one run")
                changes[name] = {"before": None, "after": b"", "mode": 0o644, "replacements": 0}
                updated = edit["new"].encode("utf-8")
            else:
                name = self._confined(edit["path"]).relative_to(self.repo).as_posix()
                if name not in changes:
                    path, raw, _ = self._read_text(edit["path"])
                    if not raw.endswith(b"\n"):
                        raise ValueError("V0 patch replay limitation: editing a file without a final newline is unavailable")
                    changes[name] = {"before": raw, "after": raw, "mode": stat.S_IMODE(path.stat().st_mode), "replacements": 0}
                text = changes[name]["after"].decode("utf-8")
                if text.count(edit["old"]) != 1:
                    raise ValueError(f"old must occur exactly once in {name}")
                updated = text.replace(edit["old"], edit["new"], 1).encode("utf-8")
            if len(updated) > MAX_FILE_BYTES or b"\0" in updated or updated.startswith(ARCHIVE_MAGIC):
                raise ValueError("result must remain bounded UTF-8 text; NUL bytes and archive or "
                                 "executable content cannot be written")
            if not updated.endswith(b"\n"):
                raise ValueError("V0 patch replay limitation: edited and new files must end with a newline")
            changes[name]["after"] = updated
            changes[name]["replacements"] += 1
        if self.before_write is not None:
            # Give policy detached text, never mutable transaction arguments; None means the file is absent.
            proposed = []
            for name in sorted(set(self._originals) | set(changes)):
                current = self._current(name)
                original = self._originals[name] if name in self._originals else current
                after = changes[name]["after"] if name in changes else current
                if original is None and after is None:
                    continue
                proposed.append({"path": name,
                                 "before": None if original is None else original.decode("utf-8"),
                                 "after": None if after is None else after.decode("utf-8")})
            self.before_write(proposed)
        for name, record in changes.items():
            self._originals.setdefault(name, record["before"])
        # Keep the baseline even if an I/O failure also prevents rollback.
        self._atomic_write(changes, "after")
        self._last_edit = changes
        self.version += 1
        return {**self._state(), "status": "applied", "modified_paths": self.modified_paths,
                "created_paths": self.created_paths,
                "edits": [{"path": name, "created": item["before"] is None,
                           "before_sha256": _hash(item["before"]) if item["before"] is not None else None,
                           "after_sha256": _hash(item["after"]),
                           "replacements": item["replacements"]} for name, item in changes.items()]}

    def _show_diff(self, args: dict) -> dict:
        fragments, remaining, truncated = [], MAX_DIFF_CHARS, False
        for name in self.modified_paths:
            original = self._originals[name]
            before = original.decode("utf-8").splitlines(keepends=True) if original is not None else []
            _, raw, text = self._read_text(name)
            for fragment in difflib.unified_diff(before, text.splitlines(keepends=True),
                                                 fromfile="a/" + name if original is not None else "/dev/null",
                                                 tofile="b/" + name):
                if not fragment.endswith("\n"):
                    fragment += "\n\\ No newline at end of file\n"
                if len(fragment) > remaining:
                    fragments.append(fragment[:remaining])
                    truncated = True
                    remaining = 0
                    break
                fragments.append(fragment)
                remaining -= len(fragment)
            if not remaining:
                truncated = True
                break
        return {**self._state(), "diff": "".join(fragments), "truncated": truncated, "max_chars": MAX_DIFF_CHARS,
                "modified_paths": self.modified_paths}

    def _revert_last(self, args: dict) -> dict:
        self._require_version(args)
        if self._last_edit is None:
            raise ValueError("no unreverted edit batch available")
        changes = self._last_edit
        self._atomic_write(changes, "before")
        self._last_edit = None
        self.version += 1
        return {**self._state(), "status": "reverted", "modified_paths": self.modified_paths,
                "reverted_paths": sorted(changes)}

    def _validate(self, args: dict) -> dict:
        checks = []
        for name in self.modified_paths:
            _, raw, _ = self._read_text(name)
            checks.append({"path": name, "utf8_text": True, "bytes": len(raw), "sha256": _hash(raw)})
        return {**self._state(), "status": "text_consistency_checked", "checks": checks,
                "build_available": False, "tests_executed": False, "repair_success": None,
                "limitation": "No compiler, package code, tests, shell, Docker, network or validator was executed."}
