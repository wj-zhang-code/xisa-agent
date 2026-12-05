"""Repository path confinement, text decoding and inventory."""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import stat
from .common import ARCHIVE_SUFFIXES, MAX_FILE_BYTES, MAX_FILES, _binary, _integer



class PathMixin:
    """No traversal, symlinks, metadata or archive paths."""

    @staticmethod
    def _relative(value: str) -> PurePosixPath:
        if not isinstance(value, str) or not value or len(value) > 4096 or "\\" in value or "\x00" in value:
            raise ValueError("path must be a nonempty relative POSIX path")
        path = PurePosixPath(value)
        if path.is_absolute():
            # 9 of the 24 tool errors in three development versions were absolute paths: system files
            # (/usr/share/perl5/..., /usr/lib/.../cmake/...) and the log as /workspace/input/....
            # "forbidden" alone did not say that neither exists here.
            raise ValueError(f"{value} is an absolute path. Tools see only the package worktree, by "
                             "relative paths as list_files prints them; the build machine's system "
                             "files (/usr/...) are not in this sandbox, so read their behaviour from "
                             "the build log. The build log itself is read with read_log, whose query "
                             "finds a line in it.")
        if any(part in ("..", ".git", ".pc") for part in path.parts) or value in (".", "./"):
            raise ValueError("traversal, .git and .pc are forbidden")
        return path

    def _confined(self, value: str) -> Path:
        """Repository path inside the allowed prefix with no symlink on the way; may not exist yet."""
        relative = self._relative(value)
        normal = relative.as_posix()
        if self.allowed_prefix and normal != self.allowed_prefix and not normal.startswith(self.allowed_prefix + "/"):
            raise ValueError(f"path is outside allowed prefix {self.allowed_prefix!r}")
        current = self.repo
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("symlink path or parent is forbidden")
        return current

    def _path(self, value: str) -> Path:
        current = self._confined(value)
        if not current.exists():
            # Say only what is true.  An earlier version appended "create a new file with apply_edits
            # and an empty old" to every miss, so a model that wanted to READ input/scripts/sharedlib
            # (really scripts-build/, a directory) was invited to invent a file instead.
            raise ValueError(f"path does not exist: {value}; use list_files to see what the tree holds")
        if not current.is_file() or not stat.S_ISREG(current.stat().st_mode):
            raise ValueError(f"not an ordinary file: {value}; directories, symlinks and special files "
                             "cannot be read this way")
        if not current.resolve().is_relative_to(self.repo):
            raise ValueError("path escapes repo")
        return current

    def _new_path(self, value: str) -> Path:
        """Where a new ordinary text file may be created: absent, confined, every existing parent a directory."""
        current = self._confined(value)
        if current.exists():
            raise ValueError("file already exists; edit it with a nonempty old instead")
        if current.name.lower().endswith(ARCHIVE_SUFFIXES):
            raise ValueError("binary/archive files cannot be created")
        parent = current.parent
        while not parent.exists():
            parent = parent.parent
        if not parent.is_dir() or not parent.resolve().is_relative_to(self.repo):
            raise ValueError("a parent of the new file is not a directory inside the repo")
        return current

    def _read_text(self, value: str) -> tuple[Path, bytes, str]:
        path = self._path(value)
        if path.name.lower().endswith(ARCHIVE_SUFFIXES):
            raise ValueError("binary/archive files are not supported")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"file exceeds {MAX_FILE_BYTES} byte limit")
        data = path.read_bytes()
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("file grew beyond size limit")
        if _binary(data):
            raise ValueError("binary/archive content is not supported")
        decoded = data.decode("utf-8")
        return path, data, decoded

    def _inventory(self) -> tuple[list[dict], dict]:
        start = self.repo / self.allowed_prefix if self.allowed_prefix else self.repo
        current = self.repo
        for part in PurePosixPath(self.allowed_prefix).parts if self.allowed_prefix else ():
            current /= part
            if current.is_symlink():
                raise ValueError("allowed prefix contains a symlink parent")
        if start.is_symlink() or not start.is_dir():
            raise ValueError("allowed prefix must be an ordinary directory")
        files, stack, examined, truncated = [], [start], 0, False
        while stack:
            directory = stack.pop()
            with os.scandir(directory) as stream:
                # Sorting only the bounded prefix avoids consuming an unbounded directory.
                entries = []
                for entry in stream:
                    examined += 1
                    if examined > MAX_FILES:
                        truncated = True
                        break
                    entries.append(entry)
            for entry in sorted(entries, key=lambda item: item.name):
                if entry.name in (".git", ".pc") or entry.is_symlink():
                    continue
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    stack.append(path)
                elif entry.is_file(follow_symlinks=False):
                    files.append({"path": path.relative_to(self.repo).as_posix(), "bytes": entry.stat(follow_symlinks=False).st_size})
            if truncated:
                break
        return sorted(files, key=lambda item: item["path"]), {"tree_entry_limit": MAX_FILES, "tree_entries_examined": min(examined, MAX_FILES),
                "tree_truncated": truncated, "path_scope": self.allowed_prefix or ".", "excluded": ["symlinks", ".git", ".pc"]}

    def _list_files(self, args: dict) -> dict:
        offset = _integer(args, "offset", 0, 0)
        limit = _integer(args, "limit", 40, 1, 100)
        files, scope = self._inventory()
        query = args.get("query", "")
        matches = [item for item in files if query in item["path"]]
        selected = matches[offset:offset + limit]
        more = offset + len(selected) < len(matches)
        return {**self._state(), **scope, "files": selected, "query": query, "matched_files_in_scope": len(matches),
                "offset": offset, "next_offset": offset + len(selected) if more else None, "truncated": more or scope["tree_truncated"]}
