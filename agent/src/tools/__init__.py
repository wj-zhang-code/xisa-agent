"""Bounded text-only repair tools: no shell, network, package code or builds.

Lines are 1-based; character columns are 0-based and end-exclusive.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .edits import EditMixin
from .evidence import EvidenceMixin
from .paths import PathMixin
from .search import SearchMixin
from .specs import TOOL_SPECS, _check_args, clamped_arguments, normalized_arguments
from .common import CHUNK_BYTES, MAX_INDEX_ANCHORS

__all__ = ["RepairTools", "TOOL_SPECS"]


class RepairTools(PathMixin, EvidenceMixin, SearchMixin, EditMixin):
    _check_args = staticmethod(_check_args)

    def __init__(self, repo: Path, log: Path, *, allowed_prefix: str = "", output: Path | None = None,
                 before_write=None):
        repo = Path(repo)
        if repo.is_symlink() or not repo.is_dir():
            raise ValueError("repo must be an ordinary directory")
        self.repo = repo.resolve()
        self.log = Path(log)
        self.output = Path(output) if output is not None else None
        self.allowed_prefix = self._relative(allowed_prefix).as_posix() if allowed_prefix else ""
        self.version = 0
        self._originals: dict[str, bytes] = {}
        self._last_edit: dict[str, dict] | None = None
        self._indexes: dict[str, dict] = {}
        self.before_write = before_write

    @property
    def tool_specs(self) -> dict:
        """Fresh per-Case schemas; use after initial_observation for cached indexing."""
        specs = deepcopy(TOOL_SPECS)
        specs["read_log"]["parameters"]["properties"]["anchor"]["enum"] = self._available_anchor_names(self._index(self.log))
        return specs

    def execute(self, action: str, arguments: dict) -> dict:
        if not isinstance(action, str) or action not in TOOL_SPECS:
            raise ValueError("unknown tool action")
        # _check_args rewrites a few tolerated aliases (list_files path_query -> query), so the
        # handler must receive what it validated, not the caller's dict.
        arguments, moved = clamped_arguments(action, normalized_arguments(action, arguments))
        self._check_args(action, arguments)
        result = getattr(self, "_" + action)(normalized_arguments(action, arguments))
        if moved and isinstance(result, dict):
            result = {**result, "arguments_bounded": moved}
        return result

    def initial_observation(self) -> dict:
        index = self._index(self.log)
        def signal_excerpt(signal: dict, anchor: str) -> dict:
            line, column, _ = self._position(self.log, index, signal["byte"])
            center = self._window_stream(self.log, index, line, 1, max(0, column - 180), 1000)
            context = self._context_window(self.log, index, line, 2, 2, 1800)
            return {**signal, "anchor": anchor, "column": column, "line_number_known": True,
                    "text": center["text"], "locator": center["locator"],
                    "context": context["text"], "context_locator": context["locator"]}
        # The tail and the last signals are the same flood of lines: for ten of eleven Cases in one
        # development run, the last-signal excerpts fell wholly inside the 40-line tail, 4-8 of 7-8
        # lines each.
        # Give the tail only the lines the signal excerpts do not already show, at the readers'
        # column, so the end of the log is still visible without being sent twice.
        excerpts = [signal_excerpt(item, f"first_signal:{number}")
                    for number, item in enumerate(index["first_signals"])]
        excerpts += [signal_excerpt(item, f"last_signal:{number}")
                     for number, item in enumerate(index["last_signals"])]
        tail_byte = max(0, index["bytes"] - 3000)
        line, column, _ = self._position(self.log, index, tail_byte)
        tail = self._window_stream(self.log, index, line, 40, column, 3500)
        shown = set()
        for excerpt in excerpts:
            context = excerpt.get("context_locator") or {}
            if context.get("lines"):
                shown.update(range(context["lines"][0], context["lines"][1] + 1))
        tail_lines = tail["locator"].get("lines") if isinstance(tail.get("locator"), dict) else None
        if shown and tail_lines:
            kept = [text for offset, text in enumerate((tail["text"] or "").splitlines())
                    if tail_lines[0] + offset not in shown]
            dropped = len((tail["text"] or "").splitlines()) - len(kept)
            if kept:
                tail["text"] = "\n".join(kept)
                tail["locator"] = {**tail["locator"], "skipped_lines": dropped,
                                   "skipped_reason": "already shown by the last_signals excerpts above"}
            else:
                tail = {"locator": {}, "truncated": False, "covered_by":
                        "every line of the tail is already in the last_signals excerpts above"}
        return {**self._state(), "source_policy": "ordinary UTF-8 text; safe V0 edit transactions; no execution",
                "log": {"log_bytes": index["bytes"], "log_sha256": index["sha256"],
                        "index_scan_complete": True, "scanned_bytes": index["bytes"],
                        "total_lines": index["total_lines"], "signal_count": index["signal_count"],
                        "signal_policy": "generic textual cues, not root-cause labels",
                        "available_anchor_names": self._available_anchor_names(index),
                        "first_signals": excerpts[:len(index["first_signals"])],
                        "last_signals": excerpts[len(index["first_signals"]):],
                        "tail": {"byte_start": tail_byte, **tail},
                        "sparse_anchor_count": len(index["anchors"]),
                        "sparse_anchor_stride_bytes": index["anchor_stride_bytes"],
                        "anchor_policy": "line boundary anchors separated by a byte stride; dynamically thinned",
                        "index_memory_limits": {"block_bytes": CHUNK_BYTES, "anchors": MAX_INDEX_ANCHORS,
                                                "first_signals": 3, "last_signals": 3}},
                "files": self._list_files({"limit": 40}), "build_available": False, "tools": list(TOOL_SPECS)}
