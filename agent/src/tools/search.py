"""Log reading and source reading/search actions."""
from __future__ import annotations

from pathlib import Path

from .common import (
    ARCHIVE_SUFFIXES,
    DEFAULT_READ_FILE_BYTES,
    MAX_FILE_BYTES,
    MAX_LOG_SCAN,
    MAX_READ_FILE_BYTES,
    MAX_SOURCE_SCAN,
    _identity,
    _integer,
)



class SearchMixin:
    """read_log, read_file and search_source."""

    def _read_log(self, args: dict) -> dict:
        index = self._index(self.log)
        start, count, column, cap = self._window_args(args)
        byte = self._anchor_byte(args, index)
        before = _integer(args, "before_lines", 0, 0, 10)
        budget = _integer(args, "scan_bytes", MAX_LOG_SCAN, 1, MAX_LOG_SCAN)
        end = min(index["bytes"], byte + budget)
        query, hit = args.get("query"), None
        scanned_end = end
        if query is not None:
            if not query or len(query) > 2048:
                raise ValueError("query must contain 1 to 2048 characters")
            if budget < len(query.encode()):
                raise ValueError("scan_bytes must be at least the UTF-8 query byte length")
            match = next(self._matches(self.log, query.encode(), byte, end), None)
            if match is not None:
                at, scanned_end = match
                line, char, _ = self._position(self.log, index, at)
                hit = {"line": line, "column": char, "byte": at, "line_number_known": True}
                start = max(1, line - before)
                count = max(count, line - start + 1)
                if "char_start" not in args:
                    column = max(0, char - cap // 3) if not before else 0
        elif "byte_start" in args or "anchor" in args:
            start, char, _ = self._position(self.log, index, byte)
            if "char_start" not in args:
                column = max(0, char - cap // 3) if args.get("anchor", "").endswith((":0", ":1", ":2")) or args.get("anchor") == "last" else char
        reached_eof = scanned_end == index["bytes"]
        complete = byte == 0 and reached_eof
        next_scan = max(byte + 1, scanned_end - len(query.encode()) + 1) if query and not reached_eof else None
        if hit is not None:
            # Continue after this occurrence rather than after a read-ahead block;
            # several useful matches may share the same 64 KiB block.
            next_scan = hit["byte"] + 1 if hit["byte"] + 1 < index["bytes"] else None
        scope = {"log_bytes": index["bytes"], "log_sha256": index["sha256"],
                 "index_scan_complete": True, "total_lines": index["total_lines"],
                 "scan_byte_start": byte, "scan_byte_end": scanned_end,
                 "scanned_bytes": scanned_end - byte, "scan_limit_bytes": budget,
                 "scan_complete": complete, "scan_interval_complete": scanned_end == end,
                 "next_scan_byte": next_scan,
                 "query_match": hit, "text_decoding": "UTF-8; individual invalid bytes replaced",
                 "no_match_scope": "literal matches wholly inside the reported byte interval only"}
        if query is not None and hit is None:
            return {**self._state(), **scope, "query": query, "text": "", "locator": {}, "truncated": not complete}
        window = self._window_stream(self.log, index, start, count, column, cap)
        if query is None and window["locator"]:
            # The scan interval is the window's own byte span; reading it from the locator summary
            # keeps this from needing the per-line records the payload no longer carries.
            begin, end = window["locator"]["byte_range"]
            scope.update({"scan_byte_start": begin, "scan_byte_end": end, "scanned_bytes": end - begin,
                          "scan_complete": not window["truncated"] and start == 1 and column == 0,
                          "scan_interval_complete": True, "scan_kind": "displayed text window"})
        if _identity(self.log) != index["identity"]:
            raise ValueError("log changed while reading")
        return {**self._state(), **scope, **window}

    def _source_index(self, value: str, max_bytes: int) -> tuple[Path, dict]:
        path = self._path(value)
        if path.name.lower().endswith(ARCHIVE_SUFFIXES):
            raise ValueError("binary/archive files are not supported")
        return path, self._index(path, source=True, max_bytes=max_bytes)

    def _read_file(self, args: dict) -> dict:
        maximum = _integer(args, "max_file_bytes", DEFAULT_READ_FILE_BYTES, 1, MAX_READ_FILE_BYTES)
        path, index = self._source_index(args["path"], maximum)
        start, count, column, cap = self._window_args(args)
        if "byte_start" in args:
            byte = _integer(args, "byte_start", 0, 0, index["bytes"])
            start, char, _ = self._position(path, index, byte)
            if "char_start" not in args:
                column = char
        result = self._window_stream(path, index, start, count, column, cap)
        if _identity(path) != index["identity"]:
            raise ValueError("source changed while reading")
        return {**self._state(), "path": path.relative_to(self.repo).as_posix(),
                "file_bytes": index["bytes"], "sha256": index["sha256"],
                "total_lines": index["total_lines"], "validation_scope": "entire file",
                "max_file_bytes": maximum, "edit_limit_bytes": MAX_FILE_BYTES, **result}

    def _search_source(self, args: dict) -> dict:
        query = args["query"]
        if not query or len(query) > 2048:
            raise ValueError("query must contain 1 to 2048 characters")
        offset = _integer(args, "offset", 0, 0)
        limit = _integer(args, "limit", 20, 1, 50)
        budget = _integer(args, "scan_bytes", MAX_SOURCE_SCAN, 1, MAX_SOURCE_SCAN)
        if budget < len(query.encode()):
            raise ValueError("scan_bytes must be at least the UTF-8 query byte length")
        maximum = _integer(args, "max_file_bytes", DEFAULT_READ_FILE_BYTES, 1, MAX_READ_FILE_BYTES)
        # Default stays 1; the ceiling rose because four calls in one development run asked for 4-6
        # lines to see a recursive-make or a template context, and were refused outright.
        context = _integer(args, "context_lines", 1, 0, 8)
        byte_start = _integer(args, "byte_start", 0, 0)
        if byte_start and "path" not in args:
            raise ValueError("source byte_start requires an exact path")
        if "path" in args:
            path = self._path(args["path"])
            files = [{"path": path.relative_to(self.repo).as_posix(), "bytes": path.stat().st_size}]
            scope = {"path_scope": args["path"], "tree_truncated": False}
        else:
            files, scope = self._inventory()
        matches, ranges, skipped = [], [], []
        seen, scanned, scanned_files, remaining, context_chars = 0, 0, 0, budget, 6000
        wholly_scanned = 0
        match_hashes: dict[str, list[str]] = {}  # one sha256 per file, not per match
        whole = False  # set per file; the loop may not run at all
        complete = not scope["tree_truncated"]
        more = False
        next_scan = None
        for item in files:
            if args.get("path_query", "") not in item["path"]:
                continue
            if remaining <= 0:
                complete = False
                break
            length = min(max(0, item["bytes"] - byte_start), remaining)
            end = byte_start + length
            try:
                path, index = self._source_index(item["path"], maximum)
            except ValueError as exc:
                if len(skipped) < 20:
                    skipped.append({"path": item["path"], "reason": str(exc), "file_bytes": item["bytes"]})
                complete = False
                # A skipped file was not queried; never report its bytes as
                # searched. Charge its bounded validation attempt to the budget.
                remaining -= min(length, maximum) if item["bytes"] <= maximum else 0
                continue
            if byte_start > index["bytes"]:
                raise ValueError("byte_start exceeds source size")
            scanned_files += 1
            scanned_end, previous_line = end, None
            for at, consumed_end in self._matches(path, query.encode(), byte_start, end):
                line, column, _ = self._position(path, index, at)
                if line == previous_line:
                    continue
                previous_line = line
                seen += 1
                if seen <= offset:
                    continue
                if len(matches) >= limit or context_chars < 64:
                    more, complete, scanned_end = True, False, consumed_end
                    next_scan = at if "path" in args else None
                    break
                excerpt = self._context_window(path, index, line, context, context, min(1200, context_chars))
                # A long preceding or matching line can fill the context window;
                # always include a centered view of the actual match as well.
                center = self._window_stream(path, index, line, 1, max(0, column - 160), min(700, context_chars))
                context_chars -= len(center["text"]) + len(excerpt["text"])
                # The match already carries its own line, column and byte: a per-match locator
                # summary would repeat them.  Only the context's line span is new information.
                # ``line_number_known`` was true on every match ever recorded, and ``lines_shown``
                # was [line, line] on all 2,351 matches of a replay: the centred view is one line
                # by construction, so both said nothing a reader could use.
                spans = excerpt["locator"].get("lines")
                # ``text`` was the centred view of the matching line, and on every one of 2,378
                # matches in a replay that line already appeared verbatim inside ``context``.  The
                # view is only new information when the context had to cut the line short, so it
                # is sent then and omitted otherwise.
                record = {"path": item["path"], "line": line, "column": column, "byte": at,
                          "context": excerpt["text"],
                          "context_lines": spans if spans else None,
                          "context_truncated": excerpt["truncated"]}
                if excerpt["truncated"]:
                    record["text"] = center["text"]
                matches.append(record)
                match_hashes.setdefault(index["sha256"], []).append(item["path"])
            consumed = scanned_end - byte_start
            scanned += consumed
            remaining -= consumed
            whole = byte_start == 0 and scanned_end == index["bytes"] and not more
            if whole:
                wholly_scanned += 1
            elif len(ranges) < 64:
                # Only a partially scanned file needs its span stated: a file read in full says
                # nothing a reader can act on beyond "it was searched", which scanned_files and
                # wholly_scanned already say.  One development run listed 1,839 spans, 99 % of them
                # whole files, at 103 characters each; no code in this Agent reads the table.
                ranges.append({"path": item["path"], "byte_start": byte_start, "byte_end": scanned_end})
            if scanned_end < index["bytes"]:
                complete = False
                if "path" in args and not more:
                    next_scan = max(byte_start + 1, scanned_end - len(query.encode()) + 1)
            if _identity(path) != index["identity"]:
                raise ValueError("source changed while scanning")
            if more:
                break
        return {**self._state(), **scope, "query": query, "path_query": args.get("path_query", ""),
                "matches": matches, "matching_lines_observed": seen, "offset": offset,
                "next_offset": offset + len(matches) if more else None,
                "next_scan_byte": next_scan, "scanned_bytes": scanned, "scan_limit_bytes": budget,
                "scanned_files": scanned_files, "wholly_scanned_files": wholly_scanned,
                "match_file_sha256": {digest: sorted(set(paths)) for digest, paths in match_hashes.items()},
                "partial_scan_ranges": ranges, "partial_scan_ranges_truncated": len(ranges) >= 64,
                "skipped_files": skipped,
                "scan_complete": complete, "truncated": more or not complete,
                "query_enumeration_complete": not more,
                "no_match_scope": "literal matches wholly in reported eligible source byte intervals only",
                "hash_validation_scope": "entire eligible file; streamed and cached separately from query scan"}
