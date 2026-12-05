"""Streaming full-file indexes, windows and literal matching."""
from __future__ import annotations

from bisect import bisect_right
from collections import deque
import codecs
import hashlib
from pathlib import Path
import re
from .common import (
    ARCHIVE_MAGIC,
    CHUNK_BYTES,
    MAX_INDEX_ANCHORS,
    MAX_READ_FILE_BYTES,
    MAX_TEXT_CHARS,
    LINE_COUNT_LIMIT,
    _identity,
    _integer,
)


_SIGNAL = re.compile(rb"\b(?:error|fatal|failed|undefined reference|traceback|assertion|exception)\b", re.I)


class EvidenceMixin:
    """Bounded-memory indexes over logs and sources."""

    @staticmethod
    def _available_anchor_names(index: dict) -> list[str]:
        return (["first", "last", "tail"] +
                [f"first_signal:{number}" for number in range(len(index["first_signals"]))] +
                [f"last_signal:{number}" for number in range(len(index["last_signals"]))])

    @staticmethod
    def _window_args(args: dict) -> tuple[int, int, int, int]:
        return (_integer(args, "start_line", 1, 1), _integer(args, "line_count", 40, 1, LINE_COUNT_LIMIT),
                _integer(args, "char_start", 0, 0), _integer(args, "max_chars", 6_000, 64, MAX_TEXT_CHARS))

    def _index(self, path: Path, *, source: bool = False, max_bytes: int | None = None) -> dict:
        if path.is_symlink() or not path.is_file():
            raise ValueError("evidence must be an ordinary file")
        identity = _identity(path)
        if max_bytes is not None and identity[2] > max_bytes:
            raise ValueError(f"file exceeds max_file_bytes={max_bytes}; explicitly increase this "
                             f"read protection up to {MAX_READ_FILE_BYTES} or select another file")
        key = str(path)
        old = self._indexes.get(key)
        if old is not None and old["identity"] == identity and old["source"] == source:
            return old
        anchors = [(1, 0)]
        stride = CHUNK_BYTES
        first, last = [], deque(maxlen=3)
        signals = 0
        digest = hashlib.sha256()
        line, offset, carry, last_match = 1, 0, b"", -1
        decoder = codecs.getincrementaldecoder("utf-8")("strict") if source else None
        ends_newline = False
        with path.open("rb") as stream:
            while data := stream.read(CHUNK_BYTES):
                digest.update(data)
                if source:
                    # Same rule as _read_text and the official patch generator: NUL, invalid
                    # UTF-8 or an archive magic, not every C0 control byte (an earlier version
                    # refused to index a Makefile.in whose ANSI colour definitions contain ESC).
                    if b"\0" in data or (offset == 0 and data.startswith(ARCHIVE_MAGIC)):
                        raise ValueError("binary/archive content is not supported")
                    try:
                        decoder.decode(data, final=False)
                    except UnicodeDecodeError as exc:
                        raise ValueError("source file is not valid UTF-8") from exc
                else:
                    combined = carry + data
                    base = offset - len(carry)
                    base_line = line - carry.count(b"\n")
                    for match in _SIGNAL.finditer(combined):
                        byte = base + match.start()
                        # Carry protects words across block boundaries; skip duplicates.
                        if byte <= last_match:
                            continue
                        last_match = byte
                        signal = {"byte": byte, "line": base_line + combined.count(b"\n", 0, match.start()),
                                  "signal": match.group().decode("ascii", errors="replace")}
                        signals += 1
                        if len(first) < 3:
                            first.append(signal)
                        last.append(signal)
                    carry = combined[-128:]
                line += data.count(b"\n")
                boundary = data.rfind(b"\n")
                if boundary >= 0:
                    anchor_byte = offset + boundary + 1
                    if anchor_byte - anchors[-1][1] >= stride:
                        anchors.append((line, anchor_byte))
                        if len(anchors) > MAX_INDEX_ANCHORS:
                            anchors = anchors[::2]
                            stride *= 2
                offset += len(data)
                ends_newline = data.endswith(b"\n")
        if source:
            try:
                decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                raise ValueError("source file is not valid UTF-8") from exc
        if _identity(path) != identity:
            raise ValueError("evidence changed while indexing; retry the observation")
        index = {"identity": identity, "source": source, "bytes": offset, "sha256": digest.hexdigest(),
                 "anchors": anchors, "anchor_lines": [item[0] for item in anchors],
                 "anchor_bytes": [item[1] for item in anchors], "anchor_stride_bytes": stride,
                 "total_lines": line - 1 if ends_newline or not offset else line,
                 "first_signals": first, "last_signals": list(last), "signal_count": signals}
        # Avoid retaining indexes for every file encountered by a large tree search.
        if len(self._indexes) >= 32 and key not in self._indexes:
            victim = next((name for name in self._indexes if name != str(self.log)), None)
            if victim is not None:
                del self._indexes[victim]
        self._indexes[key] = index
        return index

    @staticmethod
    def _seek_line(stream, index: dict, line: int) -> int:
        chosen = max(0, bisect_right(index["anchor_lines"], line) - 1)
        current, offset = index["anchors"][chosen]
        stream.seek(offset)
        while current < line:
            data = stream.read(CHUNK_BYTES)
            if not data:
                return stream.tell()
            count = data.count(b"\n")
            if current + count < line:
                current += count
                continue
            location = -1
            for _ in range(line - current):
                location = data.find(b"\n", location + 1)
            stream.seek(location + 1 - len(data), 1)
            return stream.tell()
        return offset

    @staticmethod
    def _position(path: Path, index: dict, byte: int) -> tuple[int, int, int]:
        """Return line, character column, line-start byte without loading a long line."""
        if not 0 <= byte <= index["bytes"]:
            raise ValueError("byte_start exceeds evidence size")
        chosen = max(0, bisect_right(index["anchor_bytes"], byte) - 1)
        line, start = index["anchors"][chosen]
        column, line_start = 0, start
        decoder = codecs.getincrementaldecoder("utf-8")("surrogateescape")
        with path.open("rb") as stream:
            stream.seek(start)
            while stream.tell() < byte:
                raw = stream.read(min(CHUNK_BYTES, byte - stream.tell()))
                # Arbitrary byte anchors may fall inside a UTF-8 character. Snap
                # their display column down to the preceding character boundary.
                text = decoder.decode(raw, final=False)
                newline_count = text.count("\n")
                if newline_count:
                    line += newline_count
                    column = len(text) - text.rfind("\n") - 1
                    line_start = stream.tell() - len(raw) + raw.rfind(b"\n") + 1
                else:
                    column += len(text)
        return line, column, line_start

    @staticmethod
    def _visible(text: str) -> str:
        return re.sub(r"[\udc80-\udcff]", "\ufffd", text)

    def _window_stream(self, path: Path, index: dict, start: int, count: int, column: int, cap: int) -> dict:
        output, rows = [], []
        remaining = cap
        next_line, next_column, next_byte = start, column, None
        with path.open("rb") as stream:
            self._seek_line(stream, index, start)
            for number in range(start, start + count):
                if stream.tell() >= index["bytes"]:
                    next_line, next_column, next_byte = None, None, None
                    break
                wanted = column if number == start else 0
                skip, actual_column = wanted, 0
                prefix = f"L{number} C{wanted}: "
                room = remaining - len(prefix) - 1
                if room <= 0:
                    next_line, next_column, next_byte = number, wanted, stream.tell()
                    break
                while True:
                    raw_start = stream.tell()
                    raw = stream.readline(CHUNK_BYTES)
                    final = raw.endswith(b"\n") or stream.tell() == index["bytes"]
                    decoder = codecs.getincrementaldecoder("utf-8")("surrogateescape")
                    text = decoder.decode(raw, final=final)
                    pending = decoder.getstate()[0]
                    if pending:
                        stream.seek(-len(pending), 1)
                        raw = raw[:-len(pending)]
                    content = text.rstrip("\r\n") if final else text
                    if skip > len(content) or (skip == len(content) and not final):
                        if final:
                            raise ValueError("char_start exceeds selected line length")
                        skip -= len(content)
                        actual_column += len(content)
                        continue
                    snippet = content[skip:skip + room]
                    begin = raw_start + len(content[:skip].encode("utf-8", errors="surrogateescape"))
                    end = begin + len(snippet.encode("utf-8", errors="surrogateescape"))
                    reached_end = final and skip + len(snippet) == len(content)
                    output.append(prefix + self._visible(snippet))
                    rows.append({"line": number, "column_start": actual_column + skip,
                                 "column_end": actual_column + skip + len(snippet),
                                 "byte_start": begin, "byte_end": end,
                                 "line_complete": wanted == 0 and reached_end,
                                 "line_number_known": True})
                    remaining -= len(prefix) + len(snippet) + 1
                    if reached_end:
                        next_line, next_column, next_byte = number + 1, 0, stream.tell()
                    else:
                        next_line, next_column, next_byte = number, actual_column + skip + len(snippet), end
                    break
                if not reached_end:
                    break
        more = next_byte is not None and next_byte < index["bytes"]
        return {"text": "\n".join(output), "locator": self._locator(rows),
                "next_line": next_line if more else None, "next_char_start": next_column if more else None,
                "next_byte": next_byte if more else None, "truncated": more,
                "line_number_base": 1, "column_number_base": 0, "column_end_exclusive": True}

    @staticmethod
    def _locator(rows: list[dict]) -> dict:
        """Where the returned text sits, one summary per window instead of one record per line.

        A window used to carry a row per line with seven fields each: one development run put 43,710
        such rows into requests, 71 % of every read_file payload and 5.4 M characters over the run,
        for byte and column offsets no consumer in this Agent reads.  What a caller needs is where
        the window starts and ends and whether any line is partial; ``columns`` covers the one case
        the summary cannot: a line that starts past column 0 or ends before the line does.
        """
        if not rows:
            return {}
        first, last = rows[0], rows[-1]
        summary = {"lines": [first["line"], last["line"]],
                   "byte_range": [first["byte_start"], last["byte_end"]],
                   "all_lines_complete": all(row["line_complete"] for row in rows)}
        partial = [{"line": row["line"], "columns": [row["column_start"], row["column_end"]]}
                   for row in rows if not row["line_complete"]]
        if partial:
            summary["partial_lines"] = partial
        return summary

    @staticmethod
    def _matches(path: Path, needle: bytes, start: int, end: int):
        """Yield exact matches wholly inside [start,end), retaining overlap across blocks."""
        overlap, offset = b"", start
        last = -1
        with path.open("rb") as stream:
            stream.seek(start)
            while offset < end:
                raw = stream.read(min(CHUNK_BYTES, end - offset))
                if not raw:
                    break
                combined = overlap + raw
                base = offset - len(overlap)
                at = combined.find(needle)
                while at >= 0:
                    byte = base + at
                    if byte > last:
                        yield byte, offset + len(raw)
                        last = byte
                    at = combined.find(needle, at + 1)
                overlap = combined[-(len(needle) - 1):] if len(needle) > 1 else b""
                offset += len(raw)

    def _context_window(self, path: Path, index: dict, line: int, before: int, after: int, cap: int) -> dict:
        """Give each context line room so one huge line cannot hide later lines."""
        begin, end = max(1, line - before), min(index["total_lines"], line + after)
        if end < begin:
            return {"text": "", "locator": {}, "truncated": False}
        share = max(64, cap // (end - begin + 1))
        windows = [self._window_stream(path, index, number, 1, 0, share)
                   for number in range(begin, end + 1)]
        locators = [window["locator"] for window in windows if window["locator"]]
        summary = {}
        if locators:
            summary = {"lines": [locators[0]["lines"][0], locators[-1]["lines"][1]],
                       "byte_range": [locators[0]["byte_range"][0], locators[-1]["byte_range"][1]],
                       "all_lines_complete": all(item["all_lines_complete"] for item in locators)}
            partial = [item for locator in locators for item in locator.get("partial_lines", [])]
            if partial:
                summary["partial_lines"] = partial
        return {"text": "\n".join(window["text"] for window in windows), "locator": summary,
                "truncated": any(not item["all_lines_complete"] for item in locators)}

    def _anchor_byte(self, args: dict, index: dict) -> int:
        if "byte_start" in args and "anchor" in args:
            raise ValueError("choose byte_start or anchor")
        if "byte_start" in args:
            return _integer(args, "byte_start", 0, 0, index["bytes"])
        anchor = args.get("anchor")
        if anchor is None or anchor == "first":
            with self.log.open("rb") as stream:
                return self._seek_line(stream, index, _integer(args, "start_line", 1, 1))
        if anchor == "tail":
            return max(0, index["bytes"] - 3000)
        if anchor == "last":
            return index["last_signals"][-1]["byte"] if index["last_signals"] else max(0, index["bytes"] - 3000)
        match = re.fullmatch(r"(first|last)_signal:([0-2])", anchor)
        if match:
            signals = index[match.group(1) + "_signals"]
            at = int(match.group(2))
            if at >= len(signals):
                raise ValueError(f"anchor {anchor!r} is unavailable for this log. "
                                 f"Available: {self._available_anchor_names(index)!r}; "
                                 "copy an exact listed value or use byte_start")
            return signals[at]["byte"]
        raise ValueError(f"anchor must be one of {self._available_anchor_names(index)!r}; copy an exact listed value")
