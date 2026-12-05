"""Shared limits and small helpers for bounded text repair tools."""
from __future__ import annotations

import hashlib
from pathlib import Path

MAX_FILES = 20_000
MAX_FILE_BYTES = 2 * 1024 * 1024
# The whole candidate as one diff: the review shows it in full and finish needs it shown in full.
# An earlier limit of 16,000 stopped rust-subversion's c_char fix at 15,955 characters; the next
# twelve edit batches were refused and the delivered candidate did not build.
MAX_DIFF_CHARS = 32_000
MAX_TEXT_CHARS = 12_000
LINE_COUNT_LIMIT = 400  # one read of a 299-line C file was refused at 200 (libevtx)
ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".gz", ".xz", ".bz2", ".zst", ".zip", ".7z", ".deb", ".rpm", ".a", ".so", ".o", ".pdf")
ARCHIVE_MAGIC = (b"PK\x03\x04", b"\x1f\x8b", b"\x7fELF", b"!<arch>\n")


def _binary(data: bytes) -> bool:
    """Non-text by the rule the official patch generator applies (Starter Kit 0.1.0-rc.5 generate_patch.py).

    Only NUL, invalid UTF-8 or an archive/executable magic makes a file unreadable here.  An earlier
    version also rejected every C0 control byte except tab/newline/CR, so a Makefile.in carrying ANSI
    colour definitions ("\\x1b[0;31m", 7 bytes) was reported as binary and could not be read.
    """
    if data.startswith(ARCHIVE_MAGIC) or b"\0" in data:
        return True
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False



def _schema(description: str, properties: dict, required: tuple[str, ...] = ()) -> dict:
    return {"description": description, "parameters": {"type": "object", "properties": properties,
            "required": list(required), "additionalProperties": False}}


CHUNK_BYTES = 64 * 1024
MAX_INDEX_ANCHORS = 4096
MAX_LOG_SCAN = 64 * 1024 * 1024
MAX_SOURCE_SCAN = 64 * 1024 * 1024
MAX_READ_FILE_BYTES = 256 * 1024 * 1024
DEFAULT_READ_FILE_BYTES = 16 * 1024 * 1024


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _integer(args: dict, name: str, default: int, minimum: int, maximum: int | None = None) -> int:
    value = args.get(name, default)
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum if maximum is not None else 'unbounded'}]")
    return value


def _identity(path: Path) -> tuple[int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
