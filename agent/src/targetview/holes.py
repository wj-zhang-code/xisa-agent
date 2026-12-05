"""Rust module holes: a module declared only under cfg conditions that are false on the target and
true on the source (rustcfg). A port must add a target implementation there."""
from __future__ import annotations

import os

from . import rustcfg as RC


def _read(path, limit: int = 1 << 20) -> str:
    try:
        with open(path, "rb") as stream:
            return stream.read(limit).decode("utf-8", "replace")
    except OSError:
        return ""


def rust_holes(root: str, source: str, target: str) -> list[dict]:
    out = []
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x not in (".pc", ".git", "debian", "target", "vendor")]
        for n in names:
            if n.endswith(".rs"):
                path = os.path.join(d, n)
                for h in RC.module_holes(_read(path), source, target):
                    out.append({"name": "mod " + h["module"], "defined": [f"{os.path.relpath(path, root)}:{l}" for l in h["lines"]]})
    return out
