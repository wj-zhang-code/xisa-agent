"""Rust #[cfg(...)] presence under a target, and presence holes: a module name declared under cfg
attributes where no declaration is active on the target although one is active on the source."""
from __future__ import annotations

import re

ARCH = {"x86_64": "x86_64", "aarch64": "aarch64", "riscv64": "riscv64"}
ATTR = re.compile(r"#\[cfg\((.*)\)\]\s*$")
MOD = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_]\w*)\s*[;{]")


def _eval(expr: str, arch: str):
    expr = expr.strip()
    m = re.match(r"^(all|any|not)\s*\((.*)\)$", expr, re.S)
    if m:
        args, depth, cur = [], 0, ""
        for ch in m.group(2):
            if ch == "," and depth == 0:
                args.append(cur); cur = ""; continue
            depth += ch == "("
            depth -= ch == ")"
            cur += ch
        if cur.strip():
            args.append(cur)
        vals = [_eval(a, arch) for a in args]
        if m.group(1) == "not":
            return None if vals[0] is None else not vals[0]
        if m.group(1) == "all":
            return False if False in vals else (None if None in vals else True)
        return True if True in vals else (None if None in vals else False)
    kv = re.match(r'^(\w+)\s*=\s*"([^"]*)"$', expr)
    if kv:
        key, value = kv.groups()
        if key == "target_arch":
            return value == ARCH[arch]
        if key == "target_os":
            return value == "linux"
        if key == "target_family":
            return value == "unix"
        if key == "target_pointer_width":
            return value == "64"
        if key == "target_endian":
            return value == "little"
        return None
    if expr in ("unix",):
        return True
    if expr in ("windows",):
        return False
    return None


def module_holes(text: str, source: str, target: str) -> list[dict]:
    """Module names whose every declaration is inactive on the target while one is active on the source."""
    lines = text.split("\n")
    decls = {}
    pending = []
    for i, line in enumerate(lines):
        a = ATTR.search(line.strip())
        if a:
            pending.append(a.group(1)); continue
        if line.strip().startswith("#["):
            continue
        m = MOD.match(line)
        if m:
            conds = pending or []
            on_t = [_eval(c, target) for c in conds] if conds else [True]
            on_s = [_eval(c, source) for c in conds] if conds else [True]
            t = False if False in on_t else (None if None in on_t else True)
            s = False if False in on_s else (None if None in on_s else True)
            decls.setdefault(m.group(1), []).append({"line": i + 1, "target": t, "source": s})
        pending = []
    holes = []
    for name, ds in decls.items():
        if all(d["target"] is False for d in ds) and any(d["source"] is True for d in ds):
            holes.append({"module": name, "lines": [d["line"] for d in ds]})
    return holes
