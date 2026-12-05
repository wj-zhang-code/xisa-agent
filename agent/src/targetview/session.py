"""Target-view checks of the current candidate, for the review the model sees (information only).

For each candidate the controller looks at the edited C/C++ files as the target compiler sees them
(other architectures' #if branches removed) and compares them with their original text:
  structure  new brace or scope problems on the lines the target configuration keeps;
  holes      Rust modules declared for the source architecture but not for the target, at the start
             and for the current tree after the candidate.
Findings are never a reason to reject a candidate; they are reported so the model can check them.
"""
from __future__ import annotations

from pathlib import Path

from . import holes as H, platform as P, structure as ST

CFAM = (".c", ".cc", ".cpp", ".cxx", ".C", ".h", ".hh", ".hpp", ".hxx", ".inl", ".tcc", ".ipp")
MAX_FILE_CHARS = 1 << 20


# Debian architecture names and the wildcards that cover them (dpkg-architecture semantics, Linux only).
DEB_ARCH = {"x86_64": "amd64", "aarch64": "arm64", "riscv64": "riscv64"}
DEB_CPU = {"x86_64": "amd64", "aarch64": "arm64", "riscv64": "riscv64"}


def _covers(field: str, arch: str):
    """Does a debian/control Architecture value build on `arch`? True, False, or None when it cannot tell."""
    words = field.split()
    if not words:
        return None
    name = DEB_ARCH[arch]
    for word in words:
        negated = word.startswith("!")
        w = word[1:] if negated else word
        match = w in ("any", name, "linux-any", f"any-{DEB_CPU[arch]}", f"linux-{name}")
        if negated:
            return None                      # negation lists are rare in Architecture; do not guess
        if match:
            return True
    return False


def _packages(control: str) -> dict:
    out = {}
    for block in control.split("\n\n"):
        name = arch = None
        for line in block.splitlines():
            if line.startswith("Package:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("Architecture:"):
                arch = line.split(":", 1)[1].strip()
        if name and arch is not None:
            out[name] = arch
    return out


def coverage_findings(changes: list[dict], target: str) -> list[str]:
    """Binary packages that built on the target before the candidate and no longer do after it."""
    found = []
    for change in changes:
        if change["path"].rsplit("/", 1)[-1] != "control" or not change["path"].endswith("debian/control"):
            continue
        before, after = _packages(change.get("before") or ""), _packages(change.get("after") or "")
        for name, field in before.items():
            new = after.get(name)
            if new is None:
                found.append(f"debian/control: package {name} was removed")
            elif _covers(field, target) is True and _covers(new, target) is False:
                found.append(f"debian/control: package {name} no longer builds on {DEB_ARCH[target]} "
                             f"(Architecture: {field} -> {new}); the target build then does not produce it")
    return found


def _kinds(problems):
    return {("underflow" if "closes more" in p else "unbalanced" if "unbalanced" in p else "file-scope") for p in problems}


class Session:
    def __init__(self, edit_root, prefix: str, source_arch: str, target_arch: str):
        self.root = Path(edit_root) / prefix if prefix else Path(edit_root)
        self.source, self.target = P.FAMILY.get(source_arch), P.FAMILY.get(target_arch)
        if not self.source or not self.target:
            raise ValueError("unsupported architecture pair")
        self.rust = next(self.root.rglob("*.rs"), None) is not None
        self.holes = self._holes()
        self._cache = {}

    def _holes(self):
        return [h["name"] for h in H.rust_holes(str(self.root), self.source, self.target)] if self.rust else []

    def overview(self) -> dict:
        out = {"platforms": {"source": self.source, "target": self.target}, "presence_holes": self.holes}
        if self.holes:
            out["meaning"] = ("presence_holes lists modules that exist for the source architecture but not for the "
                              "target, although the target build uses them; the target needs an implementation or "
                              "a declaration of its own")
        return out

    def check(self, identity: str, changes: list[dict]) -> dict:
        """`changes`: [{"path", "before", "after"}] of the current candidate."""
        if identity in self._cache:
            return self._cache[identity]
        structure = []
        for change in changes:
            rel = change["path"]
            if not rel.endswith(CFAM) or "debian/" in rel:
                continue
            old, new = (change.get("before") or "")[:MAX_FILE_CHARS], (change.get("after") or "")[:MAX_FILE_CHARS]
            before = _kinds(ST.check(old, self.target)) if old else set()
            structure += [f"{rel}: {p}" for p in ST.check(new, self.target) if _kinds([p]).isdisjoint(before)]
        coverage = coverage_findings(changes, self.target)
        rust_edited = any(change["path"].endswith(".rs") for change in changes)
        remaining = self._holes() if self.rust and rust_edited else self.holes
        result = {"target": self.target, "structure": structure[:8], "target_coverage": coverage[:8],
                  "presence_holes_before": self.holes, "presence_holes_after": remaining,
                  "state": "findings" if structure or remaining or coverage else "clear",
                  "meaning": ("structure lists brace or scope problems on the lines the target compiler keeps; "
                              "target_coverage lists binary packages the candidate stops building on the target "
                              "(the Case is judged by building and checking the target artifacts, so excluding the "
                              "target does not repair it); presence_holes_after lists target gaps the candidate "
                              "leaves open. Static checks of the target configuration; verify each before finishing.")}
        self._cache[identity] = result
        return result

    def report(self) -> dict:
        return {"platforms": {"source": self.source, "target": self.target}, "presence_holes": self.holes,
                "checks": len(self._cache),
                "findings": sum(1 for r in self._cache.values() if r["state"] == "findings")}
