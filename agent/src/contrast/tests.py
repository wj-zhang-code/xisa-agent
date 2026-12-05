"""The instance universe of a failing test step.

Test names in the log are resolved to their definitions in the worktree: a Python test method, a
Go test function, a shell or script test file, a ctest/meson name defined in a build file. Each
resolved test becomes an instance with its body (the function or script text) and its file. A
predicate over test instances must hold on the failing tests and on no passing test.
"""
from __future__ import annotations

import re

from .features import SourceTree

MAX_BODY = 12000
SCRIPT_SUFFIXES = (".sh", ".py", ".pl", ".t", ".rb", ".tcl", ".bats", ".lua", ".js", ".test", ".in", ".sh.in")
CODE_SUFFIXES = (".py", ".go", ".c", ".cc", ".cpp", ".cxx", ".rs", ".java", ".pl", ".t", ".rb", ".js", ".lua", ".hs",
                 ".in", ".sh", ".bats")
SOURCE_SUFFIXES = (".cpp", ".cc", ".cxx", ".c", ".go", ".rs", ".java", ".vala")


def _python_body(text: str, start: int) -> str:
    start = text.rfind("\n", 0, start) + 1 if text[start:start + 1] in ("\n", " ", "\t") else start
    lines = text[start:].lstrip("\n").splitlines(keepends=True)
    if not lines:
        return ""
    indent = len(lines[0]) - len(lines[0].lstrip())
    body = [lines[0]]
    for line in lines[1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent and not line.lstrip().startswith(("#", ")", "]")):
            break
        body.append(line)
    return "".join(body)[:MAX_BODY]


def _brace_body(text: str, start: int) -> str:
    opening = text.find("{", start)
    if opening < 0:
        return text[start:start + 2000]
    depth, i = 0, opening
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1][:MAX_BODY]
        i += 1
    return text[start:start + MAX_BODY]


class TestUniverse:
    def __init__(self, tree: SourceTree, step: dict):
        self.tree = tree
        self.notes: list[str] = []
        self._code_files = [f for f in tree.files if f.endswith(CODE_SUFFIXES) and not f.startswith("debian/patches/")]
        self.failing = [i for i in (self._resolve(t["id"]) for t in step["failing"]) if i]
        failing_paths = {(i["path"], i["name"]) for i in self.failing}
        self.passing = [i for i in (self._resolve(t["id"]) for t in step["passing"]) if i and (i["path"], i["name"]) not in failing_paths]
        unresolved_fail = len(step["failing"]) - len(self.failing)
        unresolved_pass = len(step["passing"]) - len(self.passing)
        if unresolved_fail or unresolved_pass:
            self.notes.append(f"unresolved test names: {unresolved_fail} failing, {unresolved_pass} passing")
        self.unreached: list[dict] = []

    def _resolve(self, raw: str) -> dict | None:
        name = raw.strip()
        name = re.sub(r"\s+\(.*\)$", "", name)          # "test_x (module.Class.test_x)" -> "test_x"
        if " / " in name:                                 # meson "suite:sub / name" -> "name"
            name = name.rsplit(" / ", 1)[-1].strip()
        dotted = re.search(r"\(([\w.]+)\)", raw)
        candidates = []
        if dotted:
            parts = dotted.group(1).split(".")
            candidates.append(parts[-1])
        candidates.append(name.split("::")[-1].split(":")[-1].split("/")[-1].split(".")[-1] if "::" in name or ":" in name else name)
        candidates.append(re.sub(r"\.(?:sh|py|pl|t|log|trs)$", "", name.rsplit("/", 1)[-1]))
        for candidate in dict.fromkeys(c for c in candidates if c):
            found = self._find_definition(candidate)
            if found:
                return found
        script = self._find_script(name)
        return script

    def _find_definition(self, name: str) -> dict | None:
        if not re.match(r"^[A-Za-z_]\w*$", name):
            return None
        patterns = [re.compile(r"^\s*(?:async\s+)?def " + re.escape(name) + r"\s*\(", re.M),
                    re.compile(r"^func " + re.escape(name) + r"\s*\(", re.M),
                    re.compile(r"^\s*(?:TEST|TEST_F|TEST_P|ATF_TC_BODY)\s*\(\s*(?:\w+\s*,\s*)?" + re.escape(name) + r"\s*[,)]", re.M),
                    re.compile(r"^\s*" + re.escape(name) + r"_body\s*\(\s*\)\s*$", re.M),
                    re.compile(r"^\s*(?:atf_test_case|test_case)\s+" + re.escape(name) + r"\b", re.M),
                    re.compile(r"^\s*fn " + re.escape(name) + r"\s*\(", re.M)]
        hits = []
        for rel in self._code_files:
            text = self.tree.text(rel)
            if name not in text:
                continue
            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    body = _python_body(text, match.start()) if rel.endswith(".py") else _brace_body(text, match.start())
                    if not rel.endswith(".py") and pattern.pattern.startswith("^\\s*(?:atf_test_case"):
                        tail = re.search(r"^\s*" + re.escape(name) + r"_body\s*\(\s*\)", text, re.M)
                        if tail:
                            body = _brace_body(text, tail.start())
                    hits.append({"kind": "test", "name": name, "path": rel, "body": body, "file": text[:MAX_BODY * 2],
                                 "text": body})
                    break
            if len(hits) > 3:
                break
        if len(hits) == 1:
            return hits[0]
        if hits:
            self.notes.append(f"test {name} is defined in several files; first match used")
            return hits[0]
        return None

    def _find_script(self, name: str) -> dict | None:
        base = name.rsplit("/", 1)[-1]
        stem = re.sub(r"\.(?:log|trs)$", "", base)
        # A ctest/meson name usually names its source: "elliptical-arc-test" -> elliptical-arc-test.cpp
        options = [stem] + [stem + s for s in SCRIPT_SUFFIXES + SOURCE_SUFFIXES if not stem.endswith(s)]
        for option in options:
            hits = [rel for rel in self.tree.by_name.get(option, []) if not rel.startswith("debian/patches/")]
            if hits:
                exact = [h for h in hits if h.endswith(name)] or hits
                rel = exact[0]
                text = self.tree.text(rel)
                return {"kind": "test", "name": stem, "path": rel, "body": text[:MAX_BODY], "file": text[:MAX_BODY * 2],
                        "text": text[:MAX_BODY]}
        return None

    def summary(self) -> dict:
        return {"failing": [f"{i['path']}::{i['name']}" for i in self.failing][:12], "failing_count": len(self.failing),
                "passing": len(self.passing), "notes": self.notes}
