"""The instance universe of a failing compile step and predicate calibration over it.

Groups:
  failing    units the log shows with errors in this step;
  passing    units the log shows compiled before the failure (same build, same flags family);
  unreached  other compile units of the tree that this build plausibly compiles later. Units that
             require another ISA than the target (intrinsics headers, ISA-named paths) are excluded.

A predicate is consistent when it holds on every failing unit and on no passing unit (for
deterministic failures). Its hits among unreached units are predicted hidden failures.
"""
from __future__ import annotations

import os
import re

from . import predicate as P
from .features import ASSEMBLY, C_FAMILY, FORTRAN, HEADERS, UNIT_SUFFIXES, SourceTree, unit_commands
from .instances import _strip_build_dir

MAX_UNREACHED = 4000
MAX_COUNTEREXAMPLES = 6
ISA_MARKERS = {
    "x86": (re.compile(r"#\s*include\s*<(?:imm|xmm|emm|pmm|tmm|smm|nmm|wmm|avx\w*|x86|ia32)intrin\.h>|#\s*include\s*<cpuid\.h>"),
            re.compile(r"(?i)(?:^|[/_.-])(?:avx2?|avx512\w*|sse\d*|ssse3|sse4\w*|x86(?:_64)?|amd64|i[3-6]86|x64)(?=[/_.-]|$)")),
    "arm": (re.compile(r"#\s*include\s*<arm_(?:neon|sve|acle|fp16|bf16)\.h>"),
            re.compile(r"(?i)(?:^|[/_.-])(?:neon|aarch64|arm64|armv\d\w*|sve2?|arm)(?=[/_.-]|$)")),
    "riscv": (re.compile(r"#\s*include\s*<riscv_vector\.h>"),
              re.compile(r"(?i)(?:^|[/_.-])(?:riscv\d*|rv64\w*|rvv)(?=[/_.-]|$)")),
    "other": (re.compile(r"#\s*include\s*<(?:altivec|vecintrin|msa|lsxintrin|lasxintrin)\.h>"),
              re.compile(r"(?i)(?:^|[/_.-])(?:ppc\w*|powerpc\w*|altivec|vsx|s390x?|mips\w*|loongarch\w*|sparc\w*|alpha|ia64|hppa)(?=[/_.-]|$)")),
}
TARGET_FAMILY = {"x86_64": "x86", "amd64": "x86", "i386": "x86", "aarch64": "arm", "arm64": "arm", "armhf": "arm",
                 "riscv64": "riscv"}
CONFIGURE_PROBE = re.compile(r"(?:^|/)conftest\.\w+$")
INCLUDED_FROM = re.compile(r"^(?:In file included from|\s+from) ((?:/<<\w+>>/)?[^\s:]+?):\d+[:,]")
MAKE_OBJECT = re.compile(r"\*\*\* \[[^\]]*?([^\s/\]]+?\.(?:c|cc|cpp|cxx|C|f90|F90|S|s|m|mm))\.o\]")


def isa_family(rel: str, text: str) -> set[str]:
    families = set()
    for family, (include, path) in ISA_MARKERS.items():
        if include.search(text) or path.search(rel.rsplit(".", 1)[0]):
            families.add(family)
    return families


class CompileUniverse:
    def __init__(self, tree: SourceTree, step: dict, lines: list[str], target_arch: str):
        self.tree, self.step, self.target = tree, step, TARGET_FAMILY.get(target_arch, target_arch)
        self.notes: list[str] = []
        fatal = step["fatal_line"]
        commands = unit_commands(lines, fatal)
        self.commands = commands
        self.failing = self._failing_units(lines, step, commands)
        failing_paths = {u["path"] for u in self.failing}
        self.passing, ambiguous = [], 0
        for item in step["passing"]:
            name = item["id"]
            hits = [h for h in tree.resolve(name) if h.endswith(UNIT_SUFFIXES)]
            if len(hits) != 1:
                ambiguous += len(hits) > 1
                continue
            if hits[0] in failing_paths or any(p["path"] == hits[0] for p in self.passing):
                continue
            self.passing.append(self._instance(hits[0], self._flags_for(hits[0], commands)))
        if ambiguous:
            self.notes.append(f"{ambiguous} compiled unit names were ambiguous in the tree and left out of the passing set")
        seen = failing_paths | {p["path"] for p in self.passing}
        observed_dirs = {os.path.dirname(p) for p in seen}
        parents = {os.path.dirname(d) for d in observed_dirs}
        self.unreached, excluded, not_built = [], 0, 0
        for rel in tree.files:
            if rel in seen or not rel.endswith(C_FAMILY + FORTRAN + ASSEMBLY) or CONFIGURE_PROBE.search(rel):
                continue
            if rel.startswith("debian/"):
                continue
            families = isa_family(rel, tree.text(rel)[:20000])
            if families and self.target not in families:
                excluded += 1
                continue
            if not tree.named_in_build_files(rel):
                not_built += 1
                continue
            directory = os.path.dirname(rel)
            tier = "same_directory" if directory in observed_dirs else \
                   "sibling_directory" if os.path.dirname(directory) in parents else "elsewhere"
            instance = self._instance(rel, "")
            instance["tier"] = tier
            self.unreached.append(instance)
            if len(self.unreached) >= MAX_UNREACHED:
                self.notes.append("unreached universe truncated")
                break
        if excluded:
            self.notes.append(f"{excluded} units excluded from the unreached universe: they require another ISA than the target")
        if not_built:
            self.notes.append(f"{not_built} units excluded: no build file names them (test inputs, examples, unused sources)")

    def _flags_for(self, rel: str, commands: dict) -> str:
        exact = [c for name, c in commands.items() if name == rel or rel.endswith("/" + name) or name.endswith("/" + rel)]
        if exact:
            return exact[-1]
        same_name = [c for name, c in commands.items() if os.path.basename(name) == os.path.basename(rel)]
        return same_name[0] if len(same_name) == 1 else ""

    def _failing_units(self, lines, step, commands) -> list[dict]:
        units, fatal = [], step["fatal_line"]
        start = step["step_start_line"] - 1
        named = []
        for item in step["failing"]:
            path = item["id"]
            if CONFIGURE_PROBE.search(path):
                self.notes.append("errors come from configure probes (conftest), not package sources")
                continue
            hits = self.tree.resolve(path)
            if hits and hits[0].endswith(C_FAMILY + FORTRAN + ASSEMBLY):
                named += [(h, item) for h in hits[:1]]
                continue
            # error inside a header: find the translation unit that included it
            unit = None
            for index in range(start, fatal):
                if path.rsplit("/", 1)[-1] in lines[index] and "error" in lines[index]:
                    for back in range(index - 1, max(start, index - 40), -1):
                        match = INCLUDED_FROM.match(lines[back])
                        if match:
                            unit = _strip_build_dir(match.group(1))
                        elif unit:
                            break
                    if unit:
                        break
            if unit is None:
                for line in lines[start:fatal]:
                    match = MAKE_OBJECT.search(line)
                    if match:
                        unit = match.group(1)
                        break
            if unit is None and step.get("failing_units"):
                unit = step["failing_units"][0]
            resolved = self.tree.resolve(unit) if unit else []
            if resolved:
                named.append((resolved[0], item))
            elif hits:
                named.append((hits[0], item))
            else:
                self.notes.append(f"failing location {path} is outside the package tree")
        # The build tool names the translation units whose compilation failed; they are failing instances
        # too, also when the error sits in a header outside the package (then they are the only ones).
        for unit in step.get("failing_units") or []:
            resolved = [h for h in self.tree.resolve(unit) if h.endswith(C_FAMILY + FORTRAN + ASSEMBLY)]
            if len(resolved) == 1 and all(rel != resolved[0] for rel, _ in named):
                messages = step["failing"][0] if step["failing"] else {}
                named.append((resolved[0], {"messages": messages.get("messages", []), "warnings": messages.get("warnings", [])}))
        seen = set()
        for rel, item in named:
            if rel in seen:
                continue
            seen.add(rel)
            instance = self._instance(rel, self._flags_for(rel, commands))
            instance["diagnostics"] = item.get("messages", [])
            instance["warnings"] = item.get("warnings", [])
            units.append(instance)
        return units

    def _instance(self, rel: str, flags: str) -> dict:
        headers = self.tree.local_headers(rel, flags) if rel.endswith(C_FAMILY + HEADERS) else []
        return {"kind": "compile_unit", "path": rel, "text": self.tree.text(rel), "code": self.tree.code(rel),
                "header_code": [(h, self.tree.code(h)) for h in headers],
                "header_raw": {h: self.tree.text(h) for h in headers},
                "includes": "\n".join(re.findall(r'^\s*#\s*include\s*([<"][^>"]+[>"])', self.tree.text(rel), re.M)),
                "flags": flags, "headers": headers}

    def summary(self) -> dict:
        return {"failing": [u["path"] for u in self.failing], "passing": len(self.passing),
                "unreached": len(self.unreached),
                "unreached_by_tier": {t: sum(1 for u in self.unreached if u["tier"] == t)
                                      for t in ("same_directory", "sibling_directory", "elsewhere")},
                "notes": self.notes}


def label(instance: dict) -> str:
    return instance["path"] + ("::" + instance["name"] if instance.get("name") else "")


def evaluate(expr: dict, universe) -> dict:
    """Truth of a predicate on every instance group (compile units or tests)."""
    out = {"failing": [], "passing_hits": [], "unreached_hits": [], "errors": 0}
    for unit in universe.failing:
        result = P.evaluate(expr, unit)
        out["errors"] += result["value"] is None
        out["failing"].append({"path": label(unit), "value": result["value"], "places": result["places"][:4]})
    for unit in universe.passing:
        result = P.evaluate(expr, unit)
        out["errors"] += result["value"] is None
        if result["value"]:
            out["passing_hits"].append({"path": label(unit), "places": result["places"][:4]})
    for unit in universe.unreached:
        result = P.evaluate(expr, unit)
        if result["value"]:
            out["unreached_hits"].append({"path": label(unit), "tier": unit.get("tier", "elsewhere"), "places": result["places"][:4]})
    return out


def verdict(evaluation: dict, deterministic: bool = True) -> dict:
    missed = [f["path"] for f in evaluation["failing"] if not f["value"]]
    contradictions = evaluation["passing_hits"] if deterministic else []
    if not evaluation["failing"]:
        state = "no_failing_instance"
    elif missed:
        state = "misses_failing"
    elif contradictions:
        state = "hits_passing"
    else:
        state = "consistent"
    return {"state": state, "missed_failing": missed[:MAX_COUNTEREXAMPLES],
            "passing_counterexamples": [h["path"] for h in contradictions[:MAX_COUNTEREXAMPLES]],
            "passing_hit_count": len(evaluation["passing_hits"]),
            "predicted": [h["path"] for h in evaluation["unreached_hits"]],
            "predicted_by_tier": {t: sum(1 for h in evaluation["unreached_hits"] if h["tier"] == t)
                                  for t in ("same_directory", "sibling_directory", "elsewhere")}}


def most_general_consistent(expr: dict, universe: CompileUniverse, deterministic: bool = True, limit: int = 12):
    """Among the predicate and its relaxations, the consistent one that predicts the most unreached units.
    Generality is bounded by the passing instances: a relaxation survives only if it stays consistent."""
    best = (expr, evaluate(expr, universe))
    if verdict(best[1], deterministic)["state"] != "consistent":
        return best[0], best[1], []
    tried, trail = 0, []
    frontier = [expr]
    while frontier and tried < limit:
        current = frontier.pop(0)
        for wider in P.relaxations(current):
            tried += 1
            evaluation = evaluate(wider, universe)
            state = verdict(evaluation, deterministic)["state"]
            trail.append({"predicate": wider, "state": state, "predicted": len(evaluation["unreached_hits"])})
            if state == "consistent":
                frontier.append(wider)
                if len(evaluation["unreached_hits"]) > len(best[1]["unreached_hits"]):
                    best = (wider, evaluation)
            if tried >= limit:
                break
    return best[0], best[1], trail
