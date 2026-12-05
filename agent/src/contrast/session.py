"""Per-run state of calibrated static oracles (CSO) inside the repair loop.

Before the first model call the controller extracts the failing step's instance groups from the log.
The model states each root-cause hypothesis as a predicate and submits it with ``calibrate_oracle``;
the controller evaluates it on every failing and passing instance, generalises consistent predicates
as far as the passing instances allow, and keeps them as oracles. Unreached units the oracle holds on
are predicted hidden failures. After every edit the candidate is checked against all oracles (and the
deterministic dpkg-gensymbols simulation when the failing step is the symbols check). Results are
evidence the model must address; they are not build verdicts.
"""
from __future__ import annotations

import os
import shutil
import tempfile

from . import check as C
from . import instances as I
from . import predicate as P
from . import symbols as S
from .features import SourceTree
from .tests import TestUniverse
from .universe import CompileUniverse, evaluate, label, most_general_consistent, verdict

MAX_ORACLES = 4
MAX_COPY_BYTES = 1 << 20
MAX_COPY_TOTAL = 256 << 20
KEEP_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".C", ".c++", ".m", ".mm", ".cu", ".h", ".hh", ".hpp", ".hxx", ".H", ".inl",
                 ".tcc", ".ipp", ".inc", ".f", ".f90", ".F90", ".f95", ".f03", ".F", ".S", ".s", ".py", ".go", ".rs", ".sh",
                 ".pl", ".t", ".in", ".am", ".txt", ".cmake", ".mk", ".build", ".java", ".js", ".rb", ".lua", ".bats")
KEEP_NAMES = ("Makefile", "SConstruct", "SConscript", "Kbuild", "configure.ac", "meson.build", "rules", "Kyuafile")
MAX_CALIBRATIONS = 8
MAX_TREE_COPY_FILES = 60000

CALIBRATE = {
    "description": (
        "Submit a root-cause hypothesis as a static predicate. The controller evaluates it on every instance of the "
        "failing build step the log shows: it must be TRUE on all failing instances and FALSE on all passing ones. "
        "Consistent predicates become oracles: the controller lists other not-yet-built units they hold on (hidden "
        "failures to fix too) and checks every later candidate against them. Never name files or paths in the "
        "predicate; describe the defect. Calibration always uses the log's original instances, so it cannot check "
        "an edited candidate; candidates are checked automatically (calibrated_oracle_check). Language: {\"all\":[P..]} {\"any\":[P..]} {\"not\":P} "
        "{\"regex\":\"..\",\"in\":FIELD} {\"identifier\":[\"NAME\"],\"in\":FIELD} and, for compile units, "
        "{\"decl_def_mismatch\":\"param_form\"} (array-with-bound vs pointer parameter between a definition and a "
        "visible prototype). FIELD for compile units: code (comments and strings removed) | include_code (code plus "
        "local headers) | includes | flags; for tests: body | file."),
    "parameters": {"type": "object", "properties": {
        "hypothesis": {"type": "string"}, "predicate": {"type": "object"}},
        "required": ["hypothesis", "predicate"], "additionalProperties": False}}


def _signature(evaluation: dict) -> tuple:
    """Which failing, passing and unreached instances a predicate holds on."""
    return (tuple(sorted(f["path"] for f in evaluation["failing"] if f["value"])),
            tuple(sorted(h["path"] for h in evaluation["passing_hits"])),
            tuple(sorted(h["path"] for h in evaluation["unreached_hits"])))


class Session:
    def __init__(self, log_path, edit_root, target_arch: str, prefix: str = "", scratch=None):
        self.edit_root, self.prefix, self.target_arch = edit_root, prefix, target_arch
        self.oracles: list[dict] = []
        self.calibrations = 0
        self.repeat_rejections = 0
        self._status_key, self._status = None, None
        self.history: list[dict] = []
        self.notes: list[str] = []
        self.kind = "none"
        self.universe = None
        self.symbols_observed = None
        self.lines = I.read_log(log_path)
        self.step = I.failing_step(log_path)
        root = os.path.join(str(edit_root), prefix) if prefix else str(edit_root)
        self.root = root
        self.clean_root = None
        self.tree = SourceTree(root)
        if self.step["kind"] == "symbols":
            self.kind = "symbols"
            self.symbols_observed = S.diff_from_log(self.lines, self.step["fatal_line"])
        elif self.step["kind"] == "compile":
            universe = CompileUniverse(self.tree, self.step, self.lines, target_arch)
            if universe.failing and len(universe.passing) >= 2:
                self.kind, self.universe = "compile_unit", universe
        elif self.step["kind"] == "test":
            universe = TestUniverse(self.tree, self.step)
            if universe.failing and len(universe.passing) >= 2:
                self.kind, self.universe = "test", universe
        if self.kind in ("compile_unit", "test", "symbols") and len(self.tree.files) <= MAX_TREE_COPY_FILES:
            # Keep a pristine copy of the text files the universe reads so candidates can be compared.
            # It lives under the writable work directory: the hosted /tmp is a small tmpfs.
            if scratch is not None:
                os.makedirs(str(scratch), exist_ok=True)
            self.clean_root = tempfile.mkdtemp(prefix="cso-clean-", dir=str(scratch) if scratch is not None else None)
            copied = 0
            for rel in self.tree.files:
                keep = (rel.endswith(KEEP_SUFFIXES) or "/" not in rel or rel.startswith("debian/")
                        or rel.rsplit("/", 1)[-1] in KEEP_NAMES)
                if rel.startswith((".bb-src/", ".bb-cso/")) or not keep:
                    continue
                source, target = os.path.join(root, rel), os.path.join(self.clean_root, rel)
                try:
                    if os.path.getsize(source) > MAX_COPY_BYTES:
                        continue
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    shutil.copy2(source, target)
                    copied += os.path.getsize(source)
                except OSError:
                    continue
                if copied > MAX_COPY_TOTAL:
                    self.notes.append("pristine copy truncated")
                    break

    # ------------------------------------------------------------------ prompt material

    def overview(self) -> dict:
        if self.kind == "none":
            return {"available": False, "reason": f"the failing step ({self.step.get('kind')}) has no failing and passing "
                                                  "instances of one kind in the log"}
        if self.kind == "symbols":
            obs = self.symbols_observed or {}
            return {"available": True, "kind": "symbols", "symbols_file": obs.get("file"),
                    "disappeared": obs.get("disappeared", [])[:40], "new": obs.get("new", [])[:40],
                    "matched_count": len(obs.get("matched", [])),
                    "check": "after every edit the controller replays the dpkg-gensymbols check on the edited symbols file: "
                             "each disappeared symbol must be absent, optional '(optional)name' or excluded for this "
                             "architecture; tags after the version are not honoured by dpkg"}
        u = self.universe
        out = {"available": True, "kind": self.kind, "failing_step": self.step.get("step"),
               "failing": [label(i) for i in u.failing][:12], "passing_count": len(u.passing),
               "passing_sample": [label(i) for i in u.passing][:12],
               "how_to_use": "State your hypothesis as a predicate with calibrate_oracle before editing. It must hold on "
                             "every failing instance and on no passing one. Consistent oracles list predicted hidden "
                             "failures; fix those too. Every later candidate is checked against the oracles."}
        if self.kind == "compile_unit":
            out["unreached_count"] = len(u.unreached)
            out["notes"] = u.notes[:4]
        else:
            out["how_to_use"] = ("Failing and passing tests of the same run are listed. A calibrated test predicate shows "
                                 "which property separates the failing tests from the passing ones; it is optional. Every "
                                 "candidate is checked so that no failing or passing test leaves the run or is relaxed: "
                                 "fix the code the failing tests exercise, or a test only when it is wrong for the target.")
        return out

    # ------------------------------------------------------------------ calibration

    def calibrate(self, arguments: dict) -> dict:
        if self.kind not in ("compile_unit", "test"):
            raise ValueError("calibrate_oracle is unavailable: " + self.overview().get("reason", "symbols step uses the built-in check"))
        if self.calibrations >= MAX_CALIBRATIONS:
            raise ValueError(f"at most {MAX_CALIBRATIONS} calibrations per run; refine an existing oracle instead")
        expr = arguments.get("predicate")
        P.validate(expr, self.kind)
        evaluation = evaluate(expr, self.universe)
        result = verdict(evaluation)
        same = next((o for o in self.oracles if _signature(evaluation) == o.get("signature")), None)
        if same is not None:
            # Calibration runs on the log's original instances, so an equivalent predicate adds no
            # oracle. A model that repeats one usually wants to check its candidate: answer that.
            self.repeat_rejections += 1
            return {"state": "duplicate", "duplicate_of": same["id"],
                    "note": "Equivalent to an existing oracle; no new oracle. Calibration uses the original log "
                            "instances. The current candidate check is below and is also kept in controller_state.",
                    "candidate_check": self.check_candidate()}
        self.calibrations += 1
        record = {"hypothesis": str(arguments.get("hypothesis", ""))[:600], "predicate": expr, "state": result["state"]}
        out = {"state": result["state"], "missed_failing": result["missed_failing"],
               "passing_counterexamples": result["passing_counterexamples"],
               "passing_hit_count": result["passing_hit_count"]}
        if result["state"] == "consistent":
            general, evaluation, _ = (most_general_consistent(expr, self.universe) if self.kind == "compile_unit"
                                      else (expr, evaluation, []))
            result = verdict(evaluation)
            same = next((o for o in self.oracles if _signature(evaluation) == o.get("signature")), None)
            if same is not None:
                out.update(oracle=same["id"], duplicate_of=same["id"], predicate=same["predicate"],
                           predicted_hidden_failures=same["predicted"][:30], predicted_count=len(same["predicted"]),
                           next_step=f"Equivalent to oracle {same['id']} after generalisation; no new oracle was added.")
                self.history.append(record)
                return out
            oracle = {"id": f"K{len(self.oracles) + 1}", "hypothesis": record["hypothesis"], "predicate": general,
                      "submitted": expr, "predicted": result["predicted"], "signature": _signature(evaluation)}
            if len(self.oracles) >= MAX_ORACLES:
                self.oracles.pop(0)
            self.oracles.append(oracle)
            out.update(oracle=oracle["id"], generalised=general != expr, predicate=general,
                       predicted_hidden_failures=result["predicted"][:30],
                       predicted_count=len(result["predicted"]),
                       next_step="Fix every failing instance and every predicted hidden failure, then re-check the candidate.")
        else:
            out["next_step"] = ("The predicate is false on a failing instance: the hypothesis does not explain it."
                                if result["state"] == "misses_failing" else
                                "The predicate holds on units that compiled or tests that passed: the property alone does "
                                "not cause the failure. Narrow it to what differs, or change the hypothesis.")
        self.history.append(record)
        return out

    # ------------------------------------------------------------------ candidate check

    def status(self, identity) -> dict | None:
        """Compact oracle status of the current candidate, cached per candidate identity."""
        if self.kind == "none" or (self.kind != "symbols" and not self.oracles):
            return None
        key = (identity, len(self.oracles))
        if self._status_key != key:
            self._status_key, self._status = key, self.check_candidate()
        result = self._status
        if result is None:
            return None
        outstanding = []
        for finding in result["findings"]:
            outstanding += finding.get("still_failing", []) + finding.get("still_predicted", [])
            outstanding += [f"symbol {s}" for s in finding.get("still_required", [])]
        return {"state": result["state"], "outstanding": list(dict.fromkeys(outstanding))[:24],
                "vanished": sorted({v for f in result["findings"] for v in f.get("vanished", [])})[:8],
                "regressed": sorted({v for f in result["findings"] for v in f.get("regressed", [])})[:8]}

    def check_candidate(self) -> dict | None:
        if self.kind == "symbols" and self.symbols_observed:
            edited = [rel for rel in SourceTree(self.root).files
                      if rel == self.symbols_observed.get("file") and self._changed(rel)]
            return C.summarise([C.check_symbols(self.symbols_observed, self.root, self.target_arch, edited)])
        if not self.oracles or self.clean_root is None:
            return None
        cand_tree = SourceTree(self.root)
        clean_tree = SourceTree(self.clean_root)
        findings = []
        if self.kind == "compile_unit":
            clean_u = self.universe
            cand_u = CompileUniverse(cand_tree, self.step, self.lines, self.target_arch)
            for oracle in self.oracles:
                findings.append(C.check_compile(oracle, clean_u, cand_u))
        else:
            for oracle in self.oracles:
                findings.append(C.check_tests(oracle, clean_tree, cand_tree, self.universe.failing, self.universe.passing))
        return C.summarise(findings)

    def _changed(self, rel: str) -> bool:
        if self.clean_root is None:
            return True
        clean = os.path.join(self.clean_root, rel)
        current = os.path.join(self.root, rel)
        try:
            with open(clean, "rb") as a, open(current, "rb") as b:
                return a.read() != b.read()
        except OSError:
            return True

    def report(self) -> dict:
        return {"kind": self.kind, "step": self.step.get("step"), "calibrations": self.calibrations,
                "oracles": [{k: o[k] for k in ("id", "predicate", "submitted")} | {"predicted": len(o["predicted"])}
                            for o in self.oracles],
                "repeat_rejections": self.repeat_rejections,
                "history": [{"state": h["state"]} for h in self.history]}

    def close(self):
        if self.clean_root:
            shutil.rmtree(self.clean_root, ignore_errors=True)
