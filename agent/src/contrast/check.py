"""Candidate check against calibrated static oracles (CSO).

An oracle is a calibrated predicate: true on the failing instances of the failing step and false on
its passing instances. A candidate is judged against the approach it takes itself:

  incomplete   the candidate removed the property from some failing or predicted instances but it
               still holds on others that the same build compiles (same or sibling directory);
  regressed    the property newly holds on an instance that passed in the log;
  vanished     a failing or passing instance of the step no longer exists (file deleted, test removed
               from the run list): the candidate changed the requirement, not the defect;
  discharged   the property no longer holds on any failing or predicted instance;
  unaddressed  the candidate does not change the property anywhere. Fixes that act through flags,
               build files or the code a test exercises look like this; it is reported, not rejected.

incomplete, regressed and vanished are findings; the others are information for the model. The
symbols oracle replays dpkg-gensymbols on the edited symbols file. Nothing here is a build verdict.
"""
from __future__ import annotations

import os
import re

from . import predicate as P
from . import symbols as S
from .features import SourceTree
from .universe import CompileUniverse, evaluate, label

FINDINGS = ("incomplete", "regressed", "vanished")
NEAR_TIERS = ("same_directory", "sibling_directory")


def check_compile(oracle: dict, clean_universe: CompileUniverse, cand_universe: CompileUniverse) -> dict:
    expr = oracle["predicate"]
    before = evaluate(expr, clean_universe)
    after = evaluate(expr, cand_universe)
    failing_before = {f["path"] for f in before["failing"] if f["value"]}
    failing_after = {f["path"] for f in after["failing"] if f["value"]}
    near = {h["path"] for h in before["unreached_hits"] if h["tier"] in NEAR_TIERS}
    far = {h["path"] for h in before["unreached_hits"] if h["tier"] not in NEAR_TIERS}
    hits_after = {h["path"] for h in after["unreached_hits"]}
    addressed = sorted((failing_before - failing_after) | (near - hits_after) | (far - hits_after))
    still_failing = sorted(failing_before & failing_after)
    still_near = sorted(near & hits_after)
    still_far = sorted(far & hits_after)
    regressed = sorted({h["path"] for h in after["passing_hits"]} - {h["path"] for h in before["passing_hits"]})
    vanished = sorted({label(u) for u in clean_universe.failing + clean_universe.passing}
                      - {label(u) for u in cand_universe.failing + cand_universe.passing})
    if vanished:
        state = "vanished"
    elif regressed:
        state = "regressed"
    elif addressed and (still_failing or still_near):
        state = "incomplete"
    elif not still_failing and not still_near:
        state = "discharged"
    else:
        state = "unaddressed"
    return {"oracle": oracle.get("id"), "kind": "compile_unit", "state": state, "addressed": addressed[:20],
            "still_failing": still_failing, "still_predicted": still_near[:20], "still_predicted_count": len(still_near),
            "still_predicted_elsewhere": len(still_far), "predicted_count": len(near) + len(far),
            "regressed": regressed[:10], "vanished": vanished[:10]}


def _test_still_listed(clean: SourceTree, cand: SourceTree, instance: dict) -> bool:
    """A test named in a build file's test list before the candidate must still be listed after it."""
    base = os.path.basename(instance["path"])
    stem = re.sub(r"\.(?:sh|py|pl|t|in)$", "", base)
    for rel in clean.files:
        if not rel.endswith(("Makefile.am", "meson.build", "CMakeLists.txt", "Kyuafile")):
            continue
        before = clean.text(rel)
        if stem not in before:
            continue
        after = cand.text(rel) if os.path.isfile(os.path.join(cand.root, rel)) else ""
        live = lambda text: [l for l in text.splitlines() if stem in l and not l.lstrip().startswith("#")]
        if live(before) and not live(after):
            return False
    return True


def _current_body(cand: SourceTree, instance: dict) -> str | None:
    """The instance's test body in the candidate tree, extracted the same way as in the universe."""
    from .tests import _brace_body, _python_body
    rel = instance["path"]
    if not os.path.isfile(os.path.join(cand.root, rel)):
        return None
    text = cand.text(rel)
    body = instance["body"]
    if body == instance.get("file", "")[:len(body)] and not instance.get("name", "").isidentifier():
        return text[:len(body) * 2]  # whole-script tests
    head = next((l for l in body.splitlines() if l.strip()), "")
    if not head:
        return ""
    index = text.find(head)
    if index < 0:
        return ""
    if rel.endswith(".py"):
        return _python_body(text, index)
    if "{" in head or "{" in text[index:index + 400]:
        return _brace_body(text, index)
    return text[index:index + len(body) + 200]


def check_tests(oracle: dict, clean: SourceTree, cand: SourceTree, failing: list, passing: list) -> dict:
    expr = oracle["predicate"]
    vanished, regressed, still = [], [], []
    for instance in failing + passing:
        body = _current_body(cand, instance)
        if body is None or body == "" or not _test_still_listed(clean, cand, instance):
            vanished.append(label(instance))
            continue
        current = dict(instance, body=body, text=body,
                       file=cand.text(instance["path"])[:24000])
        holds = P.evaluate(expr, current)["value"]
        if instance in failing and holds:
            still.append(label(instance))
        elif instance in passing and holds and body.strip() != instance["body"].strip():
            regressed.append(label(instance))
    changed = [label(i) for i in failing if label(i) not in vanished and label(i) not in still]
    state = ("vanished" if vanished else "regressed" if regressed else "test_changed" if changed else "unaddressed")
    return {"oracle": oracle.get("id"), "kind": "test", "state": state, "still_failing": still[:10],
            "failing_tests_changed": changed[:10], "regressed": regressed[:10], "vanished": vanished[:10],
            "note": "test oracles describe which tests fail; a fix in the code they exercise leaves them 'unaddressed', "
                    "which is expected. 'test_changed' means the candidate edited a failing test itself: acceptable only "
                    "when the test is wrong for the target, never to relax what it checks. Removing or disabling a failing "
                    "test is reported as 'vanished'."}


def check_symbols(observed: dict, cand_root, target_arch: str, modified_paths=()) -> dict:
    result = S.check(cand_root, observed, target_arch)
    edited = any(path.endswith(observed.get("file") or "\0") for path in modified_paths)
    if result["state"] == "clears":
        state = "discharged"
    elif result["state"] == "fails":
        state = "incomplete" if edited else "unaddressed"
    else:
        state = "unknown"
    return {"oracle": "dpkg-gensymbols", "kind": "symbols", "state": state, "symbols_file_edited": edited,
            **{k: v for k, v in result.items() if k != "state"}}


def summarise(findings: list[dict]) -> dict:
    states = [f["state"] for f in findings]
    strong = next((s for s in FINDINGS if s in states), None)
    overall = strong or ("discharged" if states and all(s == "discharged" for s in states) else
                         "test_changed" if "test_changed" in states else
                         "unaddressed" if "unaddressed" in states else "unknown")
    return {"state": overall, "findings": findings}
