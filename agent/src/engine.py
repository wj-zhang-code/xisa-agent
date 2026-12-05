"""Single bounded repair loop with explicit model, tools and policy dependencies."""
from __future__ import annotations

from dataclasses import asdict
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

from . import debsrc, digest
from .checks.closure import closure_gaps
from .contrast.session import CALIBRATE, Session
from .targetview.session import Session as TargetView
from .environment import QUERY_ENVIRONMENT, TargetEnvironment
from .diagnosis import DIAGNOSE, Diagnoser
from .checks import obligations, rpm_patches
from .model import ModelError
from .policy import (DEBIAN_NOTE, ENVIRONMENT_NOTE, FINISH, PRIOR_REPAIR_NOTE, RECALL, RPM_SOURCES_NOTE,
                     UNPACKED_NOTE, RepairPolicy)
from .runtime import Config, Context, RunLog
from .tools import RepairTools
from .tools.upstream import UpstreamTools, extract_sources, upstream_specs

VERSION = "1.0.0"
REPACK_SECONDS = 60
MIN_REQUEST_SECONDS = 30
MAX_DISCARDED = 2
MAX_TEXT_NUDGES = 2  # text-only answers before any edit that are answered with a nudge, in a row
MAX_TOOLS_PER_RESPONSE = 8
LOG_LIMIT = 50_000_000
GATE_MIN_CALLS = 2  # a finding is returned only when calls remain to act on it
GATE_MIN_SECONDS = 90  # and when time remains for the search plus the next finish (2 median requests)
DELIVER_ON = ("call_budget_exhausted", "time_budget_exhausted", "model_error")
PACKAGING_PREFIXES = ("debian/",)  # edits here add no source instances; the post-edit search is not owed for them


def _changes(tools):
    """Current candidate as {path, before, after}; before is None for a file the Agent created."""
    rows = []
    for name in tools.modified_paths:
        original, current = tools._originals[name], tools._current(name)
        rows.append({"path": name, "before": None if original is None else original.decode("utf-8"),
                     "after": None if current is None else current.decode("utf-8")})
    return rows


def _unified(changes):
    """The candidate as a unified diff; created files come from /dev/null."""
    return "".join("".join(difflib.unified_diff(
        (change["before"] or "").splitlines(keepends=True), (change["after"] or "").splitlines(keepends=True),
        fromfile="a/" + change["path"] if change["before"] is not None else "/dev/null",
        tofile="b/" + change["path"] if change["after"] is not None else "/dev/null")) for change in changes)


def _source_package(repo):
    """Exactly one .dsc directly under input/ means an archive-only Debian Case."""
    directory = repo / "input"
    if directory.is_symlink() or not directory.is_dir():
        return False
    return sum(1 for p in directory.iterdir() if p.name.endswith(".dsc") and p.is_file()) == 1


def _guard_quilt(before_write, prefix):
    """In a 3.0 (quilt) tree, existing patch files must not change; edit the patched sources instead."""
    if prefix is None:
        return before_write

    def guarded(rows):
        for row in rows:
            if row["path"].startswith(prefix + "debian/patches/") and row["before"] != row["after"]:
                raise ValueError("Files in debian/patches/ cannot be edited or created in a 3.0 (quilt) package; "
                                 "edit or create the patched source files directly and the repair is recorded as a "
                                 "new patch")
        if before_write is not None:
            before_write(rows)
    return guarded


def _obligations(root, log_text, changes, prefix):
    try:
        return obligations.check(root, log_text, changes, prefix=prefix)
    except (OSError, ValueError, UnicodeError, re.error):
        return {}


def _identity(tools):
    return (tools.version, tuple((name, hashlib.sha256(tools._current(name) or b"").hexdigest())
                                 for name in tools.modified_paths))


def _candidate_key(tools):
    identity = json.dumps(_identity(tools), separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


def _oracle_check(cso, log):
    if cso is None:
        return None
    try:
        return cso.check_candidate()
    except (OSError, ValueError, UnicodeError, re.error, RecursionError) as error:
        log.event("oracle_check_failed", error_type=type(error).__name__)
        return None


def _oracle_text(result) -> str:
    parts = []
    for finding in result["findings"]:
        if finding["state"] == "discharged":
            continue
        if finding["state"] == "unaddressed":
            continue
        if finding["kind"] == "symbols":
            parts.append(f"dpkg-gensymbols would still fail: {finding.get('still_required_count', 0)} disappeared symbols "
                         f"still required ({', '.join(finding.get('still_required', [])[:6])})"
                         + (f"; {len(finding['tag_after_version'])} tags written after the version are ignored by dpkg"
                            if finding.get("tag_after_version") else ""))
            continue
        detail = []
        if finding.get("still_failing"):
            detail.append("still holds on failing " + ", ".join(finding["still_failing"][:4]))
        if finding.get("still_predicted"):
            detail.append(f"still holds on {finding.get('still_predicted_count', len(finding['still_predicted']))} predicted "
                          "hidden failures, e.g. " + ", ".join(finding["still_predicted"][:6]))
        if finding.get("regressed"):
            detail.append("newly holds on passing " + ", ".join(finding["regressed"][:4]))
        if finding.get("vanished"):
            detail.append("instances disappeared from the build or test run: " + ", ".join(finding["vanished"][:4]))
        parts.append(f"{finding['oracle']} {finding['state']}: " + "; ".join(detail))
    return " | ".join(parts)[:1500]


def _rpm_patch_check(repo, rpm_sources, tools, log):
    """Replay the candidate's RPM patch files on the extracted sources (checks/rpm_patches.py)."""
    if rpm_sources is None or tools is None or not tools.modified_paths:
        return None
    try:
        return rpm_patches.check(repo / "input", rpm_sources["spec"], rpm_sources["root"],
                                 rpm_sources["archives"], _changes(tools))
    except Exception as error:  # noqa: BLE001 - advisory: it must never end the run and drop the candidate
        # A corrupt .patch.gz raises zlib.error, which is not an OSError; outside this handler it reached
        # the run's handler as runtime_error, which does not deliver the candidate.
        log.event("rpm_patch_check_failed", error_type=type(error).__name__)
        return None


def _check_candidate(tools, arguments, *, config, edit_root, log_text, prefix, digest_ids,
                     searched_after_edit, calls, candidate_gates, log, cso=None, remaining_calls=None,
                     remaining_seconds=None, rpm_check=None):
    if not ((config.closure_check or config.obligation_check or cso is not None) and tools.modified_paths):
        return None
    candidate_key = _candidate_key(tools)
    gate = candidate_gates.get(candidate_key)
    # A source search is owed only when the edit could have created another instance of the
    # defect: a change confined to debian/ (rules, install files, patches) is packaging.
    source_edited = any(not tool_name.removeprefix(prefix).startswith(PACKAGING_PREFIXES)
                        for tool_name in tools.modified_paths)
    gaps = closure_gaps(arguments.get("closure"), digest_ids, tools.modified_paths, searched_after_edit,
                        search_needs=source_edited) if config.closure_check else []
    if gate is None:
        found = _obligations(edit_root, log_text, _changes(tools), prefix) if config.obligation_check else {}
        violations = [f"{kind}: {item}" for kind, items in found.items() for item in items]
        oracle_check = _oracle_check(cso, log)
        if oracle_check and oracle_check["state"] in ("incomplete", "vanished", "regressed"):
            violations.append("calibrated oracle: " + _oracle_text(oracle_check))
        rpm = rpm_check() if rpm_check is not None else None
        if rpm is not None and rpm["state"] == "findings":
            # rpmbuild stops in %prep on a patch that does not apply, before anything is compiled.
            violations += ["rpm patch: " + item for item in rpm["findings"]]
        gate = {"candidate_key": candidate_key, "source_version": tools.version,
                "checked_at_call": calls, "rejected_at_call": None, "feedback_calls": [], "checks": [],
                "gaps": [], "obligations": violations, "feedback_delivered": False}
        candidate_gates[candidate_key] = gate
        log.event("finish_gate", call=calls, candidate_key=candidate_key,
                  source_version=tools.version, gaps=len(gaps), obligations=len(violations),
                  kinds=sorted(k for k, v in found.items() if v),
                  status="findings" if gaps or violations else "clear")
    else:
        violations = gate["obligations"]
        log.event("finish_gate_reused", call=calls, candidate_key=candidate_key,
                  source_version=tools.version, gaps=len(gaps), obligations=len(violations),
                  status="findings" if gaps or violations else "clear")
    gate["gaps"] = gaps
    gate["checks"].append({"call": calls, "gaps": gaps, "obligations": violations})
    findings = bool(gaps or violations)
    if findings and gate["feedback_calls"]:
        # The findings were returned for this exact candidate once already and the model chose to
        # finish again; a second return only recycles the same text, so the candidate is kept.
        # The gate records that a gap survived its own feedback: advisory bookkeeping, not proof.
        gate["accepted_after_feedback"] = calls
        log.event("finish_gate_accepted_after_feedback", call=calls, candidate_key=candidate_key,
                  unresolved=len(gaps) + len(violations))
        return gate
    if findings and ((remaining_calls is not None and remaining_calls < GATE_MIN_CALLS)
                     or (remaining_seconds is not None and remaining_seconds < GATE_MIN_SECONDS)):
        # No call, or no time for the search plus another finish, remains to act on it: record
        # the findings and keep the candidate.  In one development run, ectrans was refused with 68 s
        # left and spent its last request on two searches, which changed nothing.
        gate["accepted_without_feedback"] = calls
        log.event("finish_gate_late", call=calls, candidate_key=candidate_key,
                  remaining_calls=remaining_calls, remaining_seconds=remaining_seconds)
        return gate
    if findings:
        gate["feedback_calls"].append(calls)
        gate["rejected_at_call"] = calls
    gate["feedback_delivered"] = findings
    if gaps or violations:
        raise ValueError("Candidate consequence check: " + " | ".join(
            (["Unverified consequences of this candidate: " + " ; ".join(violations)]
             if violations else []) + gaps)[:3000])
    return gate


def _finish_candidate(tools, arguments, *, config, edit_root, log_text, prefix,
                     digest_ids, searched_after_edit, calls, candidate_gates, log, cso=None,
                     remaining_calls=None, remaining_seconds=None, rpm_check=None):
    return _check_candidate(tools, arguments, config=config, edit_root=edit_root, log_text=log_text,
                            prefix=prefix, digest_ids=digest_ids, searched_after_edit=searched_after_edit,
                            calls=calls, candidate_gates=candidate_gates, log=log, cso=cso,
                            remaining_calls=remaining_calls, remaining_seconds=remaining_seconds,
                            rpm_check=rpm_check)


def run(workspace, model, config=None, *, policy=None, tools_factory=RepairTools,
        metadata=None, started=None):
    started = time.monotonic() if started is None else started
    workspace = Path(workspace)
    config = config or Config()
    config.validate()
    policy = policy or RepairPolicy()
    log = RunLog(workspace / "output", model.redact, started, capture_content=config.capture_content)
    repo = workspace / "work/repo"
    # The hosted task.json has no platform block; the target comes from the Case's own manifest.
    environment = TargetEnvironment(repo, metadata)
    target_arch, source_arch = environment.target_arch, environment.source_arch
    # The contract gate needs the target to decide whether a package still builds there.
    policy.target_arch = target_arch
    log.event("environment_read", target_arch=target_arch or None, target_source=environment.target_source,
              locked_packages=len(environment.packages), manifest=bool(environment.manifest))
    source_package = _source_package(repo)
    reserve = config.cleanup_seconds + (REPACK_SECONDS if source_package else 0)
    deadline = started + config.wall_seconds - reserve
    unpacked = None
    discarded, discarded_note = 0, None
    text_streak = 0
    unpacked_format = None if source_package else debsrc.source_format(repo / "input")
    quilt = None
    calls, tool_calls, successful = 0, 0, 0
    usage = {key: 0 for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    usage_complete = True
    status, outcome = "failed", "call_budget_exhausted"
    summary, unresolved = "The call budget ended before an accepted finish.", []
    reviewed_identity = None
    digest_ids, searched_after_edit, closure_gate = [], False, None
    commit_offered = False
    candidate_gates = {}
    log_text = ""
    closure = None
    tools = None
    diagnostic = None
    cso = None
    target_view = None
    rpm_sources = None
    log.event("start", version=VERSION, model=model.public_config(), config=asdict(config))
    try:
        if source_package:
            # Debian source packages are archives; edit the patched tree and rebuild on exit.
            unpacked = debsrc.unpack(repo / "input", workspace / "work/.bb-src")
            log.event("source_unpacked", format=unpacked["format"], dsc=unpacked["dsc"],
                      members=unpacked["members"], bytes=unpacked["bytes"])
            edit_root, prefix = unpacked["tree"], ""
        else:
            edit_root, prefix = repo, ("input/" if (repo / "input").is_dir() else "")
        quilt_prefix = ("" if unpacked is not None and unpacked["format"] == "3.0 (quilt)" else
                        "input/" if unpacked_format == "3.0 (quilt)" else None)
        tools = tools_factory(edit_root, workspace / "input/initial-build.log", allowed_prefix=prefix,
                              output=workspace / "output",
                              before_write=_guard_quilt(policy.before_write, quilt_prefix))
        initial = tools.initial_observation()
        task = {"task": metadata or {}, "initial_evidence": initial,
                "validation": "An independent build happens after the agent exits."}
        try:
            failure = digest.failure_digest(workspace / "input/initial-build.log")
            divergence = digest.divergence_map(edit_root / prefix if prefix else edit_root, failure, prefix)
            task["failure_digest"], task["architecture_divergence"] = failure, divergence
            digest_ids = [item["id"] for item in failure["diagnostics"]]
            log.event("digest_ready", diagnostics=len(digest_ids), hits=len(divergence["hits"]),
                      implicated=len(divergence["implicated_files"]))
        except (OSError, ValueError, UnicodeError, re.error) as error:
            log.event("digest_failed", error_type=type(error).__name__)
        if config.oracle_check:
            try:
                cso = Session(workspace / "input/initial-build.log", edit_root, target_arch, prefix,
                              scratch=workspace / "work/.bb-cso")
                task["calibrated_oracles"] = cso.overview()
                log.event("oracle_session_ready", oracle_kind=cso.kind, step=cso.step.get("step"),
                          failing=len(cso.universe.failing) if cso.universe else 0,
                          passing=len(cso.universe.passing) if cso.universe else 0)
            except (OSError, ValueError, UnicodeError, re.error, RecursionError) as error:
                cso = None
                log.event("oracle_session_failed", error_type=type(error).__name__)
        if config.target_view:
            try:
                target_view = TargetView(edit_root, prefix, source_arch, target_arch)
                task["target_view"] = target_view.overview()
                log.event("target_view_ready", holes=len(target_view.holes))
            except (OSError, ValueError, UnicodeError, RecursionError) as error:
                target_view = None
                log.event("target_view_failed", error_type=type(error).__name__)
        try:
            with (workspace / "input/initial-build.log").open("rb") as stream:
                log_text = stream.read(LOG_LIMIT).decode("utf-8", "replace")
            requirements = obligations.environment_requirements(edit_root, log_text, prefix=prefix)
            if requirements:
                task["environment_requirements"] = {"findings": requirements, "note": ENVIRONMENT_NOTE}
            log.event("environment_scanned", findings=len(requirements))
        except (OSError, ValueError, UnicodeError, re.error) as error:
            log.event("environment_scan_failed", error_type=type(error).__name__)
        if unpacked is not None:
            task["source_layout"] = {"format": unpacked["format"], "package": unpacked["source"],
                                     "version": unpacked["version"], "note": DEBIAN_NOTE}
        elif unpacked_format is not None:
            task["source_layout"] = {"format": unpacked_format, "layout": "unpacked source tree under input/",
                                     "note": UNPACKED_NOTE}
        if "source_layout" in task:
            # A later repair round gets the package the previous round delivered; its edits look like
            # upstream code unless they are named.  The rules allow several rounds (competition FAQ).
            prior = debsrc.prior_repairs(unpacked["tree"] if unpacked is not None else repo / "input")
            if prior:
                task["source_layout"]["prior_repairs"] = {"patches": prior, "note": PRIOR_REPAIR_NOTE}
                log.event("prior_repairs_found", patches=len(prior))
        upstream = None
        if unpacked is None and unpacked_format is None and (repo / "input").is_dir():
            # An RPM Case: the upstream code is only inside the spec's source archives.  They are
            # extracted outside work/repo, which the platform diffs, and offered read-only.
            try:
                extracted = extract_sources(repo / "input", workspace / "work/.bb-rpm-sources")
                if extracted is not None:
                    upstream = UpstreamTools(extracted["root"], workspace / "input/initial-build.log")
                    rpm_sources = extracted
                    task["source_layout"] = {
                        "format": "rpm spec", "spec": "input/" + extracted["spec"],
                        "source_archives": extracted["archives"], "skipped_archives": extracted["skipped"],
                        "note": RPM_SOURCES_NOTE}
                    log.event("upstream_sources_extracted", archives=len(extracted["archives"]),
                              files=sum(a["files"] for a in extracted["archives"]),
                              skipped=len(extracted["skipped"]))
            except Exception as error:  # noqa: BLE001 - an optional view; the Case runs without it
                upstream = rpm_sources = None
                shutil.rmtree(workspace / "work/.bb-rpm-sources", ignore_errors=True)
                log.event("upstream_sources_failed", error_type=type(error).__name__)
        task["target_environment"] = environment.overview()
        context = Context(task)
        specs = {**tools.tool_specs, "recall_observation": RECALL, "finish": FINISH}
        if upstream is not None:
            specs.update(upstream_specs())
        if environment.packages:
            specs["query_environment"] = QUERY_ENVIRONMENT
        diagnoser = Diagnoser(environment, edit_root / prefix if prefix else edit_root, log_text, prefix=prefix)
        specs["diagnose"] = DIAGNOSE
        if cso is not None and cso.kind in ("compile_unit", "test"):
            specs["calibrate_oracle"] = CALIBRATE
        functions = [{"type": "function", "function": {"name": name, **spec}}
                     for name, spec in specs.items()]
        log.save("initial.json", context.initial)
        for step in range(config.max_calls):
            if deadline - time.monotonic() < min(MIN_REQUEST_SECONDS, config.wall_seconds * 0.05):
                # A request this close to the deadline would time out before any answer arrives.
                outcome, summary = "time_budget_exhausted", "The Case time budget ended."
                break
            remaining_calls = config.max_calls - step - 1
            # Time left is what decides whether a returned finding can still be acted on.
            remaining_seconds = max(0.0, deadline - time.monotonic())
            review = None
            request_identity = _identity(tools)
            if tools.modified_paths and reviewed_identity != request_identity:
                diff = tools.execute("show_diff", {})
                review = {"instruction": "Review this actual current candidate before finishing. Correct unintended changes.",
                          "diff": diff, "text_checks": tools.execute("validate", {}),
                          "integrity_signals": policy.review(_changes(tools))}
                oracle_check = _oracle_check(cso, log)
                if oracle_check is not None:
                    review["calibrated_oracle_check"] = {**oracle_check, "meaning": (
                        "discharged = the calibrated defect no longer holds on the failing and predicted instances; "
                        "incomplete = this candidate removed it from some instances but it still holds on others the "
                        "build compiles (fix those too); unaddressed = the candidate does not change the property "
                        "(acceptable when the fix acts through flags or build files; check that it really covers the "
                        "failing and predicted instances); test_changed = a failing test itself was edited (only to "
                        "correct a test that is wrong for the target, never to relax it); "
                        "regressed = it newly holds on an instance that passed; "
                        "vanished = an instance left the build or test run, which changes the requirement, not the defect")}
                    log.event("oracle_checked", source_version=tools.version, state=oracle_check["state"])
                if target_view is not None:
                    try:
                        tv = target_view.check(_candidate_key(tools), _changes(tools))
                        review["target_view_check"] = tv
                        log.event("target_view_checked", source_version=tools.version, state=tv["state"],
                                  structure=len(tv["structure"]), coverage=len(tv["target_coverage"]),
                                  holes_after=len(tv["presence_holes_after"]))
                    except (OSError, ValueError, UnicodeError, RecursionError) as error:
                        log.event("target_view_check_failed", error_type=type(error).__name__)
                rpm_check = _rpm_patch_check(repo, rpm_sources, tools, log)
                if rpm_check is not None:
                    review["rpm_patch_check"] = {**rpm_check, "meaning": (
                        "applies = every patch file this candidate adds or changes applies as rpmbuild %prep "
                        "applies it (GNU patch, no fuzz, after the Case's own patches); findings = rpmbuild would "
                        "stop in %prep or never apply the patch, before anything is compiled; not_modelled = this "
                        "spec applies patches in a way the replay does not reproduce, so check the patch yourself")}
                    log.event("rpm_patch_checked", source_version=tools.version, state=rpm_check["state"],
                              findings=len(rpm_check["findings"]))
            state = {"source_version": tools.version, "remaining_calls_including_this": remaining_calls + 1,
                     "remaining_seconds": round(remaining_seconds, 2),
                     "modified_paths": tools.modified_paths,
                     "observation_ids": list(context.observations),
                     "history_policy": "Whole old exchanges may be omitted; recall exact observations by id."}
            if tools.modified_paths:
                current_key = _candidate_key(tools)
                current_gate = candidate_gates.get(current_key)
                state["candidate_consequence_gate"] = ({
                    "candidate_key": current_key,
                    "status": "findings_returned" if current_gate["gaps"] or current_gate["obligations"] else "clear",
                    "finding_count": len(current_gate["gaps"]) + len(current_gate["obligations"]),
                    "feedback_delivered": current_gate["feedback_delivered"],
                    "next_step": ("Revise this candidate or resolve the stated closure gaps; a new edit is checked again "
                                  "when you call finish."),}
                    if current_gate else {
                        "candidate_key": current_key, "status": "runs_on_finish",
                        # No tool runs this check: the controller runs it when finish is called. An earlier
                        # wording ("Run a consequence check ... before finishing") made the model re-run
                        # diagnose or calibrate_oracle on an unchanged candidate until the budget ran out.
                        "next_step": ("The controller runs this check automatically when you call finish; no "
                                      "other tool runs it. When the candidate is complete, call finish: if the "
                                      "check finds a gap it returns it and you can still revise."),
                        "supersedes_candidate": next(reversed(candidate_gates), None),
                        "prior_candidate_findings": ([{
                            "candidate_key": previous["candidate_key"], "gaps": previous["gaps"],
                            "obligations": previous["obligations"]}
                            for previous in list(candidate_gates.values())[-1:]
                            if previous["gaps"] or previous["obligations"]])})
            if tools.modified_paths and not searched_after_edit and any(
                    not name.removeprefix(prefix).startswith(PACKAGING_PREFIXES) for name in tools.modified_paths):
                # Advice, not a refusal: finish no longer waits on it (checks/closure.py SEARCH_GAP).
                state["search_note"] = ("No search_source since your last edit. If the same defect can occur "
                                        "elsewhere (other files, targets or architectures), search once before "
                                        "finishing; finish does not require it.")
            if cso is not None and tools.modified_paths:
                try:
                    oracle_status = cso.status(_candidate_key(tools))
                except (OSError, ValueError, UnicodeError, re.error, RecursionError) as error:
                    oracle_status = None
                    log.event("oracle_status_failed", error_type=type(error).__name__)
                if oracle_status is not None:
                    state["calibrated_oracle_status"] = oracle_status
                    if oracle_status["state"] in ("incomplete", "vanished", "regressed"):
                        state["oracle_next_step"] = (
                            "The current candidate leaves calibrated instances unresolved: "
                            + ", ".join(oracle_status["outstanding"][:12] or oracle_status["vanished"] or oracle_status["regressed"])
                            + ". Fix them with the same change, or explain in finish why they do not fail.")
            note = policy.budget_note(remaining_calls + 1, bool(tools.modified_paths),
                                      max(0, deadline - time.monotonic()))
            if note:
                state["budget_note"] = note
            else:
                commit = policy.commitment_note(step + 1, config.max_calls, bool(tools.modified_paths),
                                                offered=commit_offered,
                                                time_fraction=(time.monotonic() - started) / config.wall_seconds)
                if commit:
                    state["commitment_note"] = commit
                    commit_offered = True
            if discarded_note:
                state["discarded_response"] = discarded_note
                discarded_note = None
            messages, omitted = context.project(policy.system, state, config.context_chars, review)
            calls += 1
            # Record intent before an external request: an interrupted outcome may be unknown.
            log.save(f"request-{calls:03d}.json", {"messages": messages, "tools": functions})
            log.event("model_request_started", call=calls, omitted_exchanges=omitted)
            try:
                response = model.complete(messages, functions, deadline=deadline)
            except ModelError as error:
                # A complete HTTP response whose output was cut off is a lost step, not a lost run.
                # This is a new request with new state, never a resend of the same request.
                if (error.code != "incomplete_completion" or error.usage is None or discarded >= MAX_DISCARDED
                        or (error.response_info or {}).get("finish_reason") != "length"):
                    raise
                discarded += 1
                for key in usage:
                    usage[key] += error.usage[key]
                log.event("response_discarded", call=calls, reason="output_length_limit", usage=error.usage)
                discarded_note = ("Your previous response reached the output length limit and was discarded "
                                  "without executing anything. Keep reasoning short and call one tool.")
                continue
            successful += 1
            for key in usage:
                usage[key] += response["usage"][key]
            log.save(f"response-{calls:03d}.json", response)
            log.event("model_request_finished", call=calls, usage=response["usage"],
                      finish_reason=response["finish_reason"], response_model=response.get("response_model"))
            if time.monotonic() >= deadline:
                outcome, summary = "time_budget_exhausted", "Late response was recorded but not executed."
                break
            if _identity(tools) != request_identity:
                raise ValueError("source_changed_during_model_request")
            if review is not None and not review["diff"]["truncated"]:
                reviewed_identity = request_identity
                log.event("candidate_review_exposed", source_version=tools.version)
            message = response["message"]
            # The one sentence SYSTEM asks for is the model's own account of what it believes; it
            # is copied out of the exchange so evicting old exchanges cannot take it away.
            context.note(message.get("content") or "")
            native_calls = message.get("tool_calls") or []
            if native_calls:
                text_streak = 0
            elif not tools.modified_paths and remaining_calls > 0 and text_streak < MAX_TEXT_NUDGES:
                # A text-only answer before any edit is almost always narration ("let me read the
                # failing file first"), not a decision to give up; treating it as finish ended the
                # run with no candidate after one call.  It costs this call; the model is told how
                # to stop if it really means to.  No edit is lost, so nothing is at risk.  After
                # MAX_TEXT_NUDGES in a row the next text answer is taken as the finish it looks like,
                # so a model that only ever answers in text cannot spend the whole call budget.
                text_streak += 1
                discarded_note = ("Your previous response had no tool call, so nothing was executed and the "
                                  "run did not end. Call a tool to continue; to stop without a repair, call "
                                  "finish with summary and unresolved.")
                log.event("text_response_continued", call=calls, streak=text_streak)
                continue
            if not native_calls:
                # 10,000 is finish's own summary limit; a longer final answer is kept, not fatal: policy.finish
                # used to raise outside the try below and end the run as runtime_error, dropping the candidate.
                finish_arguments = {"summary": message["content"][:10000], "unresolved": []}
                try:
                    accepted_finish = policy.finish(finish_arguments,
                        review_complete=not tools.modified_paths or reviewed_identity == _identity(tools))
                except ValueError as error:
                    accepted_finish = None
                    discarded_note = str(error)
                    log.event("text_finish_rejected", call=calls, candidate_key=_candidate_key(tools),
                              reason="finish_arguments")
                    continue
                try:
                    gate = _finish_candidate(tools, finish_arguments, config=config, edit_root=edit_root,
                                             log_text=log_text, prefix=prefix, digest_ids=digest_ids,
                                             searched_after_edit=searched_after_edit, calls=calls,
                                             candidate_gates=candidate_gates, log=log, cso=cso,
                                             remaining_calls=remaining_calls, remaining_seconds=remaining_seconds,
                                             rpm_check=lambda: _rpm_patch_check(repo, rpm_sources, tools, log))
                except ValueError as error:
                    gate = candidate_gates.get(_candidate_key(tools))
                    closure_gate = gate
                    accepted_finish = None
                    discarded_note = str(error)
                    log.event("text_finish_rejected", call=calls,
                              candidate_key=_candidate_key(tools), reason="candidate_consequence_findings")
                else:
                    closure_gate = gate
                if accepted_finish is not None:
                    closure = finish_arguments.get("closure")
                    status, outcome, summary = "completed", "finished", finish_arguments["summary"]
                    break
                continue
            accepted_finish = None
            exchange = [message]
            # Providers can emit a batch despite parallel_tool_calls=false. Execute
            # it in order; keep every original id and never parallelize model calls.
            for index, call in enumerate(native_calls):
                action = call["function"]["name"]
                arguments = None
                tool_calls += 1
                try:
                    if index >= MAX_TOOLS_PER_RESPONSE:
                        raise ValueError(f"Not executed: at most {MAX_TOOLS_PER_RESPONSE} tool calls are run per response")
                    if time.monotonic() >= deadline:
                        raise ValueError("Case deadline exhausted before tool execution")
                    arguments = json.loads(call["function"]["arguments"])
                    if not isinstance(arguments, dict) or action not in specs:
                        raise ValueError("Unknown tool or arguments are not an object")
                    if action == "finish" and len(native_calls) != 1:
                        raise ValueError("finish must be the only tool call in its message")
                    policy.before_tool(action, arguments, remaining_calls=remaining_calls, tools=tools)
                    log.event("tool_started", call=calls, tool_call_id=call["id"],
                              action=action, arguments=arguments, source_version=tools.version)
                    if action == "finish":
                        accepted_finish = policy.finish(arguments,
                            review_complete=not tools.modified_paths or reviewed_identity == _identity(tools))
                        if (config.closure_check or config.obligation_check or cso is not None) and tools.modified_paths:
                            try:
                                gate = _finish_candidate(tools, arguments, config=config, edit_root=edit_root,
                                                         log_text=log_text, prefix=prefix, digest_ids=digest_ids,
                                                         searched_after_edit=searched_after_edit, calls=calls,
                                                         candidate_gates=candidate_gates, log=log, cso=cso,
                                                         remaining_calls=remaining_calls,
                                                         remaining_seconds=remaining_seconds,
                                                         rpm_check=lambda: _rpm_patch_check(
                                                             repo, rpm_sources, tools, log))
                            except ValueError:
                                closure_gate = candidate_gates.get(_candidate_key(tools))
                                accepted_finish = None
                                raise
                            closure_gate = gate
                        closure = arguments.get("closure")
                        result = {"attempt_finished": True, "build_verified": False}
                    elif action == "recall_observation":
                        result = context.recall(arguments, tools.version)
                    elif action == "calibrate_oracle":
                        result = cso.calibrate(arguments)
                        log.event("oracle_calibrated", call=calls, state=result["state"],
                                  predicted=result.get("predicted_count"),
                                  oracle=result.get("oracle") or result.get("duplicate_of"))
                    elif action == "query_environment" and "query_environment" in specs:
                        result = environment.execute(arguments)
                    elif action == "diagnose":
                        result = diagnoser.execute(arguments)
                        # A refuted claim is a fact the controller established; it survives the
                        # exchange that reported it, so a later hypothesis cannot rest on it again.
                        for claim in result["claims"]:
                            if claim["verdict"] == "refuted":
                                context.fact(f"refuted: {claim.get('text') or claim.get('kind')}")
                        log.event("diagnosed", call=calls, state=result["state"], category=result["category"],
                                  claims=len(result["claims"]),
                                  refuted=sum(1 for c in result["claims"] if c["verdict"] == "refuted"))
                    elif action == "apply_edits":
                        result = tools.execute(action, arguments)
                        context.fact("candidate edited: " + ", ".join(result.get("modified_paths") or []))
                        searched_after_edit = False
                    elif action == "revert_last":
                        result = tools.execute(action, arguments)
                        context.fact("candidate reverted to: " + (", ".join(result.get("modified_paths") or []) or "no edit"))
                        searched_after_edit = False
                    elif action == "search_source":
                        result = tools.execute(action, arguments)
                        searched_after_edit = True
                    elif action in UpstreamTools.ACTIONS and upstream is not None:
                        result = upstream.execute(action, arguments)
                    else:
                        result = tools.execute(action, arguments)
                    observation = context.remember(action, result, tools.version)
                    if action in ("read_file", "read_log", "search_source", "list_files", *UpstreamTools.ACTIONS):
                        context.note_read(action, arguments, observation["observation_id"])
                    log.event("tool_finished", call=calls, tool_call_id=call["id"], **observation)
                except (ValueError, UnicodeError, KeyError, TypeError, OSError) as error:
                    # OSError: a path the filesystem refuses (a 300-character name, an unreadable
                    # file) is the tool call's failure, not the run's.  In an earlier version it
                    # escaped to the outer handler and ended the run as runtime_error, dropping any
                    # candidate.
                    observation = {"error": model.redact(str(error))[:1500], "source_version": tools.version,
                                   "tool_schema": specs.get(action), "effect": "Tool did not complete successfully."}
                    log.event("tool_error", call=calls, action=action, tool_call_id=call["id"], **observation)
                exchange.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(observation, ensure_ascii=False)})
            context.exchanges.append(exchange)
            if accepted_finish is not None:
                status, outcome = "completed", "finished"
                summary, unresolved = accepted_finish["summary"], accepted_finish["unresolved"]
                break
    except ModelError as error:
        outcome, summary = "model_error", error.code
        usage_complete = not error.request_sent or error.usage is not None
        if error.usage is not None:
            for key in usage:
                usage[key] += error.usage[key]
        diagnostic = {**error.diagnostic(), "call": calls,
                      "elapsed_seconds": round(time.monotonic() - started, 4)}
        log.event("model_error", **diagnostic)
    except Exception as error:
        outcome, summary = "runtime_error", type(error).__name__
        log.event("runtime_error", error_type=type(error).__name__)
        diagnostic = {"stage": "runtime", "error_type": type(error).__name__, "call": calls}
    modified, review_complete = [], False
    try:
        modified = tools.modified_paths if tools is not None else []
        review_complete = not modified or reviewed_identity == _identity(tools)
        if tools is not None:
            patch = _unified(_changes(tools))
            (workspace / "output/candidate.diff").write_text(model.redact(patch), encoding="utf-8", errors="replace")
    except Exception as error:
        status, outcome, summary = "failed", "snapshot_error", type(error).__name__
        modified = sorted(tools._originals) if tools is not None else []
        review_complete = False
        log.event("snapshot_error", error_type=type(error).__name__, paths_may_be_incomplete=True)
        diagnostic = {"stage": "snapshot", "error_type": type(error).__name__, "call": calls}
    delivered_on = None
    if modified and status != "completed" and outcome in DELIVER_ON and review_complete is not None:
        # Edits are transactional, so the tree holds a whole candidate; a failed build scores
        # the same as no candidate, so the last candidate is delivered rather than dropped.
        status, delivered_on = "completed", outcome
        log.event("candidate_delivered_on_exit", run_outcome=outcome, modified=len(modified))
    delivery_detail = None
    if unpacked_format == "3.0 (quilt)" and modified and status == "completed":
        try:
            rows = [{**row, "path": row["path"][len("input/"):]} for row in _changes(tools)
                    if row["path"].startswith("input/")]
            quilt = debsrc.record_quilt_patch(repo / "input", rows, summary)
            log.event("quilt_patch_recorded", **quilt)
        except (debsrc.DebSrcError, OSError, UnicodeError) as error:
            status, outcome = "failed", "quilt_record_failed"
            diagnostic = {"stage": "quilt_patch", "error_type": type(error).__name__,
                          "message": model.redact(str(error))[:300]}
            log.event("quilt_record_failed", **diagnostic)
    if unpacked is not None and modified and status == "completed":
        try:
            delivery_detail = debsrc.repack(repo / "input", unpacked, summary=summary)
            log.event("source_repacked", **{k: v for k, v in delivery_detail.items() if k != "changed_paths"},
                      changed_paths=delivery_detail.get("changed_paths", []))
        except (debsrc.DebSrcError, OSError, UnicodeError) as error:
            status, outcome = "failed", "repack_failed"
            diagnostic = {"stage": "repack", "error_type": type(error).__name__,
                          "message": model.redact(str(error))[:300]}
            log.event("repack_failed", **diagnostic)
    scratch = workspace / "work/.bb-rpm-sources"
    try:
        if scratch.is_dir() and not scratch.is_symlink():
            # The extraction is outside work/repo and never delivered; it is removed so the workspace
            # keeps only the Case and the repair.
            shutil.rmtree(scratch, ignore_errors=True)
            log.event("upstream_sources_removed", removed=not scratch.exists())
    except OSError as error:
        log.event("upstream_sources_remove_failed", error_type=type(error).__name__)
    report = {"schema_version": "0.1", "status": status, "agent_version": VERSION,
              "run_outcome": outcome, "message": summary, "unresolved": unresolved,
              "modified_paths": modified, "model_calls": calls, "successful_responses": successful,
              "tool_calls": tool_calls, "usage": usage, "usage_complete": usage_complete,
              "final_candidate_exposed_to_review": review_complete,
              "delivered_on": delivered_on,
              "quilt_patch": quilt, "closure": closure, "closure_gate": closure_gate,
              "candidate_gates": list(candidate_gates.values()),
              "calibrated_oracles": cso.report() if cso is not None else None,
              "target_view": target_view.report() if target_view is not None else None,
              "delivery": ("repack_failed" if outcome == "repack_failed" else
                           "quilt_record_failed" if outcome == "quilt_record_failed" else
                           "candidate_ready" if status == "completed" and modified else
                           "no_candidate" if not modified else "incomplete_attempt"),
              "source_package": None if unpacked is None else {
                  "format": unpacked["format"], "dsc": unpacked["dsc"],
                  "rebuilt": bool(delivery_detail and delivery_detail.get("status") == "rebuilt"),
                  "rewritten": (delivery_detail or {}).get("rewritten", []),
                  "upstream_patch": (delivery_detail or {}).get("upstream_patch")},
              "model": model.public_config(), "budget": asdict(config),
              "verification": {"build": "not_executed", "official_canonical": "not_assessed",
                               "semantic_correctness": "not_proven"},
              "elapsed_seconds": round(time.monotonic() - started, 4)}
    if diagnostic is not None:
        report["diagnostic"] = diagnostic
    if cso is not None:
        cso.close()
    log.save("agent-result.json", report)
    log.event("end", status=status, run_outcome=outcome)
    return report
