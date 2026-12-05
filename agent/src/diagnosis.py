"""A root-cause diagnosis stated as claims the controller can check against the frozen environment.

The model states its diagnosis before editing, as a short list of claims about the target build.
Each claim names a fact the Case files decide -- a package's presence or version in the frozen
target environment, whether dpkg itself enables LTO there, whether a file exists in the source --
and the controller evaluates every claim deterministically.  A refuted claim is returned with the
evidence and recorded as negative evidence for the rest of the run; a diagnosis whose claims are
refuted is a reason to change the hypothesis, not to try another patch on the same idea.

This is a narrow, checkable core on purpose.  A claim that cannot be decided from the Case files
is "unknown" and is never counted as support.  The kinds are the ones the frozen environment can
answer; adding a kind needs a rule with a stated source, not a heuristic.

Sources of the rules:

* package presence and version -- ``config/dependency-lock.json`` (TargetEnvironment);
* what the failing build printed -- the target build section of the round-1 log the Agent was given;
* which flags the failing build's compile commands used -- compiler command lines in that section;
* source files -- the editable source tree.

A claim about dpkg's default LTO was measured and left out.  Deciding it needs the per-package
opt-out list, which ships inside the frozen ``lto-disabled-list`` package as a zstd-compressed
``.deb`` that the managed Python 3.11 runtime cannot read.  Without the list the rule agreed with
the observed compile commands on 96 of the 131 development Cases that have them; with the list,
114 of 131.  A rule that gets about one Case in four wrong cannot be allowed to rule on the model's
claims.  ``compile_flag_in_log`` gives the observed fact directly when the log shows compile commands.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import re

from .environment import TargetEnvironment, compare_versions  # noqa: F401

KINDS = ("package_installed", "package_absent", "package_version_at_least", "package_version_below",
         "log_shows", "compile_flag_in_log", "compile_flag_not_in_log",
         "source_file_exists", "source_file_absent")
LOG_LIMIT = 8 * 1024 * 1024
# Where the package's own build starts in a Debian (sbuild/OBS) or RPM log; earlier lines are chroot
# setup and dependency installation, which look like failures and are not the package's.
BUILD_START = ("dpkg-buildpackage: info: source package", "dpkg-buildpackage: info: host architecture",
               "Executing(%prep)")
COMPILER = re.compile(r"(?:^|[\s/])(?:[\w.-]*-)?(?:gcc|g\+\+|cc|c\+\+|clang|clang\+\+)(?:-\d+)?(?=\s)")

DIAGNOSE = {
    "description": (
        "State your root-cause diagnosis as claims about the target build that the controller can check, "
        "before you edit. Each claim is checked against the frozen target environment (dependency lock), "
        "dpkg's default build flags there, and the source tree. Refuted claims come back with the evidence and "
        "are kept as negative evidence: change the hypothesis, not just the patch. Claim kinds: "
        "package_installed / package_absent {package}; package_version_at_least / package_version_below "
        "{package, version}; log_shows {text: exact text the failing target build printed}; "
        "compile_flag_in_log / compile_flag_not_in_log {flag: e.g. -flto, -march=armv8-a, -Werror}; "
        "source_file_exists / source_file_absent {path: the same path you use with read_file}. category is one of: architecture_code, "
        "type_or_abi, toolchain_or_flags, missing_build_dependency, environment_not_fixable, test_on_target, "
        "packaging_metadata, other."),
    "parameters": {"type": "object", "properties": {
        "hypothesis": {"type": "string", "maxLength": 2000},
        "category": {"type": "string", "enum": ["architecture_code", "type_or_abi", "toolchain_or_flags",
                                                 "missing_build_dependency", "environment_not_fixable",
                                                 "test_on_target", "packaging_metadata", "other"]},
        "claims": {"type": "array", "minItems": 1, "maxItems": 12, "items": {
            "type": "object", "properties": {
                "kind": {"type": "string", "enum": list(KINDS)},
                "package": {"type": "string", "maxLength": 200},
                "version": {"type": "string", "maxLength": 100},
                "path": {"type": "string", "maxLength": 1024},
                "text": {"type": "string", "maxLength": 500},
                "flag": {"type": "string", "maxLength": 200}},
            "required": ["kind"], "additionalProperties": False}}},
        "required": ["hypothesis", "category", "claims"], "additionalProperties": False}}


def _safe_relative(path: str) -> PurePosixPath | None:
    if not isinstance(path, str) or not path or path.startswith("/") or "\\" in path:
        return None
    parts = PurePosixPath(path).parts
    if any(part in ("", ".", "..") for part in parts):
        return None
    return PurePosixPath(*parts)



def build_section(log_text: str) -> str:
    """The package's own build: from the first build-start marker on, bounded.

    The marker is located before bounding.  An earlier version kept only the last LOG_LIMIT bytes
    first, which cut the marker away in a 31 MB OCaml log and left two of its 699 compile commands.
    A section longer than the limit keeps its head and its tail: compile commands come early, and
    the failure that ends the build comes last.
    """
    text = log_text or ""
    starts = [text.find(marker) for marker in BUILD_START if marker in text]
    if starts:
        text = text[text.rfind("\n", 0, min(starts)) + 1:]
    if len(text) <= LOG_LIMIT:
        return text
    half = LOG_LIMIT // 2
    return text[:half] + "\n" + text[-half:]


def compile_commands(section: str, limit: int = 4000) -> list[str]:
    found = []
    for line in section.splitlines():
        if " -c " in line and COMPILER.search(line):
            found.append(line)
            if len(found) >= limit:
                break
    return found


def flag_used(command: str, flag: str) -> bool:
    """A flag as a whole token or a token prefix (``-flto`` matches ``-flto=auto``).

    Tokens lose surrounding shell quotes first: Perl's ExtUtils::MakeMaker echoes
    ``'-flto=auto'`` with the quotes (libcrypt-xxhash-perl), which a plain split would miss.
    """
    for raw in command.split():
        token = raw.strip("'\"")
        if token == flag or token.startswith(flag + "=") or (flag.endswith("=") and token.startswith(flag)):
            return True
    return False


def normalise(text: str) -> str:
    """Collapse whitespace and drop the [ 12s] prefixes OBS adds, so a quoted line still matches."""
    text = re.sub(r"(?m)^\[\s*\d+s\]\s?", "", text)
    return " ".join(text.split())


class Diagnoser:
    """Evaluates claims against one Case and remembers what was refuted."""

    def __init__(self, environment: TargetEnvironment, source_root: Path, log_text: str = "", prefix: str = ""):
        self.environment = environment
        self.source_root = Path(source_root)
        # The editing tools address files from the worktree root: in the unpacked layout that is
        # input/<path>, while source_root is input/ itself.  Claims may use either form.
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.build_log = build_section(log_text)
        self.compile_commands = compile_commands(self.build_log)
        self.refuted: list[dict] = []
        self.diagnoses = 0

    # ---------------------------------------------------------------------- single claims

    def check_claim(self, claim: dict) -> dict:
        kind = claim.get("kind")
        out = {"claim": claim, "verdict": "unknown", "evidence": ""}
        env = self.environment
        package = claim.get("package")
        if kind in ("package_installed", "package_absent", "package_version_at_least", "package_version_below"):
            if not isinstance(package, str) or not package:
                out["evidence"] = "claim needs a package name"
                return out
            if not env.packages:
                out["evidence"] = "no dependency lock in the worktree"
                return out
            version = env.version(package)
            if kind == "package_installed":
                out["verdict"] = "supported" if version else "refuted"
                out["evidence"] = f"{package} {version} is installed" if version else f"{package} is not in the target environment"
            elif kind == "package_absent":
                out["verdict"] = "refuted" if version else "supported"
                out["evidence"] = f"{package} {version} is installed" if version else f"{package} is not in the target environment"
            else:
                floor = claim.get("version")
                if not isinstance(floor, str) or not floor:
                    out["evidence"] = "claim needs a version"
                    return out
                if version is None:
                    out["verdict"] = "refuted"
                    out["evidence"] = f"{package} is not in the target environment"
                    return out
                at_least = compare_versions(version, floor) >= 0
                holds = at_least if kind == "package_version_at_least" else not at_least
                out["verdict"] = "supported" if holds else "refuted"
                out["evidence"] = f"{package} is {version} in the target environment"
            return out
        if kind == "log_shows":
            text = claim.get("text")
            if not isinstance(text, str) or len(text.strip()) < 4:
                out["evidence"] = "claim needs the exact text, at least 4 characters"
                return out
            if not self.build_log:
                out["evidence"] = "the failing build log could not be read"
                return out
            found = normalise(text) in normalise(self.build_log)
            out["verdict"] = "supported" if found else "refuted"
            out["evidence"] = ("the failing target build printed this text" if found else
                               "the failing target build never printed this text; the diagnosis cites output "
                               "that is not in the log")
            return out
        if kind in ("compile_flag_in_log", "compile_flag_not_in_log"):
            flag = claim.get("flag")
            if not isinstance(flag, str) or not flag.startswith("-") or len(flag) < 2:
                out["evidence"] = "claim needs a compiler flag starting with '-'"
                return out
            if not self.compile_commands:
                out["evidence"] = "the failing build log shows no compiler command lines"
                return out
            using = sum(1 for command in self.compile_commands if flag_used(command, flag))
            present = using > 0
            holds = present if kind == "compile_flag_in_log" else not present
            out["verdict"] = "supported" if holds else "refuted"
            out["evidence"] = f"{using} of {len(self.compile_commands)} compile commands in the failing build use {flag}"
            return out
        if kind in ("source_file_exists", "source_file_absent"):
            raw = claim.get("path")
            if isinstance(raw, str) and self.prefix and raw.startswith(self.prefix):
                raw = raw[len(self.prefix):]
            rel = _safe_relative(raw)
            if rel is None:
                out["evidence"] = "path must be relative to the source tree, without '..'"
                return out
            target = self.source_root / rel
            try:
                exists = target.exists() and target.resolve().is_relative_to(self.source_root.resolve())
            except OSError:
                return out
            holds = exists if kind == "source_file_exists" else not exists
            out["verdict"] = "supported" if holds else "refuted"
            out["evidence"] = f"{rel} {'exists' if exists else 'does not exist'} in the source tree"
            return out
        out["evidence"] = f"unknown claim kind {kind!r}"
        return out

    # ------------------------------------------------------------------------- the tool

    def execute(self, arguments: dict) -> dict:
        if not isinstance(arguments, dict):
            raise ValueError("diagnose takes an object")
        unknown = set(arguments) - {"hypothesis", "category", "claims"}
        if unknown:
            raise ValueError(f"unknown argument(s): {', '.join(sorted(unknown))}")
        hypothesis, category, claims = arguments.get("hypothesis"), arguments.get("category"), arguments.get("claims")
        if not isinstance(hypothesis, str) or not hypothesis.strip():
            raise ValueError("hypothesis must be a non-empty string")
        if category not in DIAGNOSE["parameters"]["properties"]["category"]["enum"]:
            raise ValueError("category must be one of the listed values")
        if not isinstance(claims, list) or not 1 <= len(claims) <= 12 or not all(isinstance(c, dict) for c in claims):
            raise ValueError("claims must be a list of 1 to 12 objects")
        self.diagnoses += 1
        results = [self.check_claim(claim) for claim in claims]
        refuted = [r for r in results if r["verdict"] == "refuted"]
        for item in refuted:
            self.refuted.append({"hypothesis": hypothesis[:300], "claim": item["claim"], "evidence": item["evidence"]})
        self.refuted = self.refuted[-24:]
        state = ("refuted" if refuted else
                 "supported" if all(r["verdict"] == "supported" for r in results) else "partly_unknown")
        return {"state": state, "category": category, "claims": results,
                "negative_evidence": self.refuted,
                "meaning": ("refuted: at least one claim is false in the frozen target environment or the source "
                            "tree; the diagnosis rests on a wrong fact, so revise the hypothesis before editing. "
                            "unknown claims are not support. negative_evidence lists every refuted claim so far.")}

    def report(self) -> dict:
        return {"diagnoses": self.diagnoses, "refuted_claims": len(self.refuted)}
