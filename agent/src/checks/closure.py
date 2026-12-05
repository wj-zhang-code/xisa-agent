"""Finish-time closure check against the mechanical failure digest; advisory, applied at most once.

It checks bookkeeping, not truth: every digest diagnostic has an account, files named as fixing a
diagnostic were edited, and the source was searched after the last edit for other instances.

``by`` is free text.  An earlier version read it as one of three exact shapes (bare path, "path
(why)", "path: why"), so a true answer that listed several edited files or separated the reason
with a dash scored as a gap; in one development run this made the model rewrite five accounts that
were already correct.  Here ``by`` is split into clauses and a path counts when it begins a clause, so
"input/a.rs, input/b.rs — because …" passes.  A path only mentioned inside prose still does not
count, and neither does a path that was not edited.  An account that says only "same files" is
accepted when an earlier account in the same closure named an edited file, which is what it
refers to.
"""
from __future__ import annotations

import re

MAX_REQUIRED_IDS = 12

# A repository path as the tools report it: no spaces, only tree characters.
_PATH = re.compile(r"[A-Za-z0-9._+-]+(?:/[A-Za-z0-9._+-]+)*")
_CLAUSE = re.compile(r"\s*(?:[,;|]|\band\b|—|–|-(?=\s)|\n)+\s*")
_LEADERS = "([{<\"'`*_"
_TRAILERS = ".,;:)]}>\"'`*_"
# "same seven files", "these modules", "as above": a deictic reference to an earlier account.
_ANAPHOR = re.compile(r"\b(?:same|these|those|above|previous|aforementioned)\b", re.I)


def _clauses(reference) -> list[str]:
    return [part for part in _CLAUSE.split(str(reference or "")) if part.strip()]


def _leading_path(clause: str) -> str | None:
    """The path a clause starts with, after punctuation such as a backtick or a bracket."""
    text = clause.strip().lstrip(_LEADERS)
    match = _PATH.match(text)
    if not match:
        return None
    token = match.group().rstrip(_TRAILERS)
    # "debian/rules.extra" is a different file, not debian/rules with punctuation.
    return token or None


def _matches(token: str, modified_paths: list[str]) -> bool:
    """A written path may drop a leading part ("src/a.c" for "input/src/a.c") or a git prefix.

    Only the token as written is suffix-matched: reducing "a/foo.c" to "foo.c" and then matching
    by suffix would let it name an edited "b/foo.c".
    """
    exact = {token, token.removeprefix("a/").removeprefix("b/")}
    nested = "/" in token
    return any(path in exact or (nested and path.endswith("/" + token)) for path in modified_paths)


def _mentions_edited_file(reference, modified_paths: list[str], earlier: list[str] = ()) -> bool:
    """True when ``reference`` names an edited file, directly or by pointing at an earlier account."""
    clauses = _clauses(reference)
    for clause in clauses:
        token = _leading_path(clause)
        if token and _matches(token, modified_paths):
            return True
    # A path to an edited file anywhere in the account also counts, as long as it contains a "/":
    # in one of the organizers' hosted smoke tests the model wrote "Removed the ... from %build in
    # input/buildbench-hello.spec" and was refused once.  A bare file name in prose ("description
    # mentions rules") still does not.
    # Replaying all 340 recorded "fixed" accounts changes none of their verdicts.
    # Inside prose only the full path as show_diff prints it counts ("input/buildbench-hello.spec"),
    # not a shortened one: "description mentions debian/rules later" must still be refused.
    full = set(modified_paths)
    for match in _PATH.finditer(str(reference or "")):
        token = match.group().rstrip(_TRAILERS)
        if token in full and "/" in token:
            return True
    # "same seven files", "these modules": refers to an account that did name an edited file.
    return bool(earlier) and any(_ANAPHOR.search(clause) for clause in clauses[:1])


def closure_gaps(closure, digest_ids: list[str], modified_paths: list[str], searched_after_edit: bool,
                 search_needs: bool = True, require_search: bool = False) -> list[str]:
    """Bookkeeping gaps in a finish closure.

    ``searched_after_edit`` says whether a source search was made after the last edit.  When
    ``search_needs`` and ``require_search`` are both set, a missing search is a gap.  The caller
    clears ``search_needs`` for an edit confined to packaging (debian/), which creates no new
    source instances; ``require_search`` is off by default (see SEARCH_GAP).
    """
    if not isinstance(closure, dict):
        return ["finish.closure is missing: state the architecture difference and account for each digest "
                "diagnostic id (" + ", ".join(digest_ids[:MAX_REQUIRED_IDS]) + ")" if digest_ids else
                "finish.closure is missing: state the architecture difference"]
    gaps = []
    if not str(closure.get("arch_difference", "")).strip():
        gaps.append("closure.arch_difference is empty: say what differs between the architectures and why the source architecture passes")
    accounted = {}
    for item in closure.get("diagnostics") or []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            accounted[item["id"]] = item
    missing = [d for d in digest_ids[:MAX_REQUIRED_IDS] if d not in accounted]
    if missing:
        gaps.append("closure.diagnostics has no account for " + ", ".join(missing))
    edited = ", ".join(sorted(path.removeprefix("input/") for path in modified_paths))
    named: list[str] = []
    for ident, item in accounted.items():
        if item.get("status") != "fixed":
            continue
        by = str(item.get("by") or "").strip()
        if _mentions_edited_file(by, modified_paths, named):
            named.append(by)
            continue
        gaps.append(f"{ident} is marked fixed but 'by' names no edited file; start 'by' with the exact "
                    f"path you edited, copied from show_diff ({by or 'empty'}; edited: {edited or 'none'})")
    if modified_paths and search_needs and not searched_after_edit and require_search:
        gaps.append(SEARCH_GAP)
    return gaps


# Not a refusal.  Across all recorded earlier versions, 48 finishes were refused for this gap
# alone and not one was followed by a new edit -- the model searched, found nothing new and finished
# with the same candidate, at 1-4 calls (130-140k tokens in one development run) per refusal.  The
# instruction stays in the system prompt; engine.py reports a missing search in the review instead.
SEARCH_GAP = ("no source search after the last edit: run search_source for other places with the same problem "
              "(other files, targets or architectures) after your last edit, then finish")
