"""Small per-Case state and output record; no implicit retries or resumption."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time


def write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    # errors="replace": a file name that is not UTF-8 (os.fsdecode gives lone surrogates) is written as
    # "?" instead of ending the run; valid text is unchanged byte for byte.
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
                         errors="replace")
    temporary.replace(path)


@dataclass(frozen=True)
class Config:
    # Counted in model calls, but the work is tool calls.  In the organizers' hosted smoke tests,
    # every call to the hosted model returned one tool call; DeepSeek, on which the earlier cap of
    # 40 was set, returned 1.70 per call (765 in 450).  6 of the 28 local builds that succeeded made
    # their final edit after tool call 38, which 40 one-tool calls cannot reach.  64 is about what
    # 40 DeepSeek calls held.  The 1140-second limit below still ends a slow run first.
    max_calls: int = 64
    wall_seconds: float = 1140
    context_chars: int = 200000
    cleanup_seconds: float = 10
    capture_content: bool = False
    closure_check: bool = True
    obligation_check: bool = True
    oracle_check: bool = True
    target_view: bool = True

    def validate(self):
        if type(self.max_calls) is not int or not 2 <= self.max_calls <= 100:
            raise ValueError("invalid call limit")
        if not 10 <= self.wall_seconds <= 1140 or not 1 <= self.cleanup_seconds < self.wall_seconds:
            raise ValueError("invalid time limit")
        if type(self.context_chars) is not int or not 30000 <= self.context_chars <= 1000000:
            raise ValueError("invalid context limit")
        if any(type(v) is not bool for v in (self.capture_content, self.closure_check, self.obligation_check)):
            raise ValueError("invalid capture or closure setting")


class RunLog:
    def __init__(self, output: Path, redact, started: float, *, capture_content=False):
        output.mkdir(parents=True, exist_ok=True)
        if any((output / name).exists() for name in ("events.jsonl", "agent-result.json")):
            raise ValueError("output already contains a run")
        self.output, self.redact, self.started = output, redact, started
        self.capture_content = capture_content

    @staticmethod
    def digest(value):
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8", "replace")
        return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "content_omitted": True}

    def clean(self, value):
        return json.loads(self.redact(json.dumps(value, ensure_ascii=False, allow_nan=False)))

    def event(self, kind: str, **fields):
        row = self.clean({"kind": kind, "elapsed_seconds": round(time.monotonic() - self.started, 4), **fields})
        if not self.capture_content:
            for key in ("arguments", "result", "tool_schema"):
                if key in row:
                    row[key] = self.digest(row[key])
        with (self.output / "events.jsonl").open("a", encoding="utf-8", errors="replace") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def save(self, name: str, value):
        value = self.clean(value)
        if not self.capture_content and (name == "initial.json" or name.startswith(("request-", "response-"))):
            value = self.digest(value)
        write_json(self.output / name, value)


RECALL_LINES = 120  # a recall returns this many lines unless the model asks for a window


class Context:
    """Trim whole tool exchanges; retain exact observations for explicit recall."""

    def __init__(self, initial: dict):
        self.initial = initial
        self.exchanges: list[list[dict]] = []
        self.observations: dict[str, dict] = {}
        # Identical reads were 14 % of all reading calls in one development run, and in every case
        # but one the model re-read a result that this projection had already dropped.  Keeping one line
        # per request that says what was already read, and by which observation id, lets the
        # model recall it instead of paying the call again.
        self.reads: dict[tuple, str] = {}
        self.recalled: set[str] = set()
        self.fetched: dict[str, list[str]] = {}
        self.notes: list[str] = []
        self.facts: list[dict] = []

    def note_read(self, action: str, arguments: dict, ident: str) -> None:
        # The newest id for a slice wins: re-reading the same file after an edit has the same
        # arguments at a new source_version, and a list that still offered the pre-edit id would
        # hand back stale text to a model that asked for the current file.
        self.reads[(action, json.dumps(arguments, sort_keys=True, ensure_ascii=False))] = ident

    @staticmethod
    def _recall_window(arguments: dict) -> str:
        """Which part of the stored result a recall asked for, so "(fetched)" is not read as "all".

        Numbered within the stored result and prefixed ``r``, because a read's own ``L`` numbers
        are file lines and a recall window is relative to the text that read returned.
        """
        start, count = arguments.get("start_line", 1), arguments.get("line_count", RECALL_LINES)
        return f"r{start}-{start - 1 + count}"

    @staticmethod
    def _label(action: str, arguments: str) -> str:
        """What was read, with the window when the window is what makes two reads different.

        The list used to say only "O3 read_file input/build.rs".  Six reads of build.rs with
        different start_line/line_count then looked identical, so the model could not tell which
        slice each id held and read the file again: 61 same-file re-reads in one development run, all
        after the earlier result had left the request.
        """
        parsed = json.loads(arguments)
        subject = parsed.get("path") or parsed.get("query") or parsed.get("path_query") or ""
        window = []
        if "start_line" in parsed:
            window.append(f"L{parsed['start_line']}")
        if "line_count" in parsed:
            window.append(f"+{parsed['line_count']}")
        if "byte_start" in parsed:
            window.append(f"@{parsed['byte_start']}")
        if "offset" in parsed:
            window.append(f"off{parsed['offset']}")
        return " ".join(filter(None, [f"{action} {subject}".strip(), " ".join(window)]))

    def projected(self, keys_in_context: set) -> dict:
        """What the trimmed history dropped, minus what the model has already fetched back.

        A recalled result is in the request while its own exchange survives; an earlier version marked an id
        as fetched forever, so after the recall exchange itself was evicted the note still claimed
        the text was present.  ``fetched`` therefore names only the ids whose recall result is
        still in the request, and only the window that result holds: a 120-line recall of a
        300-line observation leaves lines 121-300 unread.  The list collapses to one line per
        subject and reports how many entries it left out: it said ``already_read_total`` 28 while
        listing 16, and a model that needs a slice beyond the cutoff is not told it exists.
        """
        groups: dict[tuple[str, str], list[str]] = {}
        for (action, arguments), ident in self.reads.items():
            if (action, arguments) in keys_in_context:
                continue
            parsed = json.loads(arguments)
            subject = parsed.get("path") or parsed.get("query") or parsed.get("path_query") or ""
            label = self._label(action, arguments)
            window = label[len(f"{action} {subject}"):].strip()
            mark = ""
            if ident in self.fetched:
                mark = "(fetched " + " ".join(self.fetched[ident][-1:]) + ")"
            groups.setdefault((action, subject), []).append(f"{window or 'whole'}={ident}{mark}")
        shown = list(groups.items())[-16:]
        listed = sum(len(windows) for _, windows in shown)
        total = sum(len(windows) for windows in groups.values())
        lines = [f"{subject or action}: " + ", ".join(windows[-6:]) for (action, subject), windows in shown]
        hidden = total - listed + sum(max(0, len(windows) - 6) for _, windows in shown)
        out = {"already_read": lines, "already_read_total": total,
               "note": "Each entry is a slice you read earlier and that has left the request; "
                       "'(fetched r..)' means a recall of that slice is in this request now, holding "
                       "only those lines of the stored result. Recall a slice by id."}
        if hidden > 0:
            out["hidden_entries"] = hidden
            out["note"] += ("  Older slices are not listed; recall_observation accepts any O-number "
                            "you have seen.")
        return out

    def remember(self, action: str, result: dict, version: int):
        ident = f"O{len(self.observations) + 1}"
        value = {"observation_id": ident, "action": action, "source_version": version, "result": result}
        self.observations[ident] = value
        return value

    def recall(self, arguments: dict, version: int):
        if not set(arguments) <= {"id", "start_line", "line_count"} or "id" not in arguments:
            raise ValueError("recall takes id and optionally start_line/line_count")
        if not isinstance(arguments["id"], str):
            raise ValueError("recall requires one observation id")
        value = self.observations.get(arguments["id"])
        if value is None:
            raise ValueError("unknown observation id")
        # Validate the window before recording anything: a refused recall put no text in the
        # request, so it must not mark the id as fetched.
        start = arguments.get("start_line", 1)
        count = arguments.get("line_count", RECALL_LINES)
        if type(start) is not int or type(count) is not int or start < 1 or not 1 <= count <= 400:
            raise ValueError("start_line must be >= 1 and line_count in [1, 400]")
        self.recalled.add(arguments["id"])
        result = value["result"]
        out = {**value, "historical": value["source_version"] != version, "current_source_version": version}
        # A recall re-sends the stored text in full: median 9.5k characters in one development run, about
        # what the original read cost, which is why 143 recalls raised total reading by 8 %.  Give
        # the window instead, and say how large the whole result is so the model can ask for it.
        text = result.get("text")
        if isinstance(text, str):
            lines = text.splitlines()
            # The locator summary describes the original observation and stays under its O-number;
            # it is not repeated, and a window of a window does not need one either.
            out["result"] = {k: v for k, v in result.items() if k not in ("locator", "ranges", "context_ranges", "context_locator")}
            out["result"].update({"text": "", "result_lines": len(lines)})
            chosen = lines[start - 1:start - 1 + count]
            out["result"]["text"] = "\n".join(chosen)
            out["result"]["window"] = {"start_line": start, "line_count": len(chosen),
                                       "end_line": start - 1 + len(chosen)}
            out["result"]["window_basis"] = "lines of this stored result, not of the file"
            # total_lines (the file's) and result_lines (what this tool returned) stay distinct.
            if isinstance(result.get("locator"), dict) and result["locator"]:
                out["result"]["locator"] = ("the window's line and byte extent is in this observation's "
                                            "original entry and is not repeated in a recall")
            if start - 1 + len(chosen) < len(lines):
                out["result"]["how_to_read_more"] = (
                    f"this stored result holds {len(lines)} lines (L1-L{len(lines)} of what the tool "
                    "returned); recall again with start_line/line_count for another part")
        elif isinstance(result.get("matches"), list):
            # A search has no ``text`` to window, so an earlier version re-sent the whole result:
            # 31 search recalls in one development run carried 656k characters, 21k each, and two thirds
            # of that was per-match offsets and the scan_ranges table.  A recall of a search returns
            # a window of the matching lines and the facts a reader needs to place them; the
            # offsets stay in the original observation.
            matches = result["matches"]
            out["result"] = {k: v for k, v in result.items()
                             if k not in ("scan_ranges", "partial_scan_ranges", "matches")}
            chosen = matches[start - 1:start - 1 + count]
            out["result"]["matches"] = [
                {k: match[k] for k in ("path", "line", "text", "context") if k in match}
                for match in chosen]
            out["result"]["result_lines"] = len(matches)
            out["result"]["window"] = {"start_line": start, "line_count": len(chosen),
                                       "end_line": start - 1 + len(chosen)}
            out["result"]["window_basis"] = "matching lines of this stored search, not file lines"
            if len(chosen) < len(matches):
                out["result"]["how_to_read_more"] = (
                    f"this stored search holds {len(matches)} matching lines; recall again with "
                    "start_line/line_count for another part")
        return out

    def project(self, system: str, state: dict, limit: int, review: dict | None):
        prefix = [{"role": "system", "content": system},
                  {"role": "user", "content": json.dumps(self.initial, ensure_ascii=False)}]
        def suffix():
            # Built after the selection, so what it reports about dropped reads is in the request.
            return [{"role": "user", "content": json.dumps(
                {"controller_state": state, "actual_candidate_review": review}, ensure_ascii=False)}]
        def messages(chosen: set[int]):
            # Always in exchange order.  An earlier version inserted pinned blocks at the front and
            # then every kept block in front of them, which put a recalled exchange after later
            # ones: the model saw the recall result as the newest thing in the history and could
            # read pre-edit text as post-edit state.
            return (prefix + [message for index in sorted(chosen) for message in self.exchanges[index]]
                    + suffix())
        def size(chosen: set[int]):
            return len(json.dumps(messages(chosen), ensure_ascii=False))
        if size(set()) > limit:
            raise ValueError("initial evidence or candidate review exceeds context budget")
        # A recalled window is what the model asked to see again.  Evicting it two calls later
        # brought the same id back to the note, and the model recalled it again: in one development
        # run 143 recalls covered 82 ids, and the median gap between two recalls of one id was 4-8
        # calls.  Pins are chosen first, bounded by RECALL_PIN_SHARE of the budget so that anything
        # newer still fits; the rest of the room goes to the newest exchanges.
        chosen: set[int] = set()
        pinned = int(limit * self.RECALL_PIN_SHARE)
        for index in range(len(self.exchanges) - 1, -1, -1):
            if not self._pinned(self.exchanges[index]):
                continue
            chosen.add(index)
            if size(chosen) > pinned:
                chosen.discard(index)
                break
        for index in range(len(self.exchanges) - 1, -1, -1):
            if index in chosen:
                continue
            chosen.add(index)
            if size(chosen) > limit:
                chosen.discard(index)
                break
        if self.exchanges and not chosen:
            raise ValueError("last tool exchange exceeds context budget")
        selected = [self.exchanges[index] for index in sorted(chosen)]
        # Report the dropped reads, shrinking the note rather than evicting an exchange: the
        # list, then the count alone, then nothing.
        note = self.projected_reads(selected)
        for candidate in (note,
                          {"already_read_total": note["already_read_total"],
                           "note": "These were already read; use recall_observation."}):
            state["dropped_reads"] = candidate
            if size(chosen) <= limit:
                break
        else:
            state.pop("dropped_reads", None)
        # The journal has its own cap, but that cap is not this budget: shrink it until the whole
        # request fits, then to half, then drop it.  Measured at 5,982 characters over the limit
        # before this check existed, when the exchanges already filled the budget exactly.
        self._trim_journal()
        for share in (1.0, 0.5, 0.0):
            state["journal"] = self._journal_state(share)
            if size(chosen) <= limit:
                break
        else:
            state.pop("journal", None)
        return messages(chosen), len(self.exchanges) - len(chosen)

    def _pinned(self, block: list[dict]) -> bool:
        """A block whose every call was a successful recall: the text the model went back for.

        A batch that also read something new is not pinned; only a pure recall is, so pinning
        cannot keep unrelated evidence alive at the expense of what was read after it.
        """
        calls = 0
        for message in block:
            if message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    calls += 1
                    if call["function"]["name"] != "recall_observation":
                        return False
            elif message.get("role") == "tool":
                try:
                    payload = json.loads(message.get("content") or "{}")
                except ValueError:
                    return False
                if not isinstance(payload, dict) or "error" in payload:
                    return False
        return calls > 0
    JOURNAL_NOTES = 12       # the oldest notes go first
    JOURNAL_NOTE_CHARS = 400  # and a long one keeps its head, not its middle
    JOURNAL_FACTS = 8
    JOURNAL_CHARS = 6000      # the region's whole share of the request
    RECALL_PIN_SHARE = 0.25   # of context_chars, bounding what recalled exchanges may hold

    def note(self, text: str) -> None:
        """The model's own one-sentence account of what it believes and what this call decides.

        SYSTEM asks for this sentence because it lets the model pick up after older exchanges are
        dropped, but the sentence lives in an assistant message, which is what eviction drops:
        libevtx wrote 38 of them in one development run and only 3 were left in its last request.
        """
        text = (text or "").strip()
        if text:
            self.notes.append(text[:self.JOURNAL_NOTE_CHARS])

    def fact(self, text: str) -> dict:
        """Something the controller established, kept outside the history that gets evicted."""
        for entry in self.facts:
            if entry["fact"] == text:
                entry["version"] += 1
                return entry
        entry = {"fact": text, "version": 1}
        self.facts.append(entry)
        return entry

    def _journal_state(self, share: float = 1.0) -> dict:
        """The journal at a size share of its cap; 0.0 is empty, which is how a full request keeps its evidence."""
        if share <= 0:
            return {}
        notes = self.notes[-max(1, round(self.JOURNAL_NOTES * share)):]
        facts = self.facts[-max(0, round(self.JOURNAL_FACTS * share)):]
        return {"notes": {"your own earlier one-sentence beliefs, oldest first": notes},
                "facts": [entry for entry in facts]}

    def _trim_journal(self) -> None:
        """Bound the journal by size as well as count: a 400-character note times twelve is noise."""
        while len(json.dumps(self._journal_state(), ensure_ascii=False)) > self.JOURNAL_CHARS:
            if len(self.notes) > 1:
                self.notes.pop(0)
            elif self.facts:
                self.facts.pop(0)
            else:
                self.notes = [note[:self.JOURNAL_CHARS // 2] for note in self.notes]
                break
    def projected_reads(self, selected: list[list[dict]]) -> dict:
        """Reads whose exchange is no longer in the request, so the model knows what to recall.

        Also recomputes which recalled ids are still present: a recall result leaves the request
        when its own exchange does, and the note must stop claiming it is here.  The id to look
        for is the one the recall call asked for, not the recall's own O-number: engine.py stores
        a recall as a new observation whose payload nests the recalled one, so reading
        ``observation_id`` off the tool message finds the recall itself and would never match.
        """
        present = set()
        fetched: dict[str, list[str]] = {}
        for block in selected:
            errors = set()
            for message in block:
                if message.get("role") != "tool":
                    continue
                try:
                    if "error" in json.loads(message.get("content") or "{}"):
                        errors.add(message.get("tool_call_id"))
                except ValueError:
                    continue
            for message in block:
                if message.get("role") != "assistant":
                    continue
                for call in message.get("tool_calls") or []:
                    name, arguments = call["function"]["name"], call["function"]["arguments"]
                    try:
                        parsed = json.loads(arguments)
                    except ValueError:
                        continue
                    present.add((name, json.dumps(parsed, sort_keys=True, ensure_ascii=False)))
                    # A refused recall (unknown id, bad window) put no text in the request.
                    if (name == "recall_observation" and isinstance(parsed.get("id"), str)
                            and call.get("id") not in errors):
                        fetched.setdefault(parsed["id"], []).append(self._recall_window(parsed))
        self.fetched = {ident: windows for ident, windows in fetched.items() if ident in self.recalled}
        return self.projected(present)
