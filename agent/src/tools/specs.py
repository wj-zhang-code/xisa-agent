"""Tool schemas and strict argument checking."""
from __future__ import annotations

from copy import deepcopy

from .common import MAX_LOG_SCAN, MAX_READ_FILE_BYTES, MAX_TEXT_CHARS, _schema

_S = {"type": "string"}
_I = {"type": "integer"}
TOOL_SPECS = {
    "read_log": _schema("Read bounded log windows. Literal query centers its first matching line at or after start_line. Log scan is limited to first 64 MiB; no-match may be incomplete.",
                        {"query": _S, "start_line": _I, "line_count": _I, "char_start": _I, "max_chars": _I}),
    "list_files": _schema("List ordinary files, with substring filter and offset pagination; at most 20,000 files/directories examined. Symlinks, .git and .pc are excluded.",
                         {"query": _S, "offset": _I, "limit": _I}),
    "read_file": _schema("Read UTF-8 source text with line/column pagination, max file size 2 MiB. Binary/archive files cannot be read.",
                        {"path": _S, "start_line": _I, "line_count": _I, "char_start": _I, "max_chars": _I}, ("path",)),
    "search_source": _schema("Literal case-sensitive UTF-8 source search, with path substring filter and match pagination. File/tree/64 MiB scan limits are reported.",
                            {"query": _S, "path_query": _S, "offset": _I, "limit": _I}, ("query",)),
    "apply_edits": _schema("Apply small text replacements transactionally after validating all. Each old string must occur exactly once in the evolving file. To create a new UTF-8 text file (for example a source file the target architecture needs), give its path, an empty old and the whole content as new; at most 8 new files per run, and revert_last removes them again. No archives, binaries, symlinks, .git/.pc or path traversal. Files must end with a newline.",
                          {"source_version": _I, "edits": {"type": "array", "items": {"type": "object", "properties": {"path": _S, "old": _S, "new": _S}, "required": ["path", "old", "new"], "additionalProperties": False}}}, ("source_version", "edits")),
    "show_diff": _schema("Show actual changes caused by these tools against the original text, up to 32,000 characters.", {}),
    "revert_last": _schema("Undo the last successful edit batch once; rejects stale version or files changed since that batch.", {"source_version": _I}, ("source_version",)),
    "validate": _schema("Check edited text/hash consistency only. Build/program/test execution is unavailable; this does not verify repair success.", {}),
}
ANCHOR_NAMES = ("first", "last", "tail", "first_signal:0", "first_signal:1", "first_signal:2",
                "last_signal:0", "last_signal:1", "last_signal:2")
TOOL_SPECS.update({
    "read_log": _schema(
        "Read log evidence using line/character pagination or a stable byte anchor. "
        "Copy an exact anchor from available_anchor_names; do not append another index. "
        "Choose byte_start or anchor, not both. Without these, start_line is used. "
        "A literal query scans "
        "at most scan_bytes from byte_start/anchor/start_line; next_scan_byte overlaps "
        "query boundaries. scan_bytes must cover the UTF-8 query byte length. "
        "before_lines is at most 10. Full-file sparse index supplies actual line numbers. "
        "No-match describes only the reported interval, never the entire log by default.",
        {"query": _S, "start_line": _I, "line_count": _I, "char_start": _I,
         "max_chars": _I, "byte_start": _I, "scan_bytes": _I, "anchor": _S,
         "before_lines": _I}),
    "read_file": _schema(
        "Read ordinary UTF-8 source with line/character or byte pagination. "
        "Files above 2 MiB remain readable; max_file_bytes protects full-file hash/validation "
        "(default 16 MiB, at most 256 MiB). Editing still has a 2 MiB limit. "
        "Archives, binary data, symlinks and metadata paths are rejected.",
        {"path": _S, "start_line": _I, "line_count": _I, "char_start": _I,
         "max_chars": _I, "byte_start": _I, "max_file_bytes": _I}, ("path",)),
    "search_source": _schema(
        "Literal UTF-8 search with bounded context and explicit file/byte scan scope. "
        "Use path for one exact file, byte_start/scan_bytes for segmented scans; "
        "a nonzero byte_start requires an exact path. scan_bytes must cover the UTF-8 query byte length. "
        "path_query for a bounded tree search, and offset for matching-line pagination. "
        "Oversize/binary files and unscanned ranges are reported. No-match is scoped.",
        {"query": _S, "path_query": _S, "path": _S, "offset": _I, "limit": _I,
         "byte_start": _I, "scan_bytes": _I, "max_file_bytes": _I,
         "context_lines": _I}, ("query",)),
})


# Each property gets its own object: the original generic type dictionaries are
# shared, so updating them in place would contaminate unrelated parameters.
_INT_BOUNDS = {"start_line": (1, None), "line_count": (1, 400), "char_start": (0, None),
               "max_chars": (64, MAX_TEXT_CHARS), "byte_start": (0, None),
               "scan_bytes": (1, MAX_LOG_SCAN), "before_lines": (0, 10),
               "context_lines": (0, 8), "max_file_bytes": (1, MAX_READ_FILE_BYTES),
               "offset": (0, None), "source_version": (0, None)}
# A caller that reuses another tool's parameter name gets the right one instead of a dead end:
# an earlier version rejected list_files{"path_query": "tests"} with "unknown=['path_query']" four
# times, and read_file{"limit": 40} was refused the same way in libmceliece.
_ALIASES = {"list_files": {"path_query": "query", "path": "query"}, "read_log": {"limit": "line_count"},
            "read_file": {"limit": "line_count"}}
for _action, _spec in TOOL_SPECS.items():
    _properties = _spec["parameters"]["properties"]
    for _name, _property in list(_properties.items()):
        _declared = deepcopy(_property)
        if _name in _INT_BOUNDS:
            _minimum, _maximum = _INT_BOUNDS[_name]
            _declared["minimum"] = _minimum
            if _maximum is not None:
                _declared["maximum"] = _maximum
        elif _name == "limit":
            _declared.update({"minimum": 1, "maximum": 100 if _action == "list_files" else 50})
        elif _name == "query" and _action in ("read_log", "search_source"):
            _declared.update({"minLength": 1, "maxLength": 2048})
        elif _name == "path":
            _declared.update({"minLength": 1, "maxLength": 4096})
        elif _name == "anchor":
            _declared["enum"] = list(ANCHOR_NAMES)
        elif _name == "edits":
            _declared.update({"minItems": 1, "maxItems": 32})
            _edit_properties = _declared["items"]["properties"]
            _edit_properties["path"] = {"type": "string", "minLength": 1, "maxLength": 4096}
            _edit_properties["old"] = {"type": "string"}
        _properties[_name] = _declared


def normalized_arguments(action: str, args: dict) -> dict:
    """The arguments after a tolerated alias is mapped to the declared name."""
    if not isinstance(args, dict):
        return args
    aliases = _ALIASES.get(action, {})
    return {aliases.get(name, name) if aliases.get(name, name) not in args else name: value
            for name, value in args.items()}


def clamped_arguments(action: str, args: dict) -> tuple[dict, dict]:
    """Out-of-range integer arguments moved to the nearest bound, and what was moved.

    A refused call costs a whole model call, and the hosted model makes one tool call per model
    call.  Across four development versions the refusals were all of this kind and none was a
    mistake the model meant: context_lines 10 for a maximum of 8, list_files limit 200 for 100;
    earlier, line_count 262 when its limit was 200 (it is now 400).  Only declared integer bounds
    move; a wrong type, an unknown name, a path or an edit is still refused.
    """
    if not isinstance(args, dict) or action not in TOOL_SPECS:
        return args, {}
    properties = TOOL_SPECS[action]["parameters"]["properties"]
    out, moved = dict(args), {}
    for key, value in args.items():
        declared = properties.get(key)
        # source_version is an identity, not a size: a wrong one must stay a stale-version refusal.
        if (key == "source_version" or not declared or declared.get("type") != "integer"
                or type(value) is not int):
            continue
        low, high = declared.get("minimum"), declared.get("maximum")
        bounded = max(low, value) if low is not None else value
        bounded = min(high, bounded) if high is not None else bounded
        if bounded != value:
            out[key] = bounded
            moved[key] = {"requested": value, "used": bounded}
    return out, moved


def _check_args(action: str, args: dict) -> None:
    """Validate arguments; raises ValueError naming every unknown and missing field.

    Callers that need the validated dict (the handlers) pass it through
    :func:`normalized_arguments` first, which applies the same alias mapping.
    """
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    args = normalized_arguments(action, args)
    spec = TOOL_SPECS[action]["parameters"]
    extra = set(args) - set(spec["properties"])
    missing = set(spec["required"]) - set(args)
    if extra or missing:
        accepted = sorted(spec["properties"])
        raise ValueError(f"invalid arguments: unknown={sorted(extra)}, missing={sorted(missing)}; "
                         f"{action} accepts {accepted}")
    for key, value in args.items():
        declared = spec["properties"][key]
        kind = declared["type"]
        if ((kind == "string" and not isinstance(value, str)) or
                (kind == "integer" and type(value) is not int) or
                (kind == "array" and not isinstance(value, list))):
            raise ValueError(f"{key} must have type {kind}")
        if kind == "integer":
            low, high = declared.get("minimum"), declared.get("maximum")
            if (low is not None and value < low) or (high is not None and value > high):
                raise ValueError(f"{key} must be an integer in [{low}, {high if high is not None else 'unbounded'}]")
        if kind == "string":
            if len(value) < declared.get("minLength", 0) or len(value) > declared.get("maxLength", len(value)):
                raise ValueError(f"{key} must contain {declared.get('minLength', 0)} to {declared.get('maxLength', 'unbounded')} characters")
            if "enum" in declared and value not in declared["enum"]:
                raise ValueError(f"{key} must be one of {declared['enum']!r}; copy an exact listed value")
        if kind == "array" and (len(value) < declared.get("minItems", 0) or len(value) > declared.get("maxItems", len(value))):
            raise ValueError(f"{key} must contain {declared.get('minItems', 0)} to {declared.get('maxItems', 'unbounded')} items")
