# XISA-Agent

The agent in the Build-Bench submission layout: `agent.yaml` (name, version, runtime profile and the
entrypoint `python -m src.main`), `requirements.lock` (httpx and its dependencies, pinned) and `src/`
(Python 3.11). The [top-level README](../README.md) shows how to run it and maps the paper to the
code.

## Method disclosure

- Base model: the organizer-hosted model behind the injected `BB_MODEL_*` settings (GPT-6.1-Sol in
  the official evaluation), used unchanged. Development used deepseek-v4.1-flash on the public
  development cases. No fine-tuning, external datasets, knowledge bases or retrieval.
- Prompting: one system prompt with the repair and competition rules, the controller's state in
  each request, and native function tools.
- Services contacted during a run: only the model endpoint.
- Nondeterminism: model sampling and endpoint latency. The controller is deterministic given the
  model's outputs and the time left.
- No case answers, lookup tables or precomputed repairs are embedded.

## Interface

- Input: the workspace at `BB_WORKSPACE` (default `/workspace`). Model access uses only
  `BB_MODEL_BASE_URL`, `BB_MODEL_NAME` and `BB_MODEL_TOKEN_FILE`; no endpoint, key or proxy is
  packaged.
- Requests: Chat Completions with native function tools, one tool call per response
  (`parallel_tool_calls=false`) and no sampling or provider options. The client ignores proxy
  settings, follows no redirects and does not retry.
- Budget: at most 64 model calls and 1,140 seconds per case.
- Output: the repair is the final state of `work/repo/`. In a Debian 3.0 (quilt) package, upstream
  edits are recorded as a new patch, `debian/patches/buildbench-repair.patch`, at the end of the
  series, and an archive input is rebuilt and read back. An RPM repair goes through the spec.
- Records in `output/`: `agent-result.json` (diagnosis, finish account, every check result, usage),
  `events.jsonl` (each step, with hashes and sizes but no request contents) and `candidate.diff`.

## Rules the controller enforces

Edits are exact text replacements against the current version of a file. The controller refuses an
edit that changes the package name or version, makes a test ignored, skipped, non-fatal or removed,
stops building a binary package for the target architecture, or edits an existing quilt patch.

## Source layout

- `main.py` the entrypoint; `engine.py` the loop; `policy.py` prompts and the edit and finish rules;
  `model.py` the Chat Completions client; `runtime.py` budget, context and records.
- `environment.py` the target environment; `digest.py` the failure digest and divergence cues;
  `diagnosis.py` the `diagnose` tool; `debsrc.py` Debian source unpacking, quilt recording and
  rebuild.
- `tools/` confined paths, the log index, bounded reads and search, versioned edits, and a read-only
  view of an RPM spec's source archives.
- `checks/` the finish closure, the probes, packaging and target-contract gates, test integrity,
  symbols and RPM patch replay.
- `contrast/` the calibrated predicate (the code calls it an oracle); `targetview/` the target
  compiler's view of edited sources.
