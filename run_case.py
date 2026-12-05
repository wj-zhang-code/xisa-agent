#!/usr/bin/env python3
"""Run XISA-Agent on one Build-Bench Case, in the workspace layout the hosted runner uses.

The workspace follows the official Starter Kit runner (runner/run-agent-case.sh):

    workspace/input/task.json           schema_version, case_id, worktree, initial_build_log
    workspace/input/initial-build.log   the target build's failure log
    workspace/work/repo/                the whole Case: manifest.json, config/, input/, and
                                        dependencies/ if the Case directory has it
    workspace/output/                   written by the Agent: agent-result.json, events.jsonl,
                                        candidate.diff

Model access uses the three settings the platform injects: BB_MODEL_BASE_URL, BB_MODEL_NAME and
BB_MODEL_TOKEN_FILE. They are taken from the environment or from the command line. Any
OpenAI-compatible Chat Completions endpoint with function tools can serve. The runner passes the
token file's path to the Agent and never reads the file itself.

Differences from the hosted runner: the Agent runs as a host process with network access, since
the model endpoint must be reachable, and nothing here builds the package. See README.md for how
to check a candidate with the organizers' local validator.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", type=Path,
                        help="Case directory with manifest.json and input/ (and usually config/)")
    parser.add_argument("--log", type=Path, help="initial failure log of the unchanged Case")
    parser.add_argument("--output", type=Path, help="new run directory (must not exist)")
    parser.add_argument("--agent", type=Path, default=HERE / "agent", help="Agent directory (default: ./agent)")
    parser.add_argument("--input-form", choices=("archive", "unpacked"), default="archive",
                        help="archive: input/ as in the Case (.dsc and archives), as the Starter Kit runner "
                             "copies it; unpacked: a Debian source package unpacked like dpkg-source -x")
    parser.add_argument("--base-url", default=os.environ.get("BB_MODEL_BASE_URL"),
                        help="Chat Completions base URL ending in /v1 (default: $BB_MODEL_BASE_URL)")
    parser.add_argument("--model", default=os.environ.get("BB_MODEL_NAME"),
                        help="model name as the endpoint serves it (default: $BB_MODEL_NAME)")
    parser.add_argument("--token-file", type=Path,
                        default=Path(os.environ["BB_MODEL_TOKEN_FILE"]) if os.environ.get("BB_MODEL_TOKEN_FILE") else None,
                        help="file holding the API key (default: $BB_MODEL_TOKEN_FILE)")
    parser.add_argument("--python", default=sys.executable,
                        help="Python 3.11 with agent/requirements.lock installed (default: this interpreter)")
    parser.add_argument("--timeout", type=int, default=1260,
                        help="wall-clock limit for the Agent process in seconds (the Agent stops itself at 1140)")
    parser.add_argument("--capture-content", action="store_true",
                        help="also record every model request and response in workspace/output")
    parser.add_argument("--check-model", action="store_true",
                        help="send one small request through the Agent's own client and exit")
    args = parser.parse_args()
    missing = [name for name, value in (("--base-url", args.base_url), ("--model", args.model),
                                        ("--token-file", args.token_file)) if not value]
    if missing:
        parser.error("model settings missing: " + ", ".join(missing))
    if not args.token_file.is_file():
        parser.error("token file not found")
    if not (args.agent / "src/main.py").is_file():
        parser.error("not an Agent directory: " + str(args.agent))
    if not args.check_model:
        if args.case is None or not (args.case / "manifest.json").is_file() or not (args.case / "input").is_dir():
            parser.error("--case must name a Case directory with manifest.json and input/")
        if args.log is None or not args.log.is_file():
            parser.error("--log must name the initial failure log")
        if args.output is None:
            parser.error("--output is required for a run")
        if args.output.exists():
            parser.error("output exists; choose a new directory")
    return args


def model_env(args: argparse.Namespace) -> dict:
    return {"BB_MODEL_BASE_URL": args.base_url, "BB_MODEL_NAME": args.model,
            "BB_MODEL_TOKEN_FILE": str(args.token_file.resolve())}


def check_model(args: argparse.Namespace) -> int:
    """One request with a single function tool, sent with the same client and parameters as a run."""
    sys.path.insert(0, str(args.agent.resolve()))
    from src.model import ModelError, OfficialModel
    tool = {"type": "function", "function": {
        "name": "finish", "description": "Report the answer.",
        "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}}
    messages = [{"role": "system", "content": "Call the finish tool with answer OK."},
                {"role": "user", "content": "Call finish now."}]
    try:
        model = OfficialModel.from_environment(model_env(args))
        reply = model.complete(messages, [tool], deadline=time.monotonic() + 120)
    except ModelError as error:
        print(json.dumps({"model_check": "failed", **error.diagnostic()}))
        return 1
    calls = [call["function"]["name"] for call in reply["message"].get("tool_calls") or []]
    print(json.dumps({"model_check": "ok" if calls == ["finish"] else "no_tool_call",
                      "response_model": reply["response_model"], "finish_reason": reply["finish_reason"],
                      "tool_calls": calls, "usage": reply["usage"], "seconds": reply["elapsed_seconds"]}))
    return 0 if calls == ["finish"] else 1


def unpack_debian(case_input: Path, target: Path, agent: Path) -> str:
    """Unpack a Debian source package with the Agent's own extractor, as dpkg-source -x does."""
    sys.path.insert(0, str(agent))
    from src import debsrc
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "input"
        shutil.copytree(case_input, work)
        unpacked = debsrc.unpack(work, Path(tmp) / "scratch")
        shutil.copytree(unpacked["tree"], target, symlinks=True)
    series = target / "debian/patches/series"
    if unpacked["format"] == "3.0 (quilt)" and series.is_file():
        names = [line.split("#", 1)[0].split()[0] for line in series.read_text().splitlines()
                 if line.split("#", 1)[0].strip()]
        if names:
            # dpkg-source -x records the applied series here; the Agent reads it to find its own patch.
            (target / ".pc").mkdir()
            (target / ".pc/applied-patches").write_text("".join(name + "\n" for name in names))
    return unpacked["format"]


def prepare(args: argparse.Namespace, workspace: Path) -> dict:
    manifest = json.loads((args.case / "manifest.json").read_text())
    for part in ("input", "work/repo", "output"):
        (workspace / part).mkdir(parents=True)
    shutil.copy2(args.log, workspace / "input/initial-build.log")
    task = {"schema_version": "0.1", "case_id": manifest["case_id"], "worktree": "/workspace/work/repo",
            "initial_build_log": "/workspace/input/initial-build.log"}
    (workspace / "input/task.json").write_text(json.dumps(task, indent=2) + "\n")
    repo = workspace / "work/repo"
    for item in sorted(args.case.iterdir()):
        if item.name == "input" and args.input_form == "unpacked":
            continue
        (shutil.copytree(item, repo / item.name, symlinks=True) if item.is_dir() else shutil.copy2(item, repo / item.name))
    layout = {"input_form": args.input_form}
    if args.input_form == "unpacked":
        if manifest.get("package_type") != "deb":
            raise SystemExit("--input-form unpacked applies to Debian Cases only")
        layout["source_format"] = unpack_debian(args.case / "input", repo / "input", args.agent.resolve())
    return {"case_id": manifest["case_id"], "target_arch": manifest.get("build", {}).get("architecture"), **layout}


def run(args: argparse.Namespace) -> int:
    out = args.output.resolve()
    out.mkdir(parents=True)
    workspace = out / "workspace"
    case = prepare(args, workspace)
    agent = args.agent.resolve()
    home = Path(tempfile.mkdtemp(prefix="xisa-home-"))
    # As in the official runner: PYTHONPATH and working directory are the Agent directory.
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONNOUSERSITE": "1", "PYTHONPATH": str(agent), "BB_WORKSPACE": str(workspace), **model_env(args)}
    # Ablation switches (see README.md) pass through when set; unset, the evaluated configuration runs.
    for name in ("BB_RESEARCH_ORACLE_CHECK", "BB_RESEARCH_OBLIGATION_CHECK", "BB_RESEARCH_TARGET_VIEW"):
        if name in os.environ:
            env[name] = os.environ[name]
    if args.capture_content:
        env["BB_RESEARCH_CAPTURE_CONTENT"] = "1"
    print(f"running Agent on {case['case_id']} ({case['input_form']} input); this takes up to 20 minutes",
          flush=True)
    started = time.monotonic()
    with (out / "agent.log").open("w") as log:
        try:
            code = subprocess.run([args.python, "-m", "src.main"], cwd=agent, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=args.timeout).returncode
        except subprocess.TimeoutExpired:
            code = None
        finally:
            shutil.rmtree(home, ignore_errors=True)
    # The Agent's scratch extraction of an archive input; reproducible from the input itself.
    shutil.rmtree(workspace / "work/.bb-src", ignore_errors=True)
    result_path = workspace / "output/agent-result.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    summary = {"case": case, "model": args.model,
               "exit_code": code, "timed_out": code is None, "wall_seconds": round(time.monotonic() - started, 1),
               **{key: result.get(key) for key in ("agent_version", "status", "run_outcome", "delivery",
                                                   "modified_paths", "model_calls", "usage", "diagnostic")
                  if key in result}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if result.get("delivery") == "candidate_ready":
        print(f"candidate: {workspace / 'output/candidate.diff'}; repaired Case: {workspace / 'work/repo'}")
    return 0 if code == 0 else 1


def main() -> int:
    args = parse_args()
    return check_model(args) if args.check_model else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
