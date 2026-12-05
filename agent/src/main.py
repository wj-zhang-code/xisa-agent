"""Managed Python entrypoint for the official-model repair agent."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from .engine import run
from .model import ModelError, OfficialModel
from .runtime import Config, write_json


def main():
    started = time.monotonic()
    workspace = Path(os.environ.get("BB_WORKSPACE", "/workspace"))
    output = workspace / "output"
    try:
        output.mkdir(parents=True, exist_ok=True)
        if any((output / name).exists() for name in ("agent-result.json", "events.jsonl")):
            raise ValueError("existing_run")
        model = OfficialModel.from_environment()
        task = workspace / "input/task.json"
        if task.is_file() and task.stat().st_size > 131072:
            raise ValueError("task_metadata_too_large")
        metadata = json.loads(task.read_text(encoding="utf-8")) if task.is_file() else {}
        # Switches for ablations and for recording requests; unset, they give the evaluated configuration.
        config = Config(capture_content=os.environ.get("BB_RESEARCH_CAPTURE_CONTENT") == "1",
                        obligation_check=os.environ.get("BB_RESEARCH_OBLIGATION_CHECK", "1") == "1",
                        oracle_check=os.environ.get("BB_RESEARCH_ORACLE_CHECK", "1") == "1",
                        target_view=os.environ.get("BB_RESEARCH_TARGET_VIEW", "1") == "1")
        result = run(workspace, model, config, metadata=metadata, started=started)
        public = {"status": result["status"], "run_outcome": result["run_outcome"],
                  "agent_version": result["agent_version"], "modified_paths": result["modified_paths"],
                  "model_calls": result["model_calls"], "successful_responses": result["successful_responses"],
                  "elapsed_seconds": result["elapsed_seconds"]}
        if "diagnostic" in result:
            public["diagnostic"] = result["diagnostic"]
        print(model.redact(json.dumps(public)), flush=True)
        return 0 if result["status"] == "completed" else 2
    except Exception as error:
        # Never emit raw exception text, token paths, HTTP bodies or request content.
        diagnostic = error.diagnostic() if isinstance(error, ModelError) else {
            "stage": "runtime", "code": type(error).__name__}
        result = {"schema_version": "0.1", "status": "failed", "diagnostic": diagnostic}
        if output.is_dir() and not (output / "agent-result.json").exists():
            try:
                write_json(output / "agent-result.json", result)
            except OSError:
                pass
        print(json.dumps(result), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
