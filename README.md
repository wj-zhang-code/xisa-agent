# XISA-Agent

XISA-Agent repairs a Debian or RPM package whose build fails on one instruction-set architecture
(x86_64, aarch64 or riscv64) after succeeding on another. It works without building the package: a
deterministic controller decides what the source, the failure log and the case metadata can settle,
and one LLM diagnoses and edits.

This repository is the artifact of the team report *XISA-Agent: A Build-Free Agent for Cross-ISA
Package Repair* (ICSE 2027 Build-Bench competition).

| Path | Content |
|---|---|
| `agent/` | XISA-Agent 1.0.0, in the Build-Bench submission layout ([agent/README.md](agent/README.md)) |
| `run_case.py` | runs the agent on one case, in the hosted runner's workspace layout |
| `examples/libunwind/` | a public development case and the records of one run |

## Quick start

You need Python 3.11 and an OpenAI-compatible Chat Completions endpoint that supports function
tools. The agent needs no compiler, package tools or other network access. Its client connects to
the endpoint directly and ignores proxy settings.

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r agent/requirements.lock

export BB_MODEL_BASE_URL=https://<endpoint>/v1
export BB_MODEL_NAME=<model>
export BB_MODEL_TOKEN_FILE=$PWD/model-token.txt   # a file holding the API key

python run_case.py --check-model                  # one small request to test the endpoint
python run_case.py --case examples/libunwind/case --log examples/libunwind/initial-build.log \
  --output runs/libunwind
```

A run makes at most 64 model calls and stops itself after 1,140 seconds; the recorded example run
took 30 calls, 1,197,626 tokens and 269 seconds. The run directory holds:

| Path | Content |
|---|---|
| `summary.json` | outcome, modified paths, model calls and token usage |
| `workspace/output/agent-result.json` | diagnosis, finish account and every check result |
| `workspace/output/candidate.diff` | the delivered change as a diff |
| `workspace/work/repo/` | the repaired case; the platform derives its patch from this tree |

`python run_case.py --help` lists the other options, among them `--capture-content`, which also
records every model request and response.

## Example: libunwind on aarch64

`examples/libunwind/` is the public development case
`launchpad-plucky-amd64-arm64-libunwind-f18b55e03a91`. libunwind 1.8.1 (Ubuntu plucky) builds on
x86_64, but on aarch64 its test programs fail to link:

```text
/bin/ld: .libs/Lperf-simple: hidden symbol `__aarch64_cas8_acq_rel' in /usr/lib/gcc/aarch64-linux-gnu/14/libgcc.a(cas_8_4.o) is referenced by DSO
```

`case/` is the case as published in Build-Bench Development Cases v0.1, without the 316 MB of frozen
dependency packages (the agent reads only the dependency lock). `initial-build.log` is the official
validator's log of the unchanged case, with its local case path replaced by `/case`. `SHA256SUMS`
covers both.

`sample-run/` holds the records of a run with gpt-6.1-sol on 2026-12-04. The agent delivered one
edit to `debian/rules`:

```diff
+ifeq ($(DEB_HOST_ARCH), arm64)
+  export DEB_CFLAGS_MAINT_APPEND = -mno-outline-atomics
+endif
```

The organizers' local validator built the repaired package for arm64, produced the expected
`libunwind-dev_1.8.1-0.1_arm64.deb` and passed artifact validation. Model sampling makes runs
differ, so a new run may take another path.

## Checking a repair

The platform scores a repair by building it for the target architecture. For the 10 development
cases in the organizers' "Build-Bench Local Development Environments" bundle, libunwind among them,
the same build runs locally on Linux with Docker (see the bundle's README). The agent leaves the
rebuilt source package in `workspace/work/repo/input/`, which the validator takes as is:

```bash
ID=launchpad-plucky-amd64-arm64-libunwind-f18b55e03a91
cp -a <bundle>/cases/$ID repaired
rm -rf repaired/input && cp -a runs/libunwind/workspace/work/repo/input repaired/input
bash <bundle>/run.sh --case $ID --input "$PWD/repaired" --output "$PWD/results/libunwind"
```

## Paper to code

| Paper, Section II | Code in `agent/src/` |
|---|---|
| A. Intake | `environment.py`, `digest.py`, `debsrc.py` |
| B. Diagnosis | `diagnosis.py` (tool `diagnose`) |
| C. Checks | `checks/packaging.py`, `checks/contract.py`, `checks/delivery.py`, `policy.py`; the quilt rule in `engine.py` |
| D. The Calibrated Predicate | `contrast/` (tool `calibrate_oracle`; the code calls the predicate an oracle) |
| E. Probes | `checks/obligations.py`; the target view in `targetview/`; RPM patch replay in `checks/rpm_patches.py` |
| F. Finish and Delivery | `checks/closure.py`, `engine.py`, `debsrc.py` |
| Loop, budget and records | `engine.py`, `runtime.py`, `model.py`, `tools/` |

For ablations, single mechanisms can be switched off, and `run_case.py` passes these settings
through: `BB_RESEARCH_ORACLE_CHECK=0` (calibrated predicate), `BB_RESEARCH_OBLIGATION_CHECK=0`
(frontier, later-step, consistency and test-exclusion findings) and `BB_RESEARCH_TARGET_VIEW=0`
(target view).

## License

MIT (see `LICENSE`). The package files in `examples/libunwind/case/` keep their own licenses (see
`debian/copyright` in the source package).
