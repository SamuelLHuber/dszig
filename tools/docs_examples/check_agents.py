#!/usr/bin/env python3
"""Offline executable evidence for the agents tutorial."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_agents"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_agents failed")
        return 1
    required = [
        "react-agent: titles=2 first='David Gregory (physician)'",
        "evaluate: recall=100.0%",
        "save: bytes=",
        "summary: react-agent=ok recall-metric=ok evaluate=ok save=ok",
    ]
    if negative:
        required[0] = "react-agent: titles=intentionally wrong"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: agents evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: agents examples matched ReAct with list output, recall metric, evaluation, and saving")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
