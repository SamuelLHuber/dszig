#!/usr/bin/env python3
"""Offline executable evidence for the evaluation metrics documentation."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_metrics"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_metrics failed")
        return 1
    required = [
        "custom-metric: correct=2/2",
        "evaluate: score=100.0%",
        "llm-judged-metric: score=100.0%",
        "summary: custom-metric=ok evaluate=ok llm-judged-metric=ok",
    ]
    if negative:
        required[0] = "custom-metric: correct=intentionally wrong"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: metrics evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: metrics examples matched custom metrics, Evaluate, and LLM-judged metric scoring")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
