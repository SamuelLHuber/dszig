#!/usr/bin/env python3
"""Offline executable evidence for the DSPy cheatsheet documentation."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_cheatsheet"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_cheatsheet failed")
        return 1
    required = [
        "fresh-outputs: answer='2'",
        "signature: answer='Blue'",
        "chain-of-thought: answer='Blue'",
        "react: answer='Blue'",
        "custom-metric: parse_integer_answer('42...')=42 'no digits'=false",
        "evaluate: score=100.0%",
        "labeled-few-shot: answer='Blue' demos=1",
        "save-load: bytes=",
        "refine: answer='Blue'",
        "best-of-n: answer='Blue'",
        "bootstrap-few-shot: bootstrapped=1 errors=0",
        "bootstrap-teacher-settings: bootstrapped=1",
        "bootstrap-explicit-teacher: bootstrapped=1",
        "bootstrap-random-search: candidates=5 best_score=100.0",
        "copro: candidates=2 best_score=100.0",
        "bootstrap-optuna: trials=2 demos=1",
        "simba: scores=2",
        "ensemble: answer='Blue'",
        "parallel: completed=2/2",
        "summary: fresh-outputs=ok signature=ok chain-of-thought=ok react=ok custom-metric=ok evaluate=ok labeled-few-shot=ok save-load=ok refine=ok best-of-n=ok",
    ]
    if negative:
        required[0] = "fresh-outputs: answer='intentionally wrong'"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: cheatsheet evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: cheatsheet examples matched signatures, modules, metrics, evaluation, few-shot compile, save/load, and reward wrappers")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
