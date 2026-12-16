#!/usr/bin/env python3
"""Offline executable evidence for the multihop search tutorial."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_multihop"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_multihop failed")
        return 1
    required = [
        "hop-module: answer='Paris'",
        "evaluate: baseline=80.0%",
        "compile: bootstrapped=4 optimized=80.0%",
        "save: bytes=",
        "summary: hop-module=ok evaluate=ok compile=ok save=ok",
    ]
    if negative:
        required[0] = "hop-module: answer='intentionally wrong'"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: multihop evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: multihop examples matched composed module, recall metric, evaluation, compile, and saving")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
