#!/usr/bin/env python3
"""Offline executable evidence for installation/LM configuration docs."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_installation"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_installation failed")
        return 1
    required = [
        "direct-lm: 1 completion(s), first=The capital of France is Paris.",
        "explicit-config: temperature=0.0, max_tokens=128, answer=The capital of France is Paris.",
        "summary: direct-lm=ok explicit-config=ok generation-options=ok",
    ]
    if negative:
        required[0] = "direct-lm: intentionally wrong"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: installation evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: installation docs examples matched direct LM and explicit configuration behavior")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
