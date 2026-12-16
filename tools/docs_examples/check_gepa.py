#!/usr/bin/env python3
"""Offline executable evidence for GEPA_Advanced documentation rows."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_gepa"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_gepa failed")
        return 1
    required = [
        "gepa-advanced: candidates=2 proposer=custom max_chars=2000 selector=custom",
        "gepa-select-all: candidates=2",
        "summary: custom-proposer=ok max-chars=ok skills=ok custom-selector=ok select-all=ok",
    ]
    if negative:
        required[0] = "gepa-advanced: candidates=intentionally wrong"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: gepa evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: gepa examples matched custom proposers, max_chars, skills, and component selection")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
