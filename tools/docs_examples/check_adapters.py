#!/usr/bin/env python3
"""Offline executable evidence for the adapters documentation."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_adapters"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_adapters failed")
        return 1
    required = [
        "adapter-format: messages=4 demo=true question=true",
        "system-message: role=system fields=true/true",
        "summary: adapter-format=ok system-message=ok",
    ]
    if negative:
        required[0] = "adapter-format: messages=intentionally wrong"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: adapters evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: adapters examples matched prompt formatting and system-message construction")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
