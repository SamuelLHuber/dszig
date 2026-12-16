#!/usr/bin/env python3
"""Offline executable evidence for the evaluation data documentation."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_evaluation_data"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_evaluation_data failed")
        return 1
    required = [
        "example: question='This is a question?' answer='This is an answer.'",
        "trainset: examples=2 first_report='LONG REPORT 1'",
        "with-inputs: inputs=1 first_input='article' labels=1",
        "summary: example=ok trainset=ok with-inputs=ok",
    ]
    if negative:
        required[0] = "example: question='intentionally wrong'"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: evaluation-data evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: evaluation-data examples matched Example construction, trainsets, and input/label marking")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
