#!/usr/bin/env python3
"""Offline executable evidence for the audio tutorial."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_audio"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_audio failed")
        return 1
    required = [
        "audio-input: format='wav'",
        "spoken-qa: answer='Paris'",
        "evaluate: baseline=100.0%",
        "summary: audio-input=ok spoken-qa=ok evaluate=ok",
    ]
    if negative:
        required[0] = "audio-input: format='intentionally wrong'"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: audio evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: audio examples matched Audio construction, audio-input signatures, and evaluation")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
