#!/usr/bin/env python3
"""Offline executable evidence for the language-models programming docs."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_language_models"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_language_models failed")
        return 1
    required = [
        "direct-call: 'This is a test!'",
        "history: calls=3 keys=messages,options,tools,decision messages_len=1",
        "module-answer: 'The castle David Gregory inherited has 7 floors.'",
        "multi-lm: GPT-4o-mini='Cannot be determined with the information provided.' GPT-3.5-turbo='The castle David Gregory inherited has 7 floors.'",
        "generation-config: temperature=0.9 max_tokens=3000",
        "rollout: recorded=true temperature=1",
        "module-config: answer='53' temperature=1",
        "lm-error: kind=rate_limit",
        "lm-error-context: kind=context_window_exceeded",
        "summary: direct-call=ok history=ok module=ok multi-lm=ok generation-config=ok rollout=ok module-config=ok lm-error=ok",
    ]
    if negative:
        required[0] = "direct-call: 'intentionally wrong'"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: language-models evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: language-models docs examples matched direct calls, history, modules, configuration, rollout ids, and typed error classification")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
