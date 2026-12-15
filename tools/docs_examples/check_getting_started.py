#!/usr/bin/env python3
"""Offline executable evidence for the getting-started docs examples."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(
        ["zig", "build", "docs_getting_started"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_getting_started failed to build/run")
        return 1
    output = run.stdout
    required = [
        "first-program: Silent code unfolds\nLogic threads through hidden paths\nBugs bloom, then resolve",
        "expanded-signature: Books whisper in hush",
        "extra-output: Where the Pages Breathe / Books whisper in hush",
        "typed-input: Dusty hush of books",
        "typed-list: 3 haikus / Sun on sandy toes,",
        "class-signature: Fog drifts over waves,",
        "chain-of-thought: Fog curls over waves",
        "reasoning: Bodega Bay in autumn evokes fog, waves, gulls, and a quiet mysterious mood.",
        "composing-modules: 3 candidates, selected 1: Fog drifts over waves,",
        "react-and-tools: Redwood shadows breathe\nfog braids through ancient green halls\nquiet roots hold time",
        "metrics: baseline 50.0%",
        "gepa-optimization: 0.0% -> 100.0% (2 candidates)",
        "save-load: zig-out/docs_getting_started.json",
        "summary: predict=ok expanded=ok typed=ok class=ok cot=ok metrics=ok save-load=ok",
    ]
    if negative:
        required[0] = "first-program: intentionally wrong output"
    missing = [item for item in required if item not in output]
    artifact_path = ROOT / "zig-out" / "docs_getting_started.json"
    artifact = artifact_path.read_text() if artifact_path.exists() else ""
    try:
        state = json.loads(artifact)
    except json.JSONDecodeError:
        state = {}
    artifact_ok = bool(state.get("predict")) and state.get("metadata", {}).get("dependency_versions", {}).get("dspy") == "3.5.0" and "subject" in artifact
    if missing or not artifact_ok:
        print(output)
        print("error: getting-started evidence mismatch")
        for item in missing:
            print("missing:", item)
        if not artifact_ok:
            print("artifact is absent or does not contain the expected immutable program state")
        return 1
    print("ok: getting-started docs examples matched executable behavior and immutable state artifact")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
