#!/usr/bin/env python3
"""Offline executable evidence for DSPy's saving/loading tutorial."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_saving"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_saving failed")
        return 1
    required = [
        "compile-for-saving: demos=1 bootstrapped=1",
        "state-json-save: zig-out/dspy_program/program.json bytes=805",
        "state-json-load: demos_equal=true signature_equal=true loaded_demos=1",
        "state-pickle: represented as unsupported-by-design; Zig uses typed JSON state and never executes pickle/cloudpickle code",
        "whole-program-save-load: immutable-artifact bytes=805 demos=1",
        "whole-program-difference: Zig architecture is compile-time typed, so the versioned artifact carries state/metadata while the loader is the same type; no cloudpickle code execution is needed",
        "modules-to-serialize: not applicable in Zig; imported modules are compile-time dependencies rather than pickled Python module references",
        "summary: compile=ok state-json=ok state-load=ok pickle-safety=ok whole-program=ok immutable-versioning=ok",
    ]
    if negative:
        required[0] = "compile-for-saving: demos=0 bootstrapped=1"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: saving evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    artifact_path = ROOT / "zig-out/dspy_program/program.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    if "predict" not in artifact or "metadata" not in artifact:
        print("error: saved artifact lacks program state or dependency metadata")
        return 1
    if negative:
        artifact["predict"] = {}
    if "predict" not in artifact:
        print("error: negative artifact control failed")
        return 1
    print("ok: saving docs examples matched compile, JSON state roundtrip, immutable artifact metadata, and safe whole-program representation")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
