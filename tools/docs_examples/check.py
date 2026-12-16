#!/usr/bin/env python3
"""Offline executable evidence driver for the DSPy docs examples.

Usage: check.py <name> [--negative]

Runs `zig build docs_<name>`, verifies the required output lines from
checks.json, and applies the negative control by corrupting the first
required line. Optional artifact specs verify saved program state.
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    if "--all" in sys.argv:
        specs = json.loads((pathlib.Path(__file__).parent / "checks.json").read_text())
        for key in sorted(specs):
            if run_one(key, specs[key], False) != 0:
                return 1
            if run_one(key, specs[key], True) == 0:
                print(f"error: docs_{key} negative control unexpectedly passed")
                return 1
        print("ok: all docs example evidence verified including negative controls")
        return 0
    args = [a for a in sys.argv[1:] if a != "--negative"]
    negative = "--negative" in sys.argv
    if len(args) != 1:
        print("usage: check.py <name> [--negative] | --all")
        return 2
    name = args[0]
    spec = json.loads((pathlib.Path(__file__).parent / "checks.json").read_text())[name]
    return run_one(name, spec, negative)

def run_one(name: str, spec: dict, negative: bool) -> int:
    run = subprocess.run(["zig", "build", f"docs_{name}"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print(f"error: docs_{name} failed")
        return 1
    required = list(spec["lines"])
    if negative:
        required[0] = required[0] + " intentionally corrupted"
    missing = [item for item in required if item not in run.stdout]
    problems = [f"missing: {item}" for item in missing]
    artifact = spec.get("artifact")
    if artifact is not None:
        path = ROOT / artifact["path"]
        raw = path.read_text() if path.exists() else ""
        try:
            state = json.loads(raw)
        except json.JSONDecodeError:
            state = {}
        for key in artifact["keys"]:
            path, _, expected = key.partition("=")
            node = state
            for part in path.split("."):
                node = node.get(part, {}) if isinstance(node, dict) else {}
            if expected:
                if node != expected:
                    problems.append(f"artifact {path} mismatch")
            elif not node:
                problems.append(f"artifact lacks {path}")
        if "contains" in artifact and artifact["contains"] not in raw:
            problems.append("artifact lacks expected content")
    if problems:
        print(run.stdout)
        print(f"error: {name} evidence mismatch")
        for problem in problems:
            print(problem)
        return 1
    print(f"ok: docs_{name} evidence verified")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
