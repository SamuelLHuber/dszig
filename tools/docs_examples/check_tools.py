#!/usr/bin/env python3
"""Offline executable evidence for the tools diving-deeper documentation."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_tools"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_tools failed")
        return 1
    required = [
        "tool: name='search_docs' results=2 first='DSPy is a framework for programming language models.'",
        "react-tools: answer='A framework for programming language models'",
        "native-function-calling: enabled=true answer='Native function calling support'",
        "tool-calls: count=1 first='search_docs'",
        "summary: tool=ok react-tools=ok native-function-calling=ok tool-calls=ok",
    ]
    if negative:
        required[0] = "tool: name='intentionally wrong'"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: tools evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: tools examples matched construction, ReAct usage, native function calling, and ToolCalls parsing")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
