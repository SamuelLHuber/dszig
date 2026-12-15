#!/usr/bin/env python3
"""Offline executable evidence for the DSPy signatures documentation."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_signatures"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_signatures failed")
        return 1
    required = [
        "toxicity: false",
        "sentiment: true",
        "summary: The 21-year-old Lee made seven appearances and scored one goal for West Ham last season.",
        "reasoning: We need to highlight Lee's performance, loan spells, and undisclosed contract length.",
        "emotion: fear",
        "faithfulness: false evidence=1",
        "dog-image: Labrador Retriever",
        "custom-type: answer text 0.875",
        "nested-custom-type: 0.875",
        "type-checking: comptime input number=42 result=42",
        "type-mismatch-warning: represented by compile-time rejection; Zig cannot pass a string to number: i64",
        "disable-type-warning: not applicable; compile-time type safety cannot be disabled accidentally",
        "optional-defaults: title='Example Title' note='No note' tags=0 subtitle=<null>",
        "summary: inline=ok sentiment=ok summarization=ok reasoning=ok class=ok citation=ok image=ok custom-types=ok type-safety=ok optional-defaults=ok",
    ]
    if negative:
        required[0] = "toxicity: true"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: signatures evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: signatures docs examples matched typed signatures, nested types, images, defaults, and compile-time input safety")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
