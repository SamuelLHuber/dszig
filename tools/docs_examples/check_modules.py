#!/usr/bin/env python3
"""Offline executable evidence for the DSPy modules documentation."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_modules"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_modules failed")
        return 1
    required = [
        "predict-module: true",
        "cot-module-answer: One great thing about the ColBERT retrieval model is its superior efficiency and effectiveness compared to other models.",
        "cot-module-reasoning: ColBERT combines efficient retrieval with strong effectiveness.",
        "math-module: 0.0277776",
        "rag-module: Kinnairdy Castle",
        "classification-module: positive confidence=0.75",
        "extraction-module: Apple Unveils iPhone 14 headings=3 entities=3 first=Apple Inc./Organization",
        "custom-hop-module: notes=4 titles=1 first_title=Stephen Curry",
        "usage-tracking: output=correct usage-attached=true prompt_tokens=200",
        "usage-tracking-note: represented with explicit typed UsageTracker totals; the docs' answer->answer signature is rejected by DSPy itself as duplicate input/output",
        "cache-usage: first_prompt_tokens=200 second_prompt_tokens=0 cache_hits=2 output=correct",
        "summary: predict=ok cot=ok math=ok rag=ok classification=ok extraction=ok custom-module=ok usage-represented=ok",
    ]
    if negative:
        required[0] = "predict-module: false"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: modules evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: modules docs examples matched built-ins, composition, typed extraction, usage tracking, and cache usage behavior")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
