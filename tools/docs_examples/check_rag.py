#!/usr/bin/env python3
"""Offline executable evidence for the RAG tutorial."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_rag"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_rag failed")
        return 1
    required = [
        "zeroshot-predict: response='Paris'",
        "zeroshot-cot: response='Paris'",
        "inspect-history: calls=2",
        "dataset: train=3 dev=2 first_question='What is the capital of France?'",
        "semantic-f1: score=1",
        "truncation: max_characters=10 result='Paris is t'",
        "rag-module: baseline=80.0%",
        "mipro: candidates=1 optimized=80.0%",
        "save: bytes=",
        "summary: zeroshot=ok inspect-history=ok dataset=ok semantic-f1=ok truncation=ok rag-module=ok mipro=ok save=ok",
    ]
    if negative:
        required[0] = "zeroshot-predict: response='intentionally wrong'"
    missing = [item for item in required if item not in run.stdout]
    if missing:
        print(run.stdout)
        print("error: rag evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: rag tutorial examples matched zero-shot, retrieval module, SemanticF1, MIPROv2 compile, evaluation, and saving")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
