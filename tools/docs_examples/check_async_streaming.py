#!/usr/bin/env python3
"""Offline executable evidence for async and streaming docs examples."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def main() -> int:
    negative = "--negative" in sys.argv
    run = subprocess.run(["zig", "build", "docs_async_streaming"], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode != 0:
        print(run.stdout)
        print("error: docs_async_streaming failed")
        return 1
    output = run.stdout
    required = [
        "asyncify: capacity=2 answers='To get to the other side of the kitchen.' / 'To get to the other side of the kitchen.'",
        "custom-async-module: Because it was hungry.",
        "async-tool: x=5 result=10",
        "sync-tool-conversion: result=10",
        "streamify-token: field=answer text='To get' last=false",
        "streamify-final: tokens=4 answer='To get to the other side of the frying pan!'",
        "sync-stream-final: tokens=4 answer='To get to the other side of the frying pan!'",
        "react-stream-thought-final: ' birth year.'",
        "react-stream-thought-final: ' 2009 sports news.'",
        "react-stream-thought-final: ' with the 2009 sports news.'",
        "react-stream-final: thought_chunks=6 answer='Usane Bolt broke the world record in the 100m race.'",
        "duplicate-stream-token: predictor=predict2 field=answer text='I\'m ready'",
        "duplicate-stream-final: predict1_tokens=4 predict2_tokens=3 score='N/A'",
        "multi-stream-token: field=simplified_answer text='To reach'",
        "multi-stream-final: answer_tokens=4 simplified_tokens=4 final='To reach the other side of the recipe!'",
        "status-stream: Calling Tool double_the_number with x=3...",
        "status-stream: Tool finished with output: 6!",
        "status-stream-final: statuses=4 tokens=4 answer='To get to the other side of the frying pan!'",
        "streaming-response: frames=7 bytes=1351 done=true final='To get to the other side of the frying pan!' prefix='data: {\"chunk\":\"'",
        "summary: asyncify=ok custom-module=ok tool=ok syncify=ok streamify=ok multi-field-streaming=ok react-reuse-streaming=ok duplicate-field-streaming=ok apply-sync-streaming=ok status-streaming=ok streaming-response=ok",
    ]
    if negative:
        required[0] = "asyncify: intentionally wrong"
    missing = [item for item in required if item not in output]
    if missing:
        print(output)
        print("error: async/streaming evidence mismatch")
        for item in missing:
            print("missing:", item)
        return 1
    print("ok: async and streaming docs examples matched native Zig concurrency/streaming behavior")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
