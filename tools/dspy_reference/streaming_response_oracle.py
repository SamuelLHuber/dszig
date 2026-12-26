#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.1 `streaming_response` against DSZig.

DSPy executes the real async streamify path without listeners, so raw canonical
chunks become EngineChunk objects and are serialized by streaming_response.
DSZig executes AsyncProgram plus its typed SSE serializer. Python object ids
are inherently process-specific, so only the numeric predict_id value is
normalized; every other byte is compared exactly.
"""

import asyncio
import difflib
import json
import pathlib
import re
import subprocess
import sys
import tempfile

import dspy
from dspy.lm15 import (
    AudioDelta,
    CitationDelta,
    ImageDelta,
    Message,
    Response,
    StreamDeltaEvent,
    StreamEndEvent,
    StreamStartEvent,
    TextDelta,
    ThinkingDelta,
    ToolCallDelta,
    Usage,
)
from dspy.streaming.streamify import streaming_response


class QA(dspy.Signature):
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


def delta(spec):
    part_index = int(spec.get("part_index", "0"))
    kind = spec["type"]
    if kind == "text":
        return TextDelta(text=spec["text"], part_index=part_index)
    if kind == "thinking":
        return ThinkingDelta(text=spec["text"], part_index=part_index)
    if kind == "tool_call":
        return ToolCallDelta(
            input=spec["input"],
            part_index=part_index,
            id=spec.get("id"),
            name=spec.get("name"),
        )
    if kind == "citation":
        return CitationDelta(
            text=spec.get("text"),
            title=spec.get("title"),
            url=spec.get("url"),
            part_index=part_index,
        )
    if kind == "image":
        return ImageDelta(
            data=spec.get("data"),
            url=spec.get("url"),
            file_id=spec.get("file_id"),
            media_type=spec.get("media_type"),
            part_index=part_index,
        )
    if kind == "audio":
        return AudioDelta(
            data=spec.get("data"),
            url=spec.get("url"),
            file_id=spec.get("file_id"),
            media_type=spec.get("media_type"),
            part_index=part_index,
        )
    raise AssertionError(kind)


class Engine:
    def __init__(self, specs):
        self.specs = [spec for spec in specs if spec["type"] != "full_text"]
        self.full = next(spec["text"] for spec in specs if spec["type"] == "full_text")

    def complete(self, request):
        return Response(
            id="id1",
            model="mock/streaming-response",
            message=Message.assistant(self.full),
            finish_reason="stop",
            usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
        )

    def stream(self, request):
        yield StreamStartEvent(id="id1", model="mock/streaming-response")
        for spec in self.specs:
            yield StreamDeltaEvent(delta(spec))
        yield StreamEndEvent(
            finish_reason="stop",
            usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
        )


async def run_case(case):
    lm = dspy.BaseLM(
        model="mock/streaming-response",
        model_type="chat",
        cache=False,
        engine=Engine(case["events"]),
    )
    chunks = []
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        streamer = dspy.streamify(dspy.Predict(QA), async_streaming=True)
        async for value in streaming_response(streamer(question="q")):
            chunks.append(value)
    sse = "".join(chunks)
    final_answer = None
    for frame in sse.split("\n\n"):
        if not frame.startswith("data: {") or "prediction" not in frame:
            continue
        final_answer = json.loads(frame[len("data: "):])["prediction"]["answer"]
    return {"name": case["name"], "sse": sse, "final_answer": final_answer}


def normalize(sse):
    return re.sub(r'predict_id\\": \d+', r'predict_id\\": <id>', sse)


def text_split():
    return {
        "name": "text_split",
        "events": [
            {"type": "full_text", "text": "[[ ## answer ## ]]\nhello\n[[ ## completed ## ]]"},
            {"type": "text", "text": "[[ ## answer ## ]]\nhe", "part_index": "0"},
            {"type": "text", "text": "llo\n[[ ## completed ## ]]", "part_index": "0"},
        ],
    }


def unicode_thinking_citation():
    return {
        "name": "unicode_thinking_citation",
        "events": [
            {"type": "full_text", "text": "[[ ## answer ## ]]\nhello 雪\n[[ ## completed ## ]]"},
            {"type": "text", "text": "[[ ## answer ## ]]\nhe", "part_index": "0"},
            {"type": "thinking", "text": "think\n雪\u007f", "part_index": "1"},
            {"type": "citation", "text": "source 雪\u007f", "title": "title", "url": "https://example.test", "part_index": "2"},
            {"type": "text", "text": "llo 雪\n[[ ## completed ## ]]", "part_index": "0"},
        ],
    }


def tool_media():
    return {
        "name": "tool_media",
        "events": [
            {"type": "full_text", "text": "[[ ## answer ## ]]\nhello\n[[ ## completed ## ]]"},
            {"type": "tool_call", "input": "{\"q\":\"x\"}", "id": "call_1", "name": "lookup", "part_index": "3"},
            {"type": "image", "data": "aGVsbG8=", "media_type": "image/png", "part_index": "4"},
            {"type": "audio", "data": "UklGRg==", "media_type": "audio/wav", "part_index": "5"},
            {"type": "text", "text": "[[ ## answer ## ]]\nhello\n[[ ## completed ## ]]", "part_index": "0"},
        ],
    }


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: streaming_response_oracle.py <consumer-binary> [--negative]")
    negative = len(sys.argv) == 3 and sys.argv[2] == "--negative"
    cases = [text_split(), unicode_thinking_citation(), tool_media()]
    async def run_all():
        return [await run_case(case) for case in cases]

    expected = asyncio.run(run_all())

    with tempfile.TemporaryDirectory() as td:
        input_path = pathlib.Path(td) / "cases.json"
        input_path.write_text(json.dumps({"cases": cases}, ensure_ascii=False))
        command = [sys.argv[1], str(input_path)] + (["--negative"] if negative else [])
        proc = subprocess.run(command, text=True, capture_output=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        actual = json.loads(proc.stdout)["cases"]

    mismatches = []
    for want, got in zip(expected, actual):
        if normalize(want["sse"]) != normalize(got["sse"]) or want["final_answer"] != got["final_answer"]:
            mismatches.append((want["name"], normalize(want["sse"]), normalize(got["sse"]), want["final_answer"], got["final_answer"]))

    if negative:
        if not mismatches:
            raise SystemExit("streaming-response negative control passed despite corrupted SSE bytes")
        print("ok: streaming-response oracle negative control rejected corrupted SSE bytes")
        return

    if mismatches:
        for name, want, got, want_final, got_final in mismatches:
            print(f"case {name}: final expected {want_final!r} got {got_final!r}")
            print("".join(difflib.unified_diff(want.splitlines(True), got.splitlines(True), fromfile="dspy", tofile="dszig")))
        raise SystemExit(1)
    print(f"ok: DSPy 3.5.1 streaming_response oracle matched ({len(cases)} cases)")


if __name__ == "__main__":
    main()
