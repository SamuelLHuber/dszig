#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 `dspy.streamify` against DSZig.

Unlike a parser-only probe, every case executes DSPy's actual streamify wrapper
around a wrapper module. The listener therefore uses DSPy's predictor discovery
and finalization path, and the consumer compares StreamResponse metadata as
well as chunk bytes and final typed output.
"""

import json
import pathlib
import subprocess
import sys
import tempfile

import dspy
from dspy.lm15 import Message, Response, StreamDeltaEvent, StreamEndEvent, StreamStartEvent, TextDelta, Usage
from dspy.streaming import StreamListener
from dspy.streaming.messages import StreamResponse as DspyStreamResponse


class QA(dspy.Signature):
    question: str = dspy.InputField()
    reasoning: str = dspy.OutputField()
    answer: str = dspy.OutputField()


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.qa = dspy.Predict(QA)

    def forward(self, question):
        return self.qa(question=question)


class ChunkedEngine:
    def __init__(self, chunks):
        self.chunks = chunks
        self.full = "".join(chunks)

    def complete(self, request):
        return Response(
            id=None,
            model="mock/streamify",
            message=Message.assistant(self.full),
            finish_reason="stop",
            usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
        )

    def stream(self, request):
        yield StreamStartEvent(id=None, model="mock/streamify")
        for chunk in self.chunks:
            yield StreamDeltaEvent(TextDelta(text=chunk, part_index=0))
        yield StreamEndEvent(
            finish_reason="stop",
            usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
        )


def run_case(name, adapter_kind, field, chunks, allow_reuse=False):
    adapter = {
        "chat": dspy.ChatAdapter(),
        "json": dspy.JSONAdapter(),
        "xml": dspy.XMLAdapter(),
    }[adapter_kind]
    lm = dspy.BaseLM(
        model="mock/streamify",
        model_type="chat",
        temperature=0.0,
        cache=False,
        engine=ChunkedEngine(chunks),
    )

    events = []
    final = None
    with dspy.context(lm=lm, adapter=adapter):
        listener = StreamListener(signature_field_name=field, allow_reuse=allow_reuse)
        streamed = dspy.streamify(Program(), stream_listeners=[listener], async_streaming=False)
        for value in streamed(question="q"):
            if isinstance(value, DspyStreamResponse):
                events.append({
                    "predict_name": value.predict_name,
                    "field": value.signature_field_name,
                    "text": value.chunk,
                    "is_last": value.is_last_chunk,
                })
            elif isinstance(value, dspy.Prediction):
                final = {"reasoning": value.reasoning, "answer": value.answer}
            else:
                raise RuntimeError(f"unexpected streamify output {value!r}")

    return {
        "name": name,
        "adapter": adapter_kind,
        "field": field,
        "chunks": chunks,
        "allow_reuse": allow_reuse,
        "events": events,
        "final": final,
    }


def build_cases():
    return [
        run_case(
            "chat_split_marker",
            "chat",
            "answer",
            ["[[ ## reas", "oning ## ]]\nstep 1\n[[ ## ans", "wer ## ]]\n42\n[[ ## completed ## ]]"],
        ),
        run_case(
            "chat_reasoning_field",
            "chat",
            "reasoning",
            ["[[ ## reasoning ## ]]\nfirst ", "line\nsecond", " line\n[[ ## answer ## ]]\n42\n[[ ## completed ## ]]"],
        ),
        run_case(
            "chat_single_char_chunks",
            "chat",
            "answer",
            list("[[ ## reasoning ## ]]\nok\n[[ ## answer ## ]]\nhello world\n[[ ## completed ## ]]"),
        ),
        run_case(
            "json_split_key_and_value",
            "json",
            "answer",
            ['{"reasoning": "step ', '1", "ans', 'wer": "4', '2"}'],
        ),
        run_case(
            "json_escaped_quotes_and_newline",
            "json",
            "answer",
            ['{"reasoning": "r", "answer": "line1\\n\\"quoted\\""}'],
        ),
        run_case(
            "xml_split_tags",
            "xml",
            "answer",
            ["<reasoning>step 1</reasoning><ans", "wer>4", "2</ans", "wer>"],
        ),
        run_case(
            "xml_reasoning_field",
            "xml",
            "reasoning",
            ["<reas", "oning>alpha ", "beta</reasoning><answer>99</answer>"],
        ),
    ]


def main():
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--negative"):
        raise SystemExit("usage: streamify_oracle.py <consumer-binary> [--negative]")
    consumer = sys.argv[1]
    negative = len(sys.argv) == 3

    cases = build_cases()
    if negative:
        if not cases[0]["events"]:
            raise RuntimeError("streamify negative control requires an emitted event")
        cases[0]["events"][0]["predict_name"] = "wrong-predictor"

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump({"cases": cases}, f, indent=1)
        path = pathlib.Path(f.name)
    try:
        proc = subprocess.run([consumer, str(path)], capture_output=True, text=True)
        if negative:
            if proc.returncode == 0:
                raise RuntimeError("streamify negative control passed despite mutated predictor metadata")
            print("ok: streamify oracle negative control rejected mutated predictor metadata")
            return
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        print(f"ok: DSPy 3.5.0 streamify oracle matched ({len(cases)} cases across chat/json/xml)")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
