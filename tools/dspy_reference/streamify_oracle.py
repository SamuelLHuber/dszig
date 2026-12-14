#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 `dspy.streamify` / `StreamListener`
against DSZig (`src/chat_stream_listener.zig`, `src/json_stream_listener.zig`,
`src/xml_stream_listener.zig`)."""

import json
import pathlib
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import dspy
from dspy.streaming import StreamListener


class QA(dspy.Signature):
    question: str = dspy.InputField()
    reasoning: str = dspy.OutputField()
    answer: str = dspy.OutputField()


def mk_chunk(text, finish_reason=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=finish_reason)]
    )


def run_case(name, adapter_kind, field, chunks, allow_reuse=False):
    adapter = {
        "chat": dspy.ChatAdapter(),
        "json": dspy.JSONAdapter(),
        "xml": dspy.XMLAdapter(),
    }[adapter_kind]

    with dspy.context(adapter=adapter):
        sl = StreamListener(
            signature_field_name=field,
            predict=dspy.Predict(QA),
            predict_name="qa",
            allow_reuse=allow_reuse,
        )
        emitted = []
        last_seen = False
        for ch in chunks:
            r = sl.receive(mk_chunk(ch))
            if r is not None:
                emitted.append(r.chunk)
                if r.is_last_chunk:
                    last_seen = True
        flushed = sl.flush()
        if flushed:
            emitted.append(flushed)

    return {
        "name": name,
        "adapter": adapter_kind,
        "field": field,
        "chunks": chunks,
        "allow_reuse": allow_reuse,
        "text": "".join(emitted),
        "pieces": emitted,
        "saw_last_chunk": last_seen,
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: streamify_oracle.py <consumer-binary>")
    consumer = sys.argv[1]

    cases = [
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

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump({"cases": cases}, f, indent=1)
        path = pathlib.Path(f.name)
    try:
        proc = subprocess.run([consumer, str(path)], capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        print(f"ok: DSPy 3.5.0 streamify oracle matched ({len(cases)} cases across chat/json/xml)")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
