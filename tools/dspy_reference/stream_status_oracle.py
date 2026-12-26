#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.1 streaming status-message behavior."""
import asyncio
import json
import pathlib
import subprocess
import sys
import tempfile

import dspy
from dspy.dsp.utils.settings import settings
from dspy.streaming.messages import StatusMessageProvider, StatusStreamingCallback

if dspy.__version__ != "3.5.1":
    raise RuntimeError("This oracle requires DSPy 3.5.1")


class Queue:
    def __init__(self):
        self.items = []

    async def send(self, item):
        self.items.append(item.message)


class Tool:
    def __init__(self, name):
        self.name = name


class CustomProvider(StatusMessageProvider):
    def tool_start_status_message(self, instance, inputs):
        return f"custom tool start {instance.name}"

    def tool_end_status_message(self, outputs):
        return "custom tool end failure" if outputs is None else f"custom tool end {outputs['result']}"

    def module_start_status_message(self, instance, inputs):
        return f"custom module start {inputs['question']}"

    def module_end_status_message(self, outputs):
        return f"custom module end {outputs['answer']}"

    def lm_start_status_message(self, instance, inputs):
        return f"custom lm start {inputs['messages'][0]['content']}"

    def lm_end_status_message(self, outputs):
        return f"custom lm end {outputs['text']}"


EVENTS = [
    "tool_start",
    "tool_start_finish",
    "tool_end",
    "tool_end_completed",
    "tool_end_failure",
    "lm_start",
    "lm_end",
    "module_start",
    "module_end",
]


async def run_events(custom):
    queue = Queue()
    callback = StatusStreamingCallback(CustomProvider() if custom else None)
    with settings.context(send_stream=queue):
        for event in EVENTS:
            if event == "tool_start":
                callback.on_tool_start("c", Tool("search"), {})
            elif event == "tool_start_finish":
                callback.on_tool_start("c", Tool("finish"), {})
            elif event == "tool_end":
                callback.on_tool_end("c", {"result": "ok"})
            elif event == "tool_end_completed":
                callback.on_tool_end("c", "Completed.")
            elif event == "tool_end_failure":
                callback.on_tool_end("c", None, exception=ValueError("tool failed"))
            elif event == "lm_start":
                callback.on_lm_start("c", object(), {"messages": [{"role": "user", "content": "hello"}]})
            elif event == "lm_end":
                callback.on_lm_end("c", {"text": "done"})
            elif event == "module_start":
                callback.on_module_start("c", object(), {"question": "q"})
            elif event == "module_end":
                callback.on_module_end("c", {"answer": "yes"})
            else:
                raise AssertionError(event)
    return queue.items


def main():
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--negative"):
        raise SystemExit("usage: stream_status_oracle.py <consumer-binary> [--negative]")
    negative = len(sys.argv) == 3
    cases = []
    for custom in (False, True):
        cases.append({
            "name": "custom-provider" if custom else "default-provider",
            "custom": custom,
            "events": EVENTS,
            "messages": asyncio.run(run_events(custom)),
        })
    if negative:
        cases[0]["messages"][0] += " mutated"

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump({"cases": cases}, f, indent=1)
        path = pathlib.Path(f.name)
    try:
        proc = subprocess.run([sys.argv[1], str(path)], capture_output=True, text=True)
        if negative:
            if proc.returncode == 0:
                raise RuntimeError("stream status negative control passed despite mutated message bytes")
            print("ok: stream status oracle negative control rejected mutated message bytes")
            return
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        print(f"ok: DSPy 3.5.1 stream status oracle matched ({len(cases)} cases, {len(EVENTS)} events each)")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
