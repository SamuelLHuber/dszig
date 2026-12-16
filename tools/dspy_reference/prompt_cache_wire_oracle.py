#!/usr/bin/env python3
"""Differential oracle for lm15 prompt-cache wire transformation (OpenAI chat
dialect) against DSZig's canonical request builder."""

import json
import pathlib
import subprocess
import sys
import tempfile

from dspy.lm15 import CacheConfig, Config, Message, Request
from dspy.clients.lm15_boundary import request_kwargs


def user(text):
    return {"role": "user", "parts": [{"type": "text", "text": text}]}


def assistant(text):
    return {"role": "assistant", "parts": [{"type": "text", "text": text}]}


def scenario(name, model, system, messages, cache):
    config_fields = {"max_tokens": 16}
    canonical = {"model": model, "messages": messages, "config": dict(config_fields)}
    if system is not None:
        canonical["system"] = system
    if cache is not None:
        canonical["config"]["cache"] = cache

    typed_messages = tuple(
        Message(role=m["role"], parts=tuple(
            __import__("dspy").lm15.TextPart(text=p["text"]) for p in m["parts"]
        ))
        for m in messages
    )
    config_kwargs = dict(max_tokens=16)
    if cache is not None:
        config_kwargs["cache"] = CacheConfig(
            mode=cache.get("mode", "auto"),
            retention=cache.get("retention"),
            key=cache.get("key"),
            prefix_until_index=cache.get("prefix_until_index"),
            prefix=cache.get("prefix"),
            resource=cache.get("resource"),
        )
    request = Request(
        model=model,
        system=system,
        messages=typed_messages,
        config=Config(**config_kwargs),
    )
    try:
        payload = request_kwargs(request, "chat")
        expected = {"payload": payload}
    except Exception as exc:
        expected = {"error": f"{type(exc).__name__}: {exc}"}
    return {"name": name, "canonical": canonical, "expected": expected}


def scenarios():
    out = []
    out.append(scenario("stable-system", "gpt-5.6-sol", "You are helpful.", [user("Pick a color")], {"prefix": "stable"}))
    out.append(scenario("history-last", "gpt-5.6-sol", "You are helpful.", [user("One"), assistant("Two"), user("Three")], {"prefix": "history"}))
    out.append(scenario("index-on-user", "gpt-5.6-sol", None, [user("One"), user("Two"), user("Three")], {"prefix_until_index": 1}))
    out.append(scenario("index-walks-back", "gpt-5.6-sol", None, [user("One"), assistant("Two"), user("Three")], {"prefix_until_index": 1}))
    out.append(scenario("mode-off", "gpt-5.6-sol", "You are helpful.", [user("Pick")], {"mode": "off"}))
    out.append(scenario("mode-off-old-model", "gpt-4o", "You are helpful.", [user("Pick")], {"mode": "off"}))
    out.append(scenario("key", "gpt-5.6-sol", None, [user("Pick")], {"key": "tenant-1"}))
    out.append(scenario("retention-long", "gpt-5.6-sol", None, [user("Pick")], {"retention": "long"}))
    out.append(scenario("no-cache", "gpt-5.6-sol", "You are helpful.", [user("Pick")], None))
    out.append(scenario("stable-old-model", "gpt-4o", "You are helpful.", [user("Pick")], {"prefix": "stable"}))
    out.append(scenario("resource-raises", "gpt-5.6-sol", None, [user("Pick")], {"resource": "cache-1"}))
    out.append(scenario("key-and-retention", "gpt-5.6-sol", None, [user("Pick")], {"key": "t", "retention": "long"}))
    return out


def main():
    negative = "--negative" in sys.argv
    argv = [arg for arg in sys.argv if arg != "--negative"]
    if len(argv) != 2:
        print("usage: prompt_cache_wire_oracle.py <zig consumer> [--negative]", file=sys.stderr)
        return 2
    consumer = argv[1]
    cases = scenarios()
    if negative:
        cases[0]["canonical"]["config"]["cache"]["prefix"] = "history"
    with tempfile.TemporaryDirectory() as tmp:
        case_file = pathlib.Path(tmp) / "cases.json"
        case_file.write_text(json.dumps(cases))
        result = subprocess.run([consumer, str(case_file)], capture_output=True, text=True)
    if negative:
        if result.returncode == 0:
            print("error: prompt_cache wire oracle negative control unexpectedly passed")
            return 1
        print("ok: prompt_cache wire oracle negative control rejected corrupted input")
        return 0
    if result.returncode != 0:
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        print("error: prompt_cache wire oracle consumer failed")
        return 1
    print(f"ok: prompt_cache wire oracle verified ({len(cases)} scenarios)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
