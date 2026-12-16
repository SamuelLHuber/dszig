#!/usr/bin/env python3
"""Differential oracle for dspy.lm15.CacheConfig validation and serialization
against DSZig (src/prompt_cache.zig)."""

import json
import pathlib
import subprocess
import sys
import tempfile

from dspy._vendor.lm15.serde import cache_config_from_dict, cache_config_to_dict
from dspy.lm15 import CacheConfig


def outcome(fn):
    try:
        result = fn()
    except (TypeError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {"value": result}


def constructor_cases():
    inputs = [
        {},
        {"mode": "auto"},
        {"mode": "off"},
        {"mode": "bogus"},
        {"mode": None},
        {"mode": 5},
        {"mode": True},
        {"mode": 2.5},
        {"retention": "short"},
        {"retention": "long"},
        {"retention": "bogus"},
        {"retention": 3},
        {"prefix": "stable"},
        {"prefix": "history"},
        {"prefix": "bogus"},
        {"prefix": None},
        {"key": "tenant-1"},
        {"key": ""},
        {"key": 5},
        {"resource": "cache-abc"},
        {"resource": ""},
        {"prefix_until_index": 0},
        {"prefix_until_index": 3},
        {"prefix_until_index": -1},
        {"prefix_until_index": 2.0},
        {"prefix_until_index": 2.5},
        {"prefix_until_index": True},
        {"prefix_until_index": "3"},
        {"mode": "off", "retention": "long"},
        {"mode": "off", "key": "k"},
        {"mode": "off", "prefix": "stable"},
        {"mode": "off", "prefix_until_index": 1},
        {"mode": "off", "resource": "r"},
        {"prefix": "stable", "prefix_until_index": 2},
        {"mode": "auto", "retention": "long", "key": "tenant", "prefix_until_index": 4, "resource": "cache-1"},
        {"mode": "off", "prefix": "stable", "prefix_until_index": 2},
        {"prefix": "bogus", "key": ""},
        {"prefix": "bogus", "prefix_until_index": 2.5},
        {"key": "", "resource": ""},
        {"mode": "bogus", "retention": "bogus", "prefix": "bogus"},
    ]
    cases = []
    for kwargs in inputs:
        def build(kwargs=kwargs):
            config = CacheConfig(**kwargs)
            return {"dict": cache_config_to_dict(config)}
        cases.append({"name": "constructor", "input": kwargs, "expected": outcome(build)})
    return cases


def serde_cases():
    inputs = [
        {},
        {"mode": "off"},
        {"retention": None, "key": None, "prefix": None, "resource": None, "prefix_until_index": None},
        {"mode": None},
        {"mode": "auto", "prefix_until_index": 2.0},
        {"mode": "auto", "prefix_until_index": -2.0},
        {"key": "tenant", "extra_ignored": True},
        {"retention": "long", "resource": "cache-xyz", "prefix_until_index": 0},
    ]
    cases = []
    for payload in inputs:
        def build(payload=payload):
            config = cache_config_from_dict(dict(payload))
            return {"dict": cache_config_to_dict(config)}
        cases.append({"name": "serde", "input": payload, "expected": outcome(build)})
    return cases


def roundtrip_cases():
    configs = [
        CacheConfig(),
        CacheConfig(prefix="stable"),
        CacheConfig(mode="off"),
        CacheConfig(retention="long", key="tenant", prefix_until_index=3, resource="c-1"),
    ]
    cases = []
    for config in configs:
        wire = cache_config_to_dict(config)
        restored = cache_config_from_dict(dict(wire))
        cases.append({
            "name": "roundtrip",
            "input": wire,
            "expected": {"value": {"dict": cache_config_to_dict(restored)}},
        })
    return cases


def corrupt(cases):
    for case in cases:
        if "error" not in case["expected"] and case["input"].get("mode", "auto") == "auto":
            case["input"] = dict(case["input"], mode="bogus")
            return True
    return False


def main():
    negative = "--negative" in sys.argv
    argv = [arg for arg in sys.argv if arg != "--negative"]
    if len(argv) != 2:
        print("usage: prompt_cache_oracle.py <zig consumer> [--negative]", file=sys.stderr)
        return 2
    consumer = argv[1]
    cases = constructor_cases() + serde_cases() + roundtrip_cases()
    if negative:
        if not corrupt(cases):
            print("error: negative-control setup found no success case to corrupt", file=sys.stderr)
            return 2
    with tempfile.TemporaryDirectory() as tmp:
        case_file = pathlib.Path(tmp) / "cases.json"
        case_file.write_text(json.dumps(cases))
        result = subprocess.run([consumer, str(case_file)], capture_output=True, text=True)
    if negative:
        if result.returncode == 0:
            print("error: prompt_cache oracle negative control unexpectedly passed")
            return 1
        print("ok: prompt_cache oracle negative control rejected corrupted input")
        return 0
    if result.returncode != 0:
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        print("error: prompt_cache oracle consumer failed")
        return 1
    print(f"ok: prompt_cache CacheConfig oracle verified ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
