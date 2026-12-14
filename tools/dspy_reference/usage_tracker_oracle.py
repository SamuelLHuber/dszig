#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 `dspy.track_usage` / `UsageTracker`
against DSZig (`src/usage_tracker.zig`)."""

import json
import pathlib
import subprocess
import sys
import tempfile

import dspy


def run_scenarios():
    scenarios = []

    # Scenario 1: multi-model summing, bool exclusion, nested dicts, None overwrite, extra strings, empty entry
    entries_1 = [
        ("openai/gpt-4o-mini", {"prompt_tokens": 100, "completion_tokens": 50, "is_byok": True, "cost": 0.001, "prompt_tokens_details": {"cached_tokens": 10, "audio_tokens": None}, "provider_tag": "first"}),
        ("openai/gpt-4o-mini", {"prompt_tokens": 200, "completion_tokens": 25, "is_byok": False, "cost": 0.002, "prompt_tokens_details": {"cached_tokens": 5, "audio_tokens": 3}, "provider_tag": "second"}),
        ("openai/gpt-4o-mini", {}),
        ("anthropic/claude-3-5-sonnet", {"input_tokens": 10, "output_tokens": 20}),
        ("empty/model", {}),
    ]
    with dspy.track_usage() as t1:
        for model, entry in entries_1:
            t1.add_usage(model, entry)
    scenarios.append({"name": "merge_and_bool_exclusion", "entries": entries_1, "totals": t1.get_total_tokens()})

    # Scenario 2: nested track_usage rollup + post-exit non-rollup
    with dspy.track_usage() as parent:
        parent.add_usage("m1", {"prompt_tokens": 10})
        with dspy.track_usage() as child:
            child.add_usage("m1", {"prompt_tokens": 20, "completion_tokens": 5})
            child.add_usage("m2", {"prompt_tokens": 7})
        # Added after child scope exit — must NOT roll up into parent!
        child.add_usage("m1", {"prompt_tokens": 999})
        child.add_usage("m3", {"prompt_tokens": 888})
    scenarios.append(
        {
            "name": "nested_scope_rollup",
            "parent_totals": parent.get_total_tokens(),
            "child_totals": child.get_total_tokens(),
        }
    )

    return scenarios


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: usage_tracker_oracle.py <consumer-binary>")
    consumer = sys.argv[1]
    data = {"scenarios": run_scenarios()}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(data, f, indent=1)
        path = pathlib.Path(f.name)
    try:
        proc = subprocess.run([consumer, str(path)], capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        print(f"ok: DSPy 3.5.0 track_usage oracle matched ({len(data['scenarios'])} scenarios)")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
