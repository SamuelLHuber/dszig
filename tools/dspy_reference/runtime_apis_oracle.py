#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 FinalOutput, Provider, TrainingJob,
enable_logging/disable_logging, enable_litellm_logging, and ReActV2."""

import io
import json
import pathlib
import subprocess
import sys
import tempfile
import warnings

import dspy
from dspy.clients.openai import OpenAIProvider
from dspy.utils import logging_utils


def probe_logging():
    buf = io.StringIO()
    old_stderr = sys.stderr
    try:
        sys.stderr = buf
        dspy.enable_logging()
        start_enabled = logging_utils.DSPY_LOGGING_STREAM.enabled
        logging_utils.DSPY_LOGGING_STREAM.write("a")
        dspy.disable_logging()
        disabled_flag = logging_utils.DSPY_LOGGING_STREAM.enabled
        logging_utils.DSPY_LOGGING_STREAM.write("b")
        dspy.enable_logging()
        reenabled_flag = logging_utils.DSPY_LOGGING_STREAM.enabled
        logging_utils.DSPY_LOGGING_STREAM.write("c")
    finally:
        sys.stderr = old_stderr
        dspy.enable_logging()
    return {
        "start_enabled": start_enabled,
        "disabled_flag": disabled_flag,
        "reenabled_flag": reenabled_flag,
        "written": buf.getvalue(),
    }


def probe_litellm_logging():
    try:
        dspy.enable_litellm_logging()
        return {"supported": True}
    except ImportError:
        return {"supported": False}


def probe_final_output():
    samples = [
        {"a": 1, "b": "two"},
        [1, 2, 3],
        "hello",
        42,
        True,
        None,
    ]
    rows = []
    for val in samples:
        fo = dspy.FinalOutput(val)
        rows.append(
            {
                "value": val,
                "repr": repr(fo),
                "eq_self": fo == dspy.FinalOutput(val),
                "eq_other": fo == dspy.FinalOutput("__sentinel_different__"),
            }
        )
    return rows


def probe_provider():
    base = dspy.Provider()
    openai_p = OpenAIProvider()
    base_finetune_unsupported = False
    try:
        base.finetune(None, "openai/gpt-4o-mini", [], None)
    except NotImplementedError:
        base_finetune_unsupported = True
    return {
        "base_finetunable": base.finetunable,
        "base_reinforceable": base.reinforceable,
        "base_is_openai": base.is_provider_model("openai/gpt-4o-mini"),
        "base_finetune_unsupported": base_finetune_unsupported,
        "openai_finetunable": openai_p.finetunable,
        "openai_reinforceable": openai_p.reinforceable,
        "openai_matches_openai": openai_p.is_provider_model("openai/gpt-4o-mini"),
        "openai_matches_anthropic": openai_p.is_provider_model("anthropic/claude-3-5-sonnet"),
    }


def probe_react_v2():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rv2 = dspy.ReActV2("question -> answer", tools=[], max_iters=3)
    return {
        "is_react_subclass": isinstance(rv2, dspy.ReAct),
        "warned_deprecated": any(issubclass(w.category, DeprecationWarning) for w in caught),
    }


def probe_training_job():
    from dspy.clients.utils_finetune import TrainingStatus

    statuses = [s.value for s in TrainingStatus]
    tj = dspy.TrainingJob(model="openai/gpt-4o-mini", train_data=[], train_data_format=None)
    initial_done = tj.done()
    tj.cancel()
    cancelled_done = tj.done()
    return {
        "statuses": statuses,
        "initial_done": initial_done,
        "cancelled_done": cancelled_done,
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: runtime_apis_oracle.py <consumer-binary>")
    consumer = sys.argv[1]
    data = {
        "logging": probe_logging(),
        "litellm_logging": probe_litellm_logging(),
        "final_output": probe_final_output(),
        "provider": probe_provider(),
        "react_v2": probe_react_v2(),
        "training_job": probe_training_job(),
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(data, f, indent=1)
        path = pathlib.Path(f.name)
    try:
        proc = subprocess.run([consumer, str(path)], capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        print("ok: DSPy 3.5.0 runtime APIs oracle matched (FinalOutput, Provider, logging, litellm, ReActV2)")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
