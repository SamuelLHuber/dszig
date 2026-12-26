#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.1 FinalOutput, Provider, TrainingJob,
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
    def supported(fn):
        try:
            fn()
            return True
        except ImportError:
            return False

    return {
        "enable_supported": supported(dspy.enable_litellm_logging),
        "disable_supported": supported(dspy.disable_litellm_logging),
    }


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
    base_launch_passes = False
    try:
        base.launch(None)
        base_launch_passes = True
    except Exception:
        pass
    base_kill_passes = False
    try:
        base.kill(None)
        base_kill_passes = True
    except Exception:
        pass
    return {
        "base_finetunable": base.finetunable,
        "base_reinforceable": base.reinforceable,
        "base_is_openai": base.is_provider_model("openai/gpt-4o-mini"),
        "base_finetune_unsupported": base_finetune_unsupported,
        "openai_finetunable": openai_p.finetunable,
        "openai_reinforceable": openai_p.reinforceable,
        "openai_matches_openai": openai_p.is_provider_model("openai/gpt-4o-mini"),
        "openai_matches_ft": openai_p.is_provider_model("ft:gpt-4o-mini:org:custom:id"),
        "base_launch_passes": base_launch_passes,
        "base_kill_passes": base_kill_passes,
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


def probe_old_fields():
    unfinalized = dspy.OldInputField()
    finalized = dspy.OldInputField()
    finalized.finalize("answer", "Answer")
    output = dspy.OldOutputField()
    return {
        "unfinalized_repr": repr(unfinalized),
        "finalized_repr": repr(finalized),
        "prefix": finalized.prefix,
        "desc": finalized.desc,
        "eq_same": finalized == dspy.OldInputField(prefix="Answer:", desc="${answer}"),
        "eq_format_difference": finalized == dspy.OldInputField(prefix="Answer:", desc="${answer}", format="json"),
        "output_repr": repr(output),
    }


def probe_reasoning_configuration():
    from dspy.clients.lm import _is_openai_reasoning_model

    models = [
        "gpt-5",
        "openai/gpt-5",
        "gpt-5.6-luna",
        "gpt-5-chat",
        "gpt-5.1-chat",
        "gpt-5.6-chat",
        "gpt-5.",
        "gpt-5x",
        "o1",
        "o3-mini",
        "o4-nano",
        "o5-pro",
        "o1-2024-12-17",
        "o1-mini-2024-09-12",
        "o1-mini-nano",
        "o2",
        "openai/o3-mini",
        "O3-MINI",
        "gpt-4o",
        "azure/gpt-5",
    ]
    rows = [{"model": model, "reasoning": _is_openai_reasoning_model(model)} for model in models]
    validation_rows = []
    for model, temperature, max_tokens in [
        ("gpt-5", 0.5, 16000),
        ("gpt-5", 1.0, 100),
        ("gpt-5", 0.0, 100),
        ("gpt-5", 0.0, 16000),
        ("gpt-5", None, None),
        ("gpt-5-chat", 0.5, 100),
        ("gpt-4o", 0.5, 100),
    ]:
        kwargs = {"model": model, "api_key": "sk-test"}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        invalid = False
        try:
            dspy.LM(**kwargs)
        except dspy.LMConfigurationError:
            invalid = True
        validation_rows.append(
            {
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "invalid": invalid,
            }
        )
    return {"models": rows, "validation": validation_rows}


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
        "old_fields": probe_old_fields(),
        "reasoning_configuration": probe_reasoning_configuration(),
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
        print("ok: DSPy 3.5.1 runtime APIs oracle matched (FinalOutput, Provider, logging, litellm, ReActV2, legacy fields, reasoning configuration)")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
