#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 `dspy.teleprompt.reanchor.ReAnchor` against DSZig.

Drives decision-output programs (Noul thresholds, Choice weights, Score cuts)
through real DSPy with scripted evidence completions, records the exact engine
completions, projects the report, fitted fields and engine-call counts to a
canonical shape, then asks the Zig consumer to replay the same scenarios through
reanchor.ReAnchor and compare. Covers both selection directions: candidates that
beat the original are kept, candidates that do not are rolled back (removing an
absent field entry or restoring a configured one).
"""

import json
import logging
import os
import pathlib
import subprocess
import sys
import tempfile

# Never touch the developer's real DSPy cache: the oracle requires a pristine,
# per-scenario cache so engine-call counts are deterministic cross-runtime.
_CACHE_ROOT = tempfile.TemporaryDirectory(prefix="reanchor-oracle-cache-")
os.environ["DSPY_CACHEDIR"] = os.path.join(_CACHE_ROOT.name, "home")

logging.disable(logging.CRITICAL)

import dspy
from dspy.clients import configure_cache
import reference as ref
from dspy.adapters.types.decision import Noul, Choice, Score
from dspy.teleprompt.reanchor import ReAnchor

if dspy.__version__ != "3.5.0":
    raise RuntimeError("This oracle requires DSPy 3.5.0")


class NoulSig(dspy.Signature):
    """Is it yes?"""
    question: str = dspy.InputField()
    answer: Noul = dspy.OutputField(desc="Is it yes?")


Category = Choice[("billing", "Payment issue"), ("technical", "Product bug")]


class ChoiceSig(dspy.Signature):
    """Category."""
    question: str = dspy.InputField()
    answer: Category = dspy.OutputField(desc="Category.")


Rating = Score["poor", "fair", "good"]


class ScoreSig(dspy.Signature):
    """Rating."""
    question: str = dspy.InputField()
    answer: Rating = dspy.OutputField(desc="Rating.")


def make_lm(rules):
    lm = ref.KeywordLM([(n, r, "last_user") for n, r in rules], "<answer>{}</answer>")
    lm.cache = True
    return lm


def noul_metric(example, pred):
    return float(pred.answer.value == example.label)


def choice_metric(example, pred):
    return float(pred.answer.value == example.label)


def score_metric(example, pred):
    return float(pred.answer.level == example.label)


KINDS = {
    "noul": (NoulSig, noul_metric),
    "choice": (ChoiceSig, choice_metric),
    "score": (ScoreSig, score_metric),
}

NOUL_RULES = [
    ["alpha", '<answer>{"noul": 0.1}</answer>'],
    ["bravo", '<answer>{"noul": 0.2}</answer>'],
    ["charlie", '<answer>{"noul": 0.3}</answer>'],
    ["delta", '<answer>{"noul": 0.4}</answer>'],
    ["echo", '<answer>{"noul": 0.6}</answer>'],
    ["foxtrot", '<answer>{"noul": 0.7}</answer>'],
    ["golf", '<answer>{"noul": 0.8}</answer>'],
]

CHOICE_RULES = [
    ["alpha", '<answer>{"probabilities": {"billing": 0.9, "technical": 0.1}, "confidence": 0.5}</answer>'],
    ["bravo", '<answer>{"probabilities": {"billing": 0.7, "technical": 0.3}, "confidence": 0.5}</answer>'],
    ["charlie", '<answer>{"probabilities": {"billing": 0.6, "technical": 0.4}, "confidence": 0.5}</answer>'],
    ["delta", '<answer>{"probabilities": {"billing": 0.55, "technical": 0.45}, "confidence": 0.5}</answer>'],
    ["echo", '<answer>{"probabilities": {"billing": 0.3, "technical": 0.7}, "confidence": 0.5}</answer>'],
    ["foxtrot", '<answer>{"probabilities": {"billing": 0.2, "technical": 0.8}, "confidence": 0.5}</answer>'],
]

SCORE_RULES = [
    ["alpha", '<answer>{"probabilities": {"0": 0.8, "1": 0.2, "2": 0.0}, "confidence": 0.5}</answer>'],
    ["bravo", '<answer>{"probabilities": {"0": 0.5, "1": 0.4, "2": 0.1}, "confidence": 0.5}</answer>'],
    ["charlie", '<answer>{"probabilities": {"0": 0.2, "1": 0.6, "2": 0.2}, "confidence": 0.5}</answer>'],
    ["delta", '<answer>{"probabilities": {"0": 0.1, "1": 0.5, "2": 0.4}, "confidence": 0.5}</answer>'],
    ["echo", '<answer>{"probabilities": {"0": 0.0, "1": 0.3, "2": 0.7}, "confidence": 0.5}</answer>'],
    ["foxtrot", '<answer>{"probabilities": {"0": 0.0, "1": 0.1, "2": 0.9}, "confidence": 0.5}</answer>'],
]

THRESHOLD_RULES = [
    ["q0", '<answer>{"noul": 0.2}</answer>'],
    ["q1", '<answer>{"noul": 0.35}</answer>'],
    ["q2", '<answer>{"noul": 0.4}</answer>'],
    ["q3", '<answer>{"noul": 0.45}</answer>'],
    ["q4", '<answer>{"noul": 0.6}</answer>'],
    ["q5", '<answer>{"noul": 0.7}</answer>'],
    ["q6", '<answer>{"noul": 0.3}</answer>'],
]


def rows(pairs):
    return [{"question": q, "label": label} for q, label in pairs]


def scenario(name, kind, rules, trainset, valset=None, initial_fields=None):
    return {
        "name": name,
        "kind": kind,
        "rules": rules,
        "trainset": trainset,
        "valset": valset,
        "initial_fields": initial_fields,
    }


SCENARIOS = [
    scenario(
        "threshold_fit",
        "noul",
        THRESHOLD_RULES,
        rows([
            ("q0", False), ("q1", True), ("q2", True), ("q3", True),
            ("q4", True), ("q5", True), ("q6", False),
        ]),
    ),
    scenario(
        "unimproved_threshold",
        "noul",
        NOUL_RULES,
        rows([
            ("alpha", True), ("bravo", False), ("charlie", True), ("delta", False),
            ("echo", True), ("foxtrot", False), ("golf", True),
        ]),
    ),
    scenario(
        "fold_refusal_restores_original",
        "noul",
        NOUL_RULES,
        rows([
            ("alpha", False), ("bravo", False), ("charlie", False), ("delta", True),
            ("echo", True), ("foxtrot", True), ("golf", True),
        ]),
        initial_fields={"answer": {"threshold": 0.55}},
    ),
    scenario(
        "choice_weights",
        "choice",
        CHOICE_RULES,
        rows([
            ("alpha", "billing"), ("bravo", "billing"), ("charlie", "technical"),
            ("delta", "technical"), ("echo", "technical"), ("foxtrot", "technical"),
        ]),
        valset=rows([("alpha", "billing"), ("echo", "technical")]),
    ),
    scenario(
        "score_cuts",
        "score",
        SCORE_RULES,
        rows([
            ("alpha", 0), ("bravo", 0), ("charlie", 0),
            ("delta", 1), ("echo", 2), ("foxtrot", 2),
        ]),
    ),
]


def run_scenario(sc):
    signature, metric = KINDS[sc["kind"]]
    lm = make_lm(sc["rules"])
    # A completely fresh cache per scenario: identical requests across scenarios
    # (shared needles) must not leak hits, or engine-call counts diverge from the
    # consumer's fresh-cache replay.
    cache_dir = os.path.join(_CACHE_ROOT.name, sc["name"])
    os.makedirs(cache_dir, exist_ok=True)
    configure_cache(enable_disk_cache=True, enable_memory_cache=True, disk_cache_dir=cache_dir)
    dspy.configure(lm=lm)
    trainset = [dspy.Example(**r).with_inputs("question") for r in sc["trainset"]]
    valset = [dspy.Example(**r).with_inputs("question") for r in sc["valset"]] if sc["valset"] else None
    program = dspy.Predict(signature)
    if sc["initial_fields"]:
        program.fields = sc["initial_fields"]
    opt = ReAnchor(metric=metric, num_threads=1)
    compiled = opt.compile(program, trainset=trainset, valset=valset)
    return {
        "report": opt.report,
        "fields": {k: v for k, v in compiled.fields.items()},
        "engine_calls": len(lm.calls),
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: reanchor_oracle.py <consumer-binary>")
    consumer = sys.argv[1]

    scenarios = []
    for sc in SCENARIOS:
        scenarios.append(sc | {"python": run_scenario(sc)})

    with tempfile.TemporaryDirectory() as td:
        oracle_path = pathlib.Path(td) / "oracle.json"
        oracle_path.write_text(json.dumps({"scenarios": scenarios}, indent=1), encoding="utf-8")

        proc = subprocess.run([consumer, str(oracle_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout[-4000:])
            sys.stderr.write(proc.stderr[-4000:])
            raise SystemExit(proc.returncode)
        print(f"ok: DSPy 3.5.0 ReAnchor oracle matched ({len(scenarios)} scenarios)")

        # Negative control: a corrupted expectation must be rejected.
        bad = json.loads(oracle_path.read_text(encoding="utf-8"))
        bad["scenarios"][0]["python"]["report"]["train_score"] = 0.0001
        bad_path = pathlib.Path(td) / "oracle_bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        proc = subprocess.run([consumer, str(bad_path)], capture_output=True, text=True)
        if proc.returncode == 0:
            raise SystemExit("negative control unexpectedly passed: corrupted train_score accepted")
        print("ok: negative control rejected corrupted expectations")


if __name__ == "__main__":
    main()
