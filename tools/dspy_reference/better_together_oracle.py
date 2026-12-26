#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.1 `dspy.BetterTogether` against DSZig.

Drives scripted BetterTogether compiles through real DSPy with a launch/kill-stubbed
DummyLM, projects candidate programs and winner selection to a canonical shape, then
asks the Zig consumer to replay the identical completions and compare inside the
consumer process.
"""

import json
import pathlib
import subprocess
import sys
import tempfile

import dspy
from dspy.utils import DummyLM


class StubLM(DummyLM):
    def launch(self):
        pass

    def kill(self):
        pass


class QA(dspy.Signature):
    """Answer questions."""
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


def metric(ex, pred, trace=None):
    return ex.answer == pred.answer


def project_program(program):
    demos = program.predictors()[0].demos
    return {"demos": [[d.question, d.answer] for d in demos]}


def project(compiled):
    return {
        "candidates": [
            {
                "strategy": c["strategy"],
                "score": c["score"],
                "program": project_program(c["program"]),
            }
            for c in compiled.candidate_programs
        ],
        "final": project_program(compiled),
    }


def make_program(lm):
    program = dspy.Predict(QA)
    program.set_lm(lm)
    return program


def trainset():
    return [dspy.Example(question=f"q{i}", answer="4").with_inputs("question") for i in range(6)]


def valset():
    return [
        dspy.Example(question="vq0", answer="4").with_inputs("question"),
        dspy.Example(question="vq1", answer="4").with_inputs("question"),
    ]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: better_together_oracle.py <consumer-binary>")
    consumer = sys.argv[1]

    scenarios = []

    def run(name, responses, compile_kwargs):
        lm = StubLM(responses)
        dspy.configure(lm=lm)
        bt = dspy.BetterTogether(metric, w=dspy.LabeledFewShot())
        # Serial candidate evaluation: parallel validation would make scripted
        # completion assignment a thread race (same flake class as bootstrap_trace).
        compiled = bt.compile(make_program(lm), trainset=trainset(), seed=0, num_threads=1, **compile_kwargs)
        scenarios.append({
            "name": name,
            "compile": {k: (True if k == "valset" else v) for k, v in compile_kwargs.items()},
            "completions": [h["response"].text for h in lm.history],
            "projection": project(compiled),
        })

    # No validation: every candidate scores None; the latest candidate wins.
    run("no_validation_latest", [{"answer": "4"}] * 60, {"valset_ratio": 0, "strategy": "w"})

    # Validation: baseline answers wrong, optimized answers right -> optimized wins.
    run("validation_picks_optimized", [{"answer": "x"}] * 2 + [{"answer": "4"}] * 30, {"valset": valset(), "strategy": "w"})

    # Validation inverse: baseline right, optimized wrong -> baseline wins.
    run("validation_keeps_baseline", [{"answer": "4"}] * 2 + [{"answer": "x"}] * 30, {"valset": valset(), "strategy": "w"})

    # Two weight steps: candidate count and strategy prefix strings.
    run("multi_step", [{"answer": "4"}] * 60, {"valset": valset(), "strategy": "w -> w"})

    with tempfile.TemporaryDirectory() as td:
        oracle_path = pathlib.Path(td) / "oracle.json"
        oracle_path.write_text(json.dumps({"scenarios": scenarios}, indent=1), encoding="utf-8")

        proc = subprocess.run([consumer, str(oracle_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout[-4000:])
            sys.stderr.write(proc.stderr[-4000:])
            raise SystemExit(proc.returncode)
        print(f"ok: DSPy 3.5.1 BetterTogether oracle matched ({len(scenarios)} scenarios)")

        bad = json.loads(oracle_path.read_text(encoding="utf-8"))
        for sc in bad["scenarios"]:
            for cand in sc["projection"]["candidates"]:
                if cand["score"] is not None:
                    cand["score"] += 7.5
                    break
            else:
                continue
            break
        bad_path = pathlib.Path(td) / "oracle_bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        neg = subprocess.run([consumer, str(bad_path)], capture_output=True, text=True)
        if neg.returncode == 0:
            raise SystemExit("negative control failed: consumer accepted corrupted oracle")
        print("ok: negative control rejected corrupted oracle")


if __name__ == "__main__":
    main()
