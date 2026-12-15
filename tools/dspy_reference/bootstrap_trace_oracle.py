#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 `dspy.bootstrap_trace_data` against DSZig.

Drives scripted-LM scenarios through real DSPy, records the exact completion texts
DummyLM produced, projects every TraceData row to a canonical shape, then asks the
Zig consumer to replay the same completions through bootstrapTraceData and compare.
"""

import json
import pathlib
import subprocess
import sys
import tempfile

import dspy
from dspy.utils import DummyLM


class QA(dspy.Signature):
    """Answer questions."""
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


class QA2(dspy.Signature):
    """Answer questions with confidence."""
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()
    confidence: str = dspy.OutputField()


def quiet():
    import logging
    logging.disable(logging.CRITICAL)
    import tqdm
    # tqdm writes to stderr; Evaluate uses it for progress. Silence via monkeypatch-free redirect.


def run(rows_lm, program, dataset, metric, **kwargs):
    dspy.configure(lm=rows_lm)
    kwargs.setdefault("raise_on_error", False)
    # Serial evaluation: the default parallel execution makes scripted completion
    # assignment a thread race, which flaked CI when Python consumed responses in
    # non-dataset order while the Zig side always runs serially.
    kwargs.setdefault("num_threads", 1)
    return dspy.bootstrap_trace_data(program=program, dataset=dataset, metric=metric, **kwargs)


def project_prediction(pred):
    from dspy.teleprompt.bootstrap_trace import FailedPrediction
    if isinstance(pred, FailedPrediction):
        return {
            "kind": "failed",
            "completion_text": pred.completion_text,
            "format_reward": pred.format_reward,
        }
    return {"kind": "success", "fields": {k: pred[k] for k in pred.keys()}}


def project_rows(rows):
    out = []
    for r in rows:
        row = {
            "example_ind": r["example_ind"],
            "inputs": dict(r["example"].inputs()),
            "prediction": project_prediction(r["prediction"]),
            "trace": [],
        }
        if "score" in r:
            row["score"] = r["score"]
        for step in r["trace"]:
            row["trace"].append({
                "inputs": dict(step[1]),
                "outputs": project_prediction(step[2]) if not hasattr(step[2], "keys") or callable(getattr(step[2], "keys", None)) else {"kind": "success", "fields": {k: step[2][k] for k in step[2].keys()}},
            })
        out.append(row)
    return out


def completion_texts(lm):
    texts = []
    for h in lm.history:
        resp = h.get("response")
        text = getattr(resp, "text", None)
        if text is not None:
            texts.append(text)
    return texts


def scenario(name, build):
    return build() | {"name": name}


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: bootstrap_trace_oracle.py <consumer-binary>")
    consumer = sys.argv[1]

    scenarios = []

    def equality_metric(ex, pred, trace=None):
        return ex.answer == pred.answer

    # s1: correct + wrong answers, equality metric.
    def s1():
        lm = DummyLM([{"answer": "4"}, {"answer": "5"}])
        dataset = [
            dspy.Example(question="2+2?", answer="4").with_inputs("question"),
            dspy.Example(question="2+3?", answer="WRONG").with_inputs("question"),
        ]
        rows = run(lm, dspy.Predict(QA), dataset, equality_metric)
        return {"kind": "qa", "metric": "equality", "rows": project_rows(rows), "completions": completion_texts(lm),
                "examples": [{"question": "2+2?", "answer": "4"}, {"question": "2+3?", "answer": "WRONG"}]}
    scenarios.append(scenario("correct_and_wrong", s1))

    # s2: no metric — rows have no score key.
    def s2():
        lm = DummyLM([{"answer": "4"}])
        dataset = [dspy.Example(question="q", answer="4").with_inputs("question")]
        rows = run(lm, dspy.Predict(QA), dataset, None)
        return {"kind": "qa", "metric": "none", "rows": project_rows(rows), "completions": completion_texts(lm),
                "examples": [{"question": "q", "answer": "4"}]}
    scenarios.append(scenario("no_metric", s2))

    # s3: float metric value propagates exactly.
    def s3():
        lm = DummyLM([{"answer": "x"}])
        dataset = [dspy.Example(question="q", answer="4").with_inputs("question")]
        rows = run(lm, dspy.Predict(QA), dataset, lambda a, b, trace=None: 0.25)
        return {"kind": "qa", "metric": "quarter", "rows": project_rows(rows), "completions": completion_texts(lm),
                "examples": [{"question": "q", "answer": "4"}]}
    scenarios.append(scenario("float_metric", s3))

    # s4: missing required output field -> FailedPrediction, capture without raise.
    def s4():
        lm = DummyLM([{"answer": "x"}])
        dataset = [dspy.Example(question="q", answer="4").with_inputs("question")]
        rows = run(lm, dspy.Predict(QA2), dataset, equality_metric, capture_failed_parses=True)
        return {"kind": "qa2", "metric": "equality", "rows": project_rows(rows), "completions": completion_texts(lm),
                "examples": [{"question": "q", "answer": "4"}], "capture_failed_parses": True}
    scenarios.append(scenario("partial_parse_capture", s4))

    # s5: same failure with raise_on_error=True + capture=True — rows still returned.
    def s5():
        lm = DummyLM([{"answer": "x"}])
        dataset = [dspy.Example(question="q", answer="4").with_inputs("question")]
        rows = run(lm, dspy.Predict(QA2), dataset, equality_metric, capture_failed_parses=True, raise_on_error=True)
        return {"kind": "qa2", "metric": "equality", "rows": project_rows(rows), "completions": completion_texts(lm),
                "examples": [{"question": "q", "answer": "4"}], "capture_failed_parses": True, "raise_on_error": True}
    scenarios.append(scenario("capture_with_raise", s5))

    # s6: two chained predictors — trace ordering and per-step inputs/outputs.
    def s6():
        class Chain(dspy.Module):
            def __init__(self):
                super().__init__()
                self.first = dspy.Predict(QA)
                self.second = dspy.Predict(QA)

            def forward(self, question):
                intermediate = self.first(question=question)
                return self.second(question=intermediate.answer)

        lm = DummyLM([{"answer": "mid"}, {"answer": "final"}])
        dataset = [dspy.Example(question="q", answer="final").with_inputs("question")]
        rows = run(lm, Chain(), dataset, equality_metric)
        return {"kind": "chain", "metric": "equality", "rows": project_rows(rows), "completions": completion_texts(lm),
                "examples": [{"question": "q", "answer": "final"}]}
    scenarios.append(scenario("two_predictor_chain", s6))

    # s7: uncaptured parse failure with raise_on_error=False — fallback row semantics.
    def s7():
        lm = DummyLM([{"answer": "x"}])
        dataset = [dspy.Example(question="q", answer="4").with_inputs("question")]
        try:
            rows = run(lm, dspy.Predict(QA2), dataset, equality_metric, capture_failed_parses=False)
            return {"kind": "qa2", "metric": "equality", "rows": project_rows(rows), "completions": completion_texts(lm),
                    "examples": [{"question": "q", "answer": "4"}], "capture_failed_parses": False}
        except Exception as e:
            return {"kind": "qa2", "metric": "equality", "raised": type(e).__name__, "completions": completion_texts(lm),
                    "examples": [{"question": "q", "answer": "4"}], "capture_failed_parses": False}
    scenarios.append(scenario("uncaptured_no_raise", s7))

    with tempfile.TemporaryDirectory() as td:
        oracle_path = pathlib.Path(td) / "oracle.json"
        oracle_path.write_text(json.dumps({"scenarios": scenarios}, indent=1), encoding="utf-8")

        proc = subprocess.run([consumer, str(oracle_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout[-4000:])
            sys.stderr.write(proc.stderr[-4000:])
            raise SystemExit(proc.returncode)
        print(f"ok: DSPy 3.5.0 bootstrap_trace_data oracle matched ({len(scenarios)} scenarios)")

        bad = json.loads(oracle_path.read_text(encoding="utf-8"))
        for sc in bad["scenarios"]:
            if sc.get("rows") and sc["rows"][0].get("score") is not None:
                sc["rows"][0]["score"] = "corrupted"
                break
        bad_path = pathlib.Path(td) / "oracle_bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        neg = subprocess.run([consumer, str(bad_path)], capture_output=True, text=True)
        if neg.returncode == 0:
            raise SystemExit("negative control failed: consumer accepted corrupted oracle")
        print("ok: negative control rejected corrupted oracle")


if __name__ == "__main__":
    main()
