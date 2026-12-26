"""DSPy 3.5.1 oracle for the LLM-as-judge auto-evaluation modules.

Every case executes DSPy with deterministic scripted completions. The Zig
consumer re-executes exactly those completions; both exact prompt transcripts
and public score/pass behavior must match.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import dspy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as ref  # noqa: E402

if dspy.__version__ != "3.5.1":
    raise RuntimeError("This oracle requires DSPy 3.5.1")

ROOT = Path(__file__).resolve().parents[2]


def hash_part(hasher, text):
    data = text.encode("utf-8")
    hasher.update(len(data).to_bytes(8, "big"))
    hasher.update(data)


def fingerprint_messages(messages):
    hasher = hashlib.sha256()
    for message in messages:
        if set(message) != {"role", "content"} or not isinstance(message["content"], str):
            raise RuntimeError(f"auto-evaluation oracle expected simple text messages, got {message!r}")
        hash_part(hasher, "role")
        hash_part(hasher, message["role"])
        hash_part(hasher, "content")
        hash_part(hasher, message["content"])
    return hasher.hexdigest()


class ScriptedLM(ref.ReferenceLM):
    def __init__(self, responses):
        super().__init__(model="mock/auto-evaluation", model_type="chat", temperature=0.0, cache=False)
        self.responses = iter(responses)
        self.calls = []

    def complete(self, request):
        text = next(self.responses)
        messages = ref.messages_for(request)
        self.calls.append({"messages": messages, "completion": text})
        return ref.text_response(self.model, text)


def semantic_completion(case):
    recall, precision = case["recall"], case["precision"]
    if case["decompositional"]:
        return ("<plan>x</plan><ground_truth_key_ideas>g</ground_truth_key_ideas>"
                "<system_response_key_ideas>s</system_response_key_ideas><discussion>d</discussion>"
                f"<recall>{recall}</recall><precision>{precision}</precision>")
    return f"<plan>x</plan><recall>{recall}</recall><precision>{precision}</precision>"


def completeness_completions(case):
    completeness, groundedness = case["completeness"], case["groundedness"]
    return [
        ("<plan>c</plan><ground_truth_key_ideas>g</ground_truth_key_ideas>"
         "<system_response_key_ideas>s</system_response_key_ideas><discussion>d</discussion>"
         f"<completeness>{completeness}</completeness>"),
        ("<plan>g</plan><system_response_claims>c</system_response_claims>"
         f"<discussion>d</discussion><groundedness>{groundedness}</groundedness>"),
    ]


def run_case(case):
    if case.get("malformed"):
        completions = ["<plan>x</plan><recall>0.5</recall>", '{"plan":"x","recall":0.5,"precision":1}']
    else:
        completions = [semantic_completion(case)] if case["metric"] == "semantic" else completeness_completions(case)
    lm = ScriptedLM(completions)
    example = dspy.Example(question=case["question"], response=case["truth"]).with_inputs("question")
    kwargs = {"response": case["response"]}
    if case["context"] is not None:
        kwargs["context"] = case["context"]
    pred = dspy.Prediction(**kwargs)
    with dspy.context(lm=lm):
        if case["metric"] == "semantic":
            metric = dspy.evaluate.SemanticF1(threshold=case["threshold"], decompositional=case["decompositional"])
        else:
            metric = dspy.evaluate.CompleteAndGrounded(threshold=case["threshold"])
        trace = [] if case["trace"] else None
        try:
            result = metric(example, pred, trace=trace)
            value = result.score
            output = {"type": "pass" if isinstance(value, bool) else "score", "value": value}
        except Exception as exc:  # noqa: BLE001 - category comparison is deliberate.
            output = {"type": "error", "value": "adapter_parse" if isinstance(exc, dspy.AdapterParseError) else "other:" + type(exc).__name__}

    # DSPy returns a one-field Prediction. DSZig exposes the same discriminated
    # result directly because Zig has no Python dynamic Prediction type here.
    consumed = [call["completion"] for call in lm.calls]
    if consumed != completions:
        raise RuntimeError(f"DSPy consumed unexpected scripted stream for {case['name']}")
    return {
        **{key: case[key] for key in ("name", "metric", "decompositional", "trace", "threshold", "question", "truth", "response", "context")},
        "completions": completions,
        "output": output,
        "request_hashes": [fingerprint_messages(call["messages"]) for call in lm.calls],
    }


def build_cases():
    question = "Which city? 雪"
    truth = "Paris is the capital.\nFrance is mentioned."
    response = "Paris, plus an unsupported claim 😀"
    return [
        dict(name="semantic-score", metric="semantic", decompositional=False, trace=False, threshold=0.66,
             recall=0.5, precision=1.0, question=question, truth=truth, response=response, context=None),
        dict(name="semantic-pass", metric="semantic", decompositional=False, trace=True, threshold=0.66,
             recall=1.0, precision=1.0, question=question, truth=truth, response=response, context=None),
        dict(name="semantic-decompositional-clamped", metric="semantic", decompositional=True, trace=False, threshold=0.2,
             recall=1.25, precision=-0.25, question=question, truth=truth, response=response, context=None),
        dict(name="semantic-decompositional-pass", metric="semantic", decompositional=True, trace=True, threshold=0.3,
             recall=0.4, precision=0.2, question=question, truth=truth, response=response, context=None),
        dict(name="complete-list-context", metric="complete", decompositional=False, trace=False, threshold=0.66,
             completeness=0.5, groundedness=1.0, question=question, truth=truth, response=response,
             context=["alpha", "line two\nβ", ""]),
        dict(name="complete-string-context-pass", metric="complete", decompositional=False, trace=True, threshold=0.66,
             completeness=1.0, groundedness=1.0, question=question, truth=truth, response=response,
             context="raw retrieved context"),
        dict(name="complete-empty-list-context", metric="complete", decompositional=False, trace=False, threshold=0.66,
             completeness=0.25, groundedness=0.75, question=question, truth=truth, response=response,
             context=[]),
        dict(name="complete-single-multiline-context", metric="complete", decompositional=False, trace=False, threshold=0.66,
             completeness=0.75, groundedness=0.25, question=question, truth=truth, response=response,
             context=["one\ntwo"]),
        dict(name="complete-angle-marker-context", metric="complete", decompositional=False, trace=False, threshold=0.66,
             completeness=2.0, groundedness=-1.0, question=question, truth=truth, response=response,
             context=["has « marker", "has » marker"]),
        dict(name="semantic-zero", metric="semantic", decompositional=False, trace=False, threshold=0.66,
             recall=0.0, precision=0.0, question=question, truth=truth, response=response, context=None),
        dict(name="semantic-overclamped", metric="semantic", decompositional=False, trace=True, threshold=0.66,
             recall=2.0, precision=2.0, question=question, truth=truth, response=response, context=None),
        dict(name="semantic-nan-clamps-to-one", metric="semantic", decompositional=False, trace=False, threshold=0.66,
             recall="nan", precision=0.5, question=question, truth=truth, response=response, context=None),
        dict(name="semantic-infinities-clamp", metric="semantic", decompositional=False, trace=False, threshold=0.66,
             recall="inf", precision="-inf", question=question, truth=truth, response=response, context=None),
        dict(name="semantic-adapter-fallback", metric="semantic", decompositional=False, trace=False, threshold=0.66,
             recall=0.5, precision=0.5, malformed=True, question=question, truth=truth, response=response, context=None),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer")
    parser.add_argument("--out")
    args = parser.parse_args()
    fixture = {"format": "dszig-auto-evaluation-v1", "cases": [run_case(case) for case in build_cases()]}
    encoded = json.dumps(fixture, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(encoded + "\n")
    if args.consumer:
        path = ROOT / ".zig-cache" / "auto-evaluation-oracle.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded)
        subprocess.run([args.consumer, str(path)], cwd=ROOT, check=True)
    print(f"auto-evaluation oracle: {len(fixture['cases'])} cases matched")


if __name__ == "__main__":
    main()
