"""Seeded end-to-end module/optimizer differential fuzzing against DSPy 3.5.0.

The receipt carries both the generated scripted completions and the actual DSPy
outcome. The Zig consumer executes the same script through public DSZig APIs;
neither side hard-codes the expected result.
"""

import argparse
import collections
import contextlib
import io
import json
import math
import random
import struct
import sys
from pathlib import Path

import dspy
from dspy.predict.predict import serialize_object

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_fuzz as af  # noqa: E402
import reference as ref  # noqa: E402

if dspy.__version__ != "3.5.0":
    raise RuntimeError("This oracle requires DSPy 3.5.0")

ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = {"chat": dspy.ChatAdapter, "json": dspy.JSONAdapter, "xml": dspy.XMLAdapter}
TYPED_INPUT = {"text": "classify 雪😀", "tags": ["alpha", "multi\nline"]}
QA_INPUT = {"context": ["Paris is the capital of France.", "Apollo 11 landed in 1969."], "question": "What is the capital of France?"}
REACT_QUESTION = "When did Apollo 11 land?"


def canonical(value):
    """Lossless, object-order-insensitive comparison form for public values."""
    if value is None:
        return ["null"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        if math.isnan(value):
            return ["float", "nan"]
        if math.isinf(value):
            return ["float", "infinity" if value > 0 else "-infinity"]
        return ["float", struct.pack(">d", value).hex()]
    if isinstance(value, str):
        return ["string", value]
    if isinstance(value, (list, tuple)):
        return ["array", [canonical(item) for item in value]]
    if isinstance(value, dict):
        return ["object", [[canonical(key), canonical(value[key])] for key in sorted(value, key=str)]]
    if type(value).__name__ == "Reasoning" and hasattr(value, "content"):
        return ["string", value.content]
    if hasattr(value, "model_dump"):
        try:
            return canonical(value.model_dump(mode="json"))
        except Exception:  # noqa: BLE001 - fall through to type evidence.
            pass
    return ["type", type(value).__name__, repr(value)]


def error_outcome(exc):
    if isinstance(exc, dspy.AdapterParseError):
        return "adapter_parse"
    return "other:" + type(exc).__name__


class ScriptedLM(ref.ReferenceLM):
    def __init__(self, responses):
        super().__init__(model="mock/module-fuzz", model_type="chat", temperature=0.0, cache=False)
        self.responses = iter(responses)
        self.calls = []

    def complete(self, request):
        text = next(self.responses)
        self.calls.append({"messages": ref.messages_for(request), "completion": text})
        return ref.text_response(self.model, text)


def configure(lm, adapter_name=None):
    # `None` is the fixed XML default used by the native consumer. Make it
    # explicit: `dspy.configure(adapter=None)` would otherwise inherit whatever
    # adapter a prior generated case installed in this Python process.
    adapter = ADAPTERS[adapter_name]() if adapter_name else dspy.XMLAdapter()
    dspy.configure(lm=lm, adapter=adapter)


def typed_values():
    return {"flag": True, "count": 42, "ratio": 0.25, "label": "pos", "items": ["one", "two"]}


def typed_completion(adapter):
    if adapter == "xml":
        return "<flag>\nTrue\n</flag>\n\n<count>\n42\n</count>\n\n<ratio>\n0.25\n</ratio>\n\n<label>\npos\n</label>\n\n<items>\n<item>\none\n</item>\n<item>\ntwo\n</item>\n</items>"
    if adapter == "chat":
        return '[[ ## flag ## ]]\nTrue\n\n[[ ## count ## ]]\n42\n\n[[ ## ratio ## ]]\n0.25\n\n[[ ## label ## ]]\npos\n\n[[ ## items ## ]]\n["one", "two"]\n\n[[ ## completed ## ]]\n'
    return '{\n  "flag": true,\n  "count": 42,\n  "ratio": 0.25,\n  "label": "pos",\n  "items": [\n    "one",\n    "two"\n  ]\n}'


def cot_completion(adapter, answer="Paris", plan="Use the context"):
    if adapter == "xml":
        return f"<plan>\n{plan}\n</plan>\n\n<answer>\n{answer}\n</answer>"
    if adapter == "chat":
        return f"[[ ## plan ## ]]\n{plan}\n\n[[ ## answer ## ]]\n{answer}\n\n[[ ## completed ## ]]"
    return json.dumps({"plan": plan, "answer": answer}, ensure_ascii=False)


def mutate_cot(text, adapter, rng):
    if rng.randrange(100) < 18:
        return "identity", text
    choice = rng.randrange(9)
    if adapter == "chat":
        if choice == 0:
            return "chat_remove_completed", text.replace("[[ ## completed ## ]]", "", 1)
        if choice == 1:
            return "chat_remove_plan", text.replace("[[ ## plan ## ]]", "[[ ## removed ## ]]", 1)
        if choice == 2:
            return "chat_extra_field", text + "\n\n[[ ## unexpected ## ]]\nextra"
    elif adapter == "json":
        if choice == 0:
            return "json_code_fence", "```json\n" + text + "\n```"
        if choice == 1:
            return "json_wrong_answer", text.replace('"answer": "Paris"', '"answer": 42').replace('"answer":"Paris"', '"answer":42')
        if choice == 2:
            return "json_trailing_comma", text.rstrip()[:-1] + ",}"
    else:
        if choice == 0:
            return "xml_mismatch_close", text.replace("</answer>", "</answerx>", 1)
        if choice == 1:
            return "xml_remove_plan_close", text.replace("</plan>", "", 1)
        if choice == 2:
            return "xml_extra_field", text + "\n<unexpected>extra</unexpected>"
    mutation, mutated = af.mutate_generic(text, rng)
    return "cot_" + mutation, mutated


def mutate_typed(text, adapter, rng):
    if rng.randrange(100) < 18:
        return "identity", text
    seed = {"adapter": adapter, "signature": "typed", "completion": text}
    mutated_adapter, mutation, mutated = af.mutate(seed, rng)
    del mutated_adapter  # The module case retains its selected adapter.
    return mutation, mutated


def module_prediction_value(pred):
    return {key: value for key, value in pred.items() if key not in ("history", "termination_reason")}


def run_predict(case):
    lm = ScriptedLM(case["completions"])
    configure(lm, case["adapter"])
    try:
        pred = dspy.Predict(ref.Typed)(**TYPED_INPUT)
        return {"ok": True, "value": canonical(serialize_object(module_prediction_value(pred))), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001 - public failure behavior is evidence.
        return {"ok": False, "error": error_outcome(exc), "consumed": len(lm.calls)}


def run_cot(case):
    lm = ScriptedLM(case["completions"])
    configure(lm, case["adapter"])
    try:
        pred = dspy.ChainOfThought(ref.QA)(**QA_INPUT)
        return {"ok": True, "value": canonical(serialize_object(module_prediction_value(pred))), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": error_outcome(exc), "consumed": len(lm.calls)}


def search(query: str) -> list[str]:
    """Search the corpus.
    Returns passages."""
    return ["Apollo 11 landed on the Moon in 1969.", "multi\nline «x»"]


def add(a: int, b: int = 2) -> int:
    return a + b


def react_call(name, args, call_id=None):
    return {"name": name, "args": args, **({"id": call_id} if call_id is not None else {})}


def react_turn(thought, calls):
    return (f"<next_thought>\n{thought}\n</next_thought>\n\n<tool_calls>\n"
            + json.dumps({"tool_calls": calls}, ensure_ascii=False) + "\n</tool_calls>")


SUBMIT = react_call("submit", {"answer": "1969"})


def react_script(rng):
    mode = rng.randrange(9)
    submit = react_turn("Done", [SUBMIT])
    search_turn = react_turn("Search first", [react_call("search", {"query": "moon landing"})])
    add_turn = react_turn("Add one", [react_call("add", {"a": 1969, "b": 1})])
    if mode == 0:
        rows = [submit]
    elif mode == 1:
        rows = [search_turn, submit]
    elif mode == 2:
        rows = [search_turn, add_turn, submit]
    elif mode == 3:
        rows = ["not XML", "not JSON", submit]
    elif mode == 4:
        rows = [react_turn("Unknown", [react_call("missing", {})]), submit]
    elif mode == 5:
        rows = [react_turn("No call", []), submit]
    elif mode == 6:
        rows = ["not XML", "not JSON", "still not xml", "still not json"]
    elif mode == 7:
        rows = [react_turn("Batch", [react_call("search", {"query": "moon"}, "search-id"), react_call("add", {"a": 1968, "b": 1}, "add-id")]), react_turn("Done", [react_call("submit", {"answer": "1969"}, "submit-id")])]
    else:
        _, mutated = af.mutate_generic(submit, rng)
        rows = [mutated, submit]
    # Fallback parsing and forced submits may consume more than one completion.
    rows.extend([submit, submit, submit])
    return rows


def run_react(case):
    lm = ScriptedLM(case["completions"])
    configure(lm, None)
    try:
        agent = dspy.ReAct("question -> answer", tools=[search, add], max_iters=case["max_iters"])
        pred = agent(question=REACT_QUESTION)
        value = {
            "outputs": serialize_object(module_prediction_value(pred)),
            "termination_reason": pred.termination_reason,
        }
        return {"ok": True, "value": canonical(value), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": error_outcome(exc), "consumed": len(lm.calls)}


def answer_completion(answer):
    return f"<answer>\n{answer}\n</answer>"


def feedback_completion():
    return ("<discussion>\nUse the context directly.\n</discussion>\n\n"
            "<advice>\n{\"self\":\"Answer only with the fact.\"}\n</advice>")


def wrapper_reward(args, pred):
    if pred.answer == "Paris":
        return 1.0
    if "Paris" in pred.answer:
        return 0.8
    if pred.answer:
        return 0.2
    return 0.0


def wrapper_script(rng, count=28):
    answers = ["unknown", "Paris", "Everest", "", "Munich"]
    rows = []
    for index in range(count):
        text = feedback_completion() if index % 7 == 6 else answer_completion(answers[index % len(answers)])
        if rng.randrange(100) < 38:
            _, text = af.mutate_generic(text, rng)
        rows.append(text)
    rows.extend([answer_completion("Paris")] * 8)
    rows.extend([feedback_completion()] * 8)
    return rows


def optional_prediction_value(pred):
    if pred is None:
        return None
    return serialize_object(module_prediction_value(pred))


def wrapper_configuration(case):
    return {
        "N": case["n"],
        "reward_fn": wrapper_reward,
        "threshold": case["threshold"],
        "fail_count": case["fail_count"],
    }


def run_best_of_n(case):
    lm = ScriptedLM(case["completions"])
    configure(lm, None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            wrapper = dspy.BestOfN(dspy.Predict(ref.QA), **wrapper_configuration(case))
            pred = wrapper(**QA_INPUT)
        return {"ok": True, "value": canonical(optional_prediction_value(pred)), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": error_outcome(exc), "consumed": len(lm.calls)}


def run_refine(case):
    lm = ScriptedLM(case["completions"])
    configure(lm, None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            wrapper = dspy.Refine(dspy.Predict(ref.QA), **wrapper_configuration(case))
            pred = wrapper(**QA_INPUT)
        return {"ok": True, "value": canonical(optional_prediction_value(pred)), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": error_outcome(exc), "consumed": len(lm.calls)}


def mcc_completion(answer="Paris", rationale="Use all attempts"):
    return f"<rationale>\n{rationale}\n</rationale>\n\n<answer>\n{answer}\n</answer>"


def mcc_script(rng):
    mutation, text = mutate_cot(mcc_completion(), "xml", rng)
    # `mutate_cot` knows the ChainOfThought plan/answer shape; generic mutations
    # still apply cleanly here, but answer-specific XML mutations are enough for
    # this single-call wrapper because malformed fallback behavior is the target.
    return [text, mcc_completion(rationale="JSON fallback")]


def mcc_rows(rng):
    rows = []
    for index in range(rng.choice([1, 2, 3])):
        row = {}
        if rng.randrange(100) < 88:
            row["answer"] = rng.choice(["Paris", "Lyon", "Paris\nmultiline", "雪😀"])
        if rng.randrange(100) < 70:
            row[rng.choice(["reasoning", "rationale"])] = rng.choice(["because context", "", "multi\nline rationale"])
        rows.append(row)
    return rows


def run_multichain(case):
    lm = ScriptedLM(case["completions"])
    configure(lm, None)
    try:
        compare = dspy.MultiChainComparison(ref.QA, M=2, temperature=0.7)
        pred = compare(completions=case["attempt_rows"], **QA_INPUT)
        return {"ok": True, "value": canonical(serialize_object(module_prediction_value(pred))), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": error_outcome(exc), "consumed": len(lm.calls)}


BOOTSTRAP_ROWS = [
    (["Paris is the capital of France."], "What is the capital of France?", "Paris"),
    (["Everest is the highest mountain."], "What is the highest mountain?", "Everest"),
    (["The Pacific is the largest ocean."], "What is the largest ocean?", "Pacific"),
]


def bootstrap_metric(example, pred, trace=None):
    return example.answer.lower() in pred.answer.lower()


def bootstrap_script(rng, count=7):
    rows = []
    answers = [row[2] for row in BOOTSTRAP_ROWS]
    for index in range(count):
        answer = answers[index % len(answers)]
        if rng.randrange(100) < 24:
            answer = rng.choice(["unknown", "Munich", ""])
        text = cot_completion("xml", answer=answer, plan="Use the context").replace("<plan>\nUse the context\n</plan>\n\n", "")
        if rng.randrange(100) < 32:
            _, text = mutate_cot(text, "xml", rng)
        rows.append(text)
    return rows


def run_bootstrap(case):
    lm = ScriptedLM(case["completions"])
    configure(lm, None)
    trainset = [dspy.Example(context=context, question=question, answer=answer).with_inputs("context", "question")
                for context, question, answer in BOOTSTRAP_ROWS]
    optimizer = dspy.BootstrapFewShot(
        metric=bootstrap_metric,
        max_bootstrapped_demos=2,
        max_labeled_demos=0,
        max_rounds=1,
        max_errors=case["max_errors"],
    )
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            compiled = optimizer.compile(dspy.Predict(ref.QA), trainset=trainset)
        artifact = serialize_object(compiled.dump_state(json_mode=True))
        artifact["metadata"] = {"dependency_versions": {"python": "3.11", "dspy": "3.5.0", "cloudpickle": "3.1"}}
        value = {
            "artifact": artifact,
            "error_count": optimizer.error_count,
        }
        return {"ok": True, "value": canonical(value), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": error_outcome(exc), "consumed": len(lm.calls), "error_count": optimizer.error_count}


def run_random_search(case):
    lm = ScriptedLM(case["completions"])
    configure(lm, None)
    trainset = [dspy.Example(context=context, question=question, answer=answer).with_inputs("context", "question")
                for context, question, answer in BOOTSTRAP_ROWS]
    optimizer = dspy.BootstrapFewShotWithRandomSearch(
        metric=bootstrap_metric,
        max_bootstrapped_demos=2,
        max_labeled_demos=0,
        max_rounds=1,
        num_candidate_programs=1,
        # A shared scripted stream is order-sensitive; serial evaluation
        # removes thread-scheduling nondeterminism without changing DSPy semantics.
        num_threads=1,
        max_errors=case["max_errors"],
    )
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            compiled = optimizer.compile(dspy.Predict(ref.QA), trainset=trainset, valset=trainset[:2], restrict=[0], labeled_sample=True)
        artifact = serialize_object(compiled.dump_state(json_mode=True))
        artifact["metadata"] = {"dependency_versions": {"python": "3.11", "dspy": "3.5.0", "cloudpickle": "3.1"}}
        candidates = [
            {
                "seed": row["seed"],
                "score": row["score"],
                # Native metrics are binary64 scores; DSPy may retain the metric's
                # original bool in per-example subscores. Compare numeric truth.
                "subscores": [float(item) if isinstance(item, bool) else item for item in row["subscores"]],
            }
            for row in compiled.candidate_programs
        ]
        return {"ok": True, "value": canonical({"artifact": artifact, "candidates": candidates}), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": error_outcome(exc), "consumed": len(lm.calls)}


RUNNERS = {
    "predict": run_predict,
    "cot": run_cot,
    "react": run_react,
    "best_of_n": run_best_of_n,
    "refine": run_refine,
    "multichain": run_multichain,
    "bootstrap": run_bootstrap,
    "random_search": run_random_search,
}


def make_case(kind, seed_value, index, rng):
    if kind == "predict":
        adapter = rng.choice(["xml", "chat", "json"])
        mutation, completion = mutate_typed(typed_completion(adapter), adapter, rng)
        completions = [completion, typed_completion("json")]
        extra = {"adapter": adapter, "mutation": mutation}
    elif kind == "cot":
        adapter = rng.choice(["xml", "chat", "json"])
        mutation, completion = mutate_cot(cot_completion(adapter), adapter, rng)
        completions = [completion, cot_completion("json")]
        extra = {"adapter": adapter, "mutation": mutation}
    elif kind == "react":
        completions = react_script(rng)
        extra = {"adapter": "xml", "mutation": "scripted_turns", "max_iters": rng.choice([0, 1, 2, 3])}
    elif kind in ("best_of_n", "refine"):
        completions = wrapper_script(rng)
        extra = {
            "adapter": "xml",
            "mutation": "scripted_wrapper_stream",
            "n": rng.choice([0, 1, 2, 3, 4]),
            "threshold": rng.choice([0.2, 1.0, 2.0]),
            "fail_count": rng.choice([None, -1, 0, 1, 3]),
        }
    elif kind == "multichain":
        completions = mcc_script(rng)
        extra = {"adapter": "xml", "mutation": "scripted_comparison_stream", "attempt_rows": mcc_rows(rng)}
    elif kind == "bootstrap":
        completions = bootstrap_script(rng)
        extra = {"adapter": "xml", "mutation": "scripted_bootstrap_stream", "max_errors": rng.choice([0, 1, 10])}
    else:
        completions = bootstrap_script(rng, 32)
        extra = {"adapter": "xml", "mutation": "scripted_random_search_stream", "max_errors": rng.choice([0, 1, 10])}
    case = {
        "id": f"{seed_value}/{index}/{kind}",
        "seed": seed_value,
        "case_index": index,
        "kind": kind,
        "completions": completions,
        **extra,
    }
    case["dspy"] = RUNNERS[kind](case)
    return case


def generate(args):
    rows = []
    seed_values = [int(part, 0) for part in args.seeds.split(",")]
    kinds = ["predict", "cot", "react", "best_of_n", "refine", "multichain", "bootstrap", "random_search"]
    for seed_value in seed_values:
        rng = random.Random(seed_value)
        for index in range(args.cases):
            for kind in kinds:
                rows.append(make_case(kind, seed_value, index, rng))
    receipt = {
        "format": "dszig-module-fuzz-v1",
        "dspy": dspy.__version__,
        "cases_per_seed_per_kind": args.cases,
        "seeds": seed_values,
        "kinds": kinds,
        "cases": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=True, indent=2) + "\n", encoding="utf-8")
    successes = sum(1 for row in rows if row["dspy"]["ok"])
    print(f"generated {len(rows)} module/optimizer cases ({successes} DSPy successes)")


def compare(args):
    source = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    native = json.loads(Path(args.native).read_text(encoding="utf-8"))
    if source.get("format") != "dszig-module-fuzz-v1" or native.get("format") != "dszig-module-fuzz-native-v1":
        raise RuntimeError("incompatible module fuzz receipts")
    native_ids = [row["id"] for row in native["rows"]]
    counts = collections.Counter(native_ids)
    duplicate_ids = sorted(row_id for row_id, count in counts.items() if count > 1)
    native_rows = {row["id"]: row for row in native["rows"]}
    source_ids = {case["id"] for case in source["cases"]}
    extra_ids = sorted(row_id for row_id in native_rows if row_id not in source_ids)
    mismatches = []
    missing = []
    for case in source["cases"]:
        row = native_rows.get(case["id"])
        if row is None:
            missing.append(case["id"])
            continue
        expected = case["dspy"]
        actual = row["outcome"]
        same_success = expected["ok"] and actual.get("ok") and canonical(actual.get("value")) == expected["value"]
        # Python exception classes are not Zig's public error interface. At this
        # layer failure equality is broad, but the consumed-call count is exact.
        same_failure = not expected["ok"] and not actual.get("ok")
        same_consumption = actual.get("consumed") == expected["consumed"]
        if not ((same_success or same_failure) and same_consumption):
            mismatches.append({"case": case, "native": actual})
    total = len(source["cases"])
    if missing or mismatches or extra_ids or duplicate_ids:
        report = {"missing": missing, "extra_ids": extra_ids, "duplicate_ids": duplicate_ids,
                  "mismatch_count": len(mismatches), "mismatches": mismatches[:100]}
        mismatch_path = ROOT / "zig-out" / "module_fuzz_mismatches.json"
        mismatch_path.parent.mkdir(parents=True, exist_ok=True)
        mismatch_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=True) + "\n", encoding="utf-8")
        print(f"module fuzz: {len(mismatches)} mismatches, {len(missing)} missing, "
              f"{len(extra_ids)} extra, {len(duplicate_ids)} duplicate IDs of {total}; details: {mismatch_path}")
        return 1
    successes = sum(1 for case in source["cases"] if case["dspy"]["ok"])
    failures = total - successes
    print(f"ok: DSZig matched DSPy module/optimizer outcomes for {total} seeded scripted-stream cases "
          f"({successes} successes, {failures} failures)")
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("output")
    gen.add_argument("--cases", type=int, default=100)
    gen.add_argument("--seeds", default="0,1")
    comp = sub.add_parser("compare")
    comp.add_argument("receipt")
    comp.add_argument("native")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
        return 0
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
