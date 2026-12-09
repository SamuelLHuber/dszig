"""Seeded end-to-end module/optimizer differential fuzzing against DSPy 3.5.0.

The receipt carries both the generated scripted completions and the actual DSPy
outcome. The Zig consumer executes the same script through public DSZig APIs;
neither side hard-codes the expected result.
"""

import argparse
import collections
import contextlib
import hashlib
import inspect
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

INSTRUCTION_PROFILES = [
    "Answer precisely.",
    "\n   \n  Answer precisely.\n\tUse exact fields.\n",
    " \nfoo",
    "\tAnswer with tabs\n        nested indent\n\n",
    "雪😀\n  Unicode instructions\n\tTabbed continuation",
]



def canonical_execution_error(value):
    prefix = "Execution error in "
    if not value.startswith(prefix) or ":" not in value[len(prefix):]:
        return value
    end = value.index(":", len(prefix)) + 1
    # ReAct's own submit validation is a cross-language semantic failure even
    # though Python formats it with traceback frames and Zig exposes the error
    # enum name. Preserve that exact category; genuinely arbitrary Python tool
    # tracebacks remain canonicalized below.
    if value.endswith(": ToolFailed"):
        return value[:end] + " <execution-error>"
    if "Traceback (most recent call last)" not in value:
        return value
    if "ValueError: Missing required final output field(s): answer" in value:
        return value[:end] + " InvalidArguments"
    return value[:end] + " <execution-error>"

def canonical(value):
    """Lossless, insertion-order-preserving comparison form for public values."""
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
        return ["string", canonical_execution_error(value)]
    if isinstance(value, (list, tuple)):
        return ["array", [canonical(item) for item in value]]
    if isinstance(value, dict):
        return ["object", [[canonical(key), canonical(item)] for key, item in value.items()]]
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


def optimizer_error(exc):
    if type(exc) is Exception and str(exc) == "Execution cancelled due to errors or interruption.":
        return "execution_canceled"
    if isinstance(exc, IndexError) and str(exc) == "list index out of range":
        return "no_candidates"
    return error_outcome(exc)


def module_error(exc):
    if isinstance(exc, ValueError):
        text = str(exc)
        if text.startswith("ReAct failed to produce final outputs after") and text.endswith("no submit call."):
            return "react_no_submit"
        if text.startswith("ReAct failed to produce final outputs after") and "submit failed." in text:
            return "react_submit_failed"
    if isinstance(exc, AssertionError) and "doesn't match the expected number M" in str(exc):
        return "attempt_count_mismatch"
    if isinstance(exc, KeyError) and exc.args == ("answer",):
        return "missing_field"
    return error_outcome(exc)


def hash_part(hasher, text):
    data = text.encode("utf-8")
    hasher.update(len(data).to_bytes(8, "big"))
    hasher.update(data)


def hash_observed_content(hasher, content):
    prefix = "[error] "
    if content.startswith(prefix + "Execution error in "):
        hash_part(hasher, prefix + canonical_execution_error(content[len(prefix):]))
    else:
        hash_part(hasher, content)


def fingerprint_messages(messages):
    """Exact length-delimited digest of the text/native-tool prompt boundary."""
    hasher = hashlib.sha256()
    for message in messages:
        allowed = {"role", "content", "tool_calls", "tool_call_id"}
        if not set(message) <= allowed or not isinstance(message.get("content"), str):
            raise RuntimeError(f"module fuzz expected simple text/tool messages, got {message!r}")
        hash_part(hasher, "role")
        hash_part(hasher, message["role"])
        hash_part(hasher, "content")
        hash_observed_content(hasher, message["content"])
        if "tool_call_id" in message:
            hash_part(hasher, "tool_call_id")
            hash_part(hasher, message["tool_call_id"])
        if "tool_calls" in message:
            hash_part(hasher, "tool_calls")
            hasher.update(len(message["tool_calls"]).to_bytes(8, "big"))
            for call in message["tool_calls"]:
                function = call["function"]
                hash_part(hasher, call["id"])
                hash_part(hasher, call["type"])
                hash_part(hasher, function["name"])
                hash_part(hasher, function["arguments"])
    return hasher.hexdigest()


_active_case = None


def record_lm_call(lm, request, text):
    messages = ref.messages_for(request)
    lm.calls.append({"messages": messages, "completion": text})
    if _active_case is not None:
        _active_case["_request_messages"].append(messages)


class ScriptedLM(ref.ReferenceLM):
    def __init__(self, responses):
        super().__init__(model="mock/module-fuzz", model_type="chat", temperature=0.0, cache=False)
        self.responses = iter(responses)
        self.calls = []

    def complete(self, request):
        text = next(self.responses)
        record_lm_call(self, request, text)
        return ref.text_response(self.model, text)


class CoproDirectedLM(ref.ReferenceLM):
    """Generate role-appropriate completions while recording the exact stream.

    COPRO interleaves instruction-proposal and task-evaluation calls. Seeded
    directed generation keeps enough streams valid to reach deep optimizer
    behavior; the recorded stream is then fixed before DSZig consumes it.
    """

    def __init__(self, rng, mutation_percent=28):
        super().__init__(model="mock/copro-directed-fuzz", model_type="chat", temperature=0.0, cache=False)
        self.rng = rng
        self.mutation_percent = mutation_percent
        self.calls = []

    def complete(self, request):
        prompt = "\n".join(str(message.get("content", "")) for message in ref.messages_for(request))
        if "proposed_instruction" in prompt:
            instructions = ["Answer with the exact fact.", "Use only the supplied context.", "Be precise and concise."]
            prefixes = ["Answer:", "Answer exactly:", "Final answer:"]
            instruction = instructions[self.rng.randrange(len(instructions))]
            prefix = prefixes[self.rng.randrange(len(prefixes))]
            text = f"<proposed_instruction>\n{instruction}\n</proposed_instruction>"
            if "proposed_prefix_for_output_field" in prompt:
                text += f"\n\n<proposed_prefix_for_output_field>\n{prefix}\n</proposed_prefix_for_output_field>"
        else:
            correct = "Paris"
            if "highest mountain" in prompt:
                correct = "Everest"
            elif "largest ocean" in prompt:
                correct = "Pacific"
            answer = correct if self.rng.randrange(100) < 76 else self.rng.choice(["unknown", "Munich", correct + " perhaps"])
            text = f"<answer>\n{answer}\n</answer>"
        if self.rng.randrange(100) < self.mutation_percent:
            _, text = af.mutate_generic(text, self.rng)
        record_lm_call(self, request, text)
        return ref.text_response(self.model, text)


class SimbaDirectedLM(CoproDirectedLM):
    """SIMBA-aware directed stream with rollout-dependent quality differences."""

    def complete(self, request):
        prompt = "\n".join(str(message.get("content", "")) for message in ref.messages_for(request))
        if "module_advice" in prompt:
            text = ("<discussion>\nUse the more reliable run.\n</discussion>\n\n"
                    "<module_advice>\n<self>\nAnswer with the exact fact.\n</self>\n</module_advice>")
        elif "proposed_instruction" in prompt:
            return super().complete(request)
        else:
            correct = "Paris"
            if "highest mountain" in prompt:
                correct = "Everest"
            elif "largest ocean" in prompt:
                correct = "Pacific"
            good_percent = 76
            rollout = ref.rollout_id(self)
            if isinstance(rollout, int) and rollout % 2 == 1:
                good_percent = 28
            if "Answer with the exact fact." in prompt:
                good_percent = 100
            answer = correct if self.rng.randrange(100) < good_percent else self.rng.choice(["unknown", "Munich", correct + " perhaps"])
            text = f"<answer>\n{answer}\n</answer>"
        if self.rng.randrange(100) < self.mutation_percent:
            _, text = af.mutate_generic(text, self.rng)
        record_lm_call(self, request, text)
        return ref.text_response(self.model, text)


class GepaDirectedLM(CoproDirectedLM):
    """GEPA-aware directed stream with JSON reflection proposals."""

    instructions = ["Answer with the exact fact.", "Use the context and answer only the fact.", "Be precise and concise."]

    def complete(self, request):
        prompt = "\n".join(str(message.get("content", "")) for message in ref.messages_for(request))
        if "new_instruction" in prompt:
            instruction = self.instructions[self.rng.randrange(len(self.instructions))]
            text = json.dumps({"new_instruction": instruction}, ensure_ascii=False)
        elif "proposed_instruction" in prompt:
            return super().complete(request)
        else:
            correct = "Paris"
            if "highest mountain" in prompt:
                correct = "Everest"
            elif "largest ocean" in prompt:
                correct = "Pacific"
            good_percent = 68
            if any(instruction in prompt for instruction in self.instructions):
                good_percent = 100
            answer = correct if self.rng.randrange(100) < good_percent else self.rng.choice(["unknown", "Munich", correct + " perhaps"])
            text = f"<answer>\n{answer}\n</answer>"
        if self.rng.randrange(100) < self.mutation_percent:
            _, text = af.mutate_generic(text, self.rng)
        record_lm_call(self, request, text)
        return ref.text_response(self.model, text)


def configure(lm, adapter_name=None):
    # `None` is the fixed implicit XML default used by the native consumer.
    # Unlike bare XMLAdapter(), DSPy's implicit default enables native function
    # calling. Make it explicit so one generated case cannot inherit whatever
    # adapter a prior case installed in this Python process.
    adapter = ADAPTERS[adapter_name]() if adapter_name else dspy.XMLAdapter(use_native_function_calling=True)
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
        signature = ref.Typed.with_instructions(case["instructions"]) if "instructions" in case else ref.Typed
        program = dspy.Predict(signature)
        if case.get("state_roundtrip"):
            program.load_state(program.dump_state())
        pred = program(**TYPED_INPUT)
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


def explode(value: str) -> str:
    raise RuntimeError("boom")


def react_call(name, args, call_id=None):
    return {"name": name, "args": args, **({"id": call_id} if call_id is not None else {})}


def react_turn(thought, calls):
    return (f"<next_thought>\n{thought}\n</next_thought>\n\n<tool_calls>\n"
            + json.dumps({"tool_calls": calls}, ensure_ascii=False) + "\n</tool_calls>")


SUBMIT = react_call("submit", {"answer": "1969"})


def react_script(rng, force_execution_error=False):
    mode = rng.randrange(9)
    submit = react_turn("Done", [SUBMIT])
    search_turn = react_turn("Search first", [react_call("search", {"query": "moon landing"})])
    add_turn = react_turn("Add one", [react_call("add", {"a": 1969, "b": 1})])
    explode_turn = react_turn("Exercise an execution error", [react_call("explode", {"value": "boom"})])
    if force_execution_error:
        rows = [search_turn, explode_turn, submit]
    elif mode == 0:
        rows = [submit]
    elif mode == 1:
        rows = [search_turn, submit]
    elif mode == 2:
        rows = [search_turn, explode_turn if rng.randrange(2) == 0 else add_turn, submit]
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
        agent = dspy.ReAct("question -> answer", tools=[search, add, explode], max_iters=case["max_iters"])
        pred = agent(question=REACT_QUESTION)
        value = {
            "outputs": serialize_object(module_prediction_value(pred)),
            "history": serialize_object(pred.history),
            "termination_reason": pred.termination_reason,
        }
        return {"ok": True, "value": canonical(value), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": module_error(exc), "consumed": len(lm.calls)}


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
        return {"ok": False, "error": module_error(exc), "consumed": len(lm.calls)}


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
        return {"ok": False, "error": optimizer_error(exc), "consumed": len(lm.calls), "error_count": optimizer.error_count}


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
        return {"ok": False, "error": optimizer_error(exc), "consumed": len(lm.calls)}


def optimizer_artifact(compiled):
    artifact = serialize_object(compiled.dump_state(json_mode=True))
    artifact["metadata"] = {"dependency_versions": {"python": "3.11", "dspy": "3.5.0", "cloudpickle": "3.1"}}
    return artifact


def run_copro(case):
    rng = random.Random(case["directed_seed"])
    lm = CoproDirectedLM(rng)
    configure(lm, None)
    trainset = [dspy.Example(context=context, question=question, answer=answer).with_inputs("context", "question")
                for context, question, answer in BOOTSTRAP_ROWS]
    optimizer = dspy.COPRO(
        metric=bootstrap_metric,
        breadth=case["breadth"],
        depth=case["depth"],
        init_temperature=1.4,
    )
    try:
        with contextlib.redirect_stdout(io.StringIO()), dspy.context(max_errors=case["max_errors"]):
            compiled = optimizer.compile(
                dspy.Predict(ref.QA),
                trainset=trainset,
                eval_kwargs={"num_threads": 1, "display_progress": False},
            )
        candidates = [
            {
                "predictor": 0,
                "instruction": row["instruction"],
                "prefix": row["prefix"],
                "score": row["score"],
                "depth": row["depth"],
            }
            for row in compiled.candidate_programs
        ]
        value = {"artifact": optimizer_artifact(compiled), "candidates": candidates}
        case["completions"] = [row["completion"] for row in lm.calls]
        return {"ok": True, "value": canonical(value), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        case["completions"] = [row["completion"] for row in lm.calls]
        return {"ok": False, "error": optimizer_error(exc), "consumed": len(lm.calls)}


class RecordingMIPROv2(dspy.MIPROv2):
    def _propose_instructions(self, *args, **kwargs):
        self.instruction_candidates = super()._propose_instructions(*args, **kwargs)
        return self.instruction_candidates


def mipro_trial_rows(logs):
    rows = []
    for number in sorted(logs):
        log = logs[number]
        param_keys = [key for key in sorted(log) if key.endswith("_predictor_instruction") or key.endswith("_predictor_demos")]
        rows.append({
            "number": number,
            "params": [log[key] for key in param_keys] if param_keys else None,
            "score": log["full_eval_score"] if "mb_score" not in log else log["mb_score"],
            "full_eval": "mb_score" not in log,
            "total_eval_calls_so_far": log.get("total_eval_calls_so_far", 0),
        })
    return rows


def run_mipro(case):
    rng = random.Random(case["directed_seed"])
    lm = CoproDirectedLM(rng, mutation_percent=case["mutation_percent"])
    configure(lm, None)
    trainset = [dspy.Example(context=context, question=question, answer=answer).with_inputs("context", "question")
                for context, question, answer in BOOTSTRAP_ROWS]
    optimizer = RecordingMIPROv2(
        metric=bootstrap_metric,
        auto=None,
        num_candidates=case["num_candidates"],
        max_bootstrapped_demos=0,
        max_labeled_demos=0,
        num_threads=1,
        max_errors=case["max_errors"],
        seed=case["optimizer_seed"],
    )
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            compiled = optimizer.compile(
                dspy.Predict(ref.QA),
                trainset=trainset,
                valset=trainset,
                num_trials=case["num_trials"],
                minibatch=False,
                program_aware_proposer=False,
                data_aware_proposer=False,
                tip_aware_proposer=False,
                fewshot_aware_proposer=False,
            )
        value = {
            "artifact": optimizer_artifact(compiled),
            "instructions": [list(optimizer.instruction_candidates[index]) for index in sorted(optimizer.instruction_candidates)],
            "trials": mipro_trial_rows(compiled.trial_logs),
            "candidates": [row["score"] for row in compiled.candidate_programs],
        }
        case["completions"] = [row["completion"] for row in lm.calls]
        return {"ok": True, "value": canonical(value), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        case["completions"] = [row["completion"] for row in lm.calls]
        return {"ok": False, "error": optimizer_error(exc), "consumed": len(lm.calls)}


def simba_metric(example, pred, trace=None):
    return float(bootstrap_metric(example, pred, trace))


def run_simba(case):
    rng = random.Random(case["directed_seed"])
    lm = SimbaDirectedLM(rng, mutation_percent=case["mutation_percent"])
    configure(lm, None)
    trainset = [dspy.Example(context=context, question=question, answer=answer).with_inputs("context", "question")
                for context, question, answer in BOOTSTRAP_ROWS]
    optimizer = dspy.SIMBA(
        metric=simba_metric,
        bsize=case["bsize"],
        num_candidates=case["num_candidates"],
        max_steps=case["max_steps"],
        max_demos=case["max_demos"],
        num_threads=1,
    )
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            compiled = optimizer.compile(dspy.Predict(ref.QA), trainset=trainset, seed=case["optimizer_seed"])
        value = {
            "artifact": optimizer_artifact(compiled),
            "scores": [row["score"] for row in compiled.candidate_programs],
            "train_scores": [compiled.trial_logs[index].get("train_score") for index in sorted(compiled.trial_logs)],
        }
        case["completions"] = [row["completion"] for row in lm.calls]
        return {"ok": True, "value": canonical(value), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        case["completions"] = [row["completion"] for row in lm.calls]
        return {"ok": False, "error": optimizer_error(exc), "consumed": len(lm.calls)}


def gepa_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    score = float(bootstrap_metric(gold, pred, trace))
    if pred_name is None or score:
        return score
    return dspy.Prediction(score=score, feedback=f"Expected {gold.answer}.")


def run_gepa(case):
    rng = random.Random(case["directed_seed"])
    lm = GepaDirectedLM(rng, mutation_percent=case["mutation_percent"])
    configure(lm, None)
    trainset = [dspy.Example(context=context, question=question, answer=answer).with_inputs("context", "question")
                for context, question, answer in BOOTSTRAP_ROWS]
    try:
        optimizer = dspy.GEPA(
            metric=gepa_metric,
            max_metric_calls=case["max_metric_calls"],
            reflection_lm=lm,
            num_threads=1,
            seed=case["optimizer_seed"],
            reflection_minibatch_size=2,
            use_merge=case["use_merge"],
            track_stats=True,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            compiled = optimizer.compile(dspy.Predict(ref.QA), trainset=trainset, valset=trainset)
        details = compiled.detailed_results
        value = {
            "artifact": optimizer_artifact(compiled),
            "instructions": [[predictor.signature.instructions for _, predictor in candidate.named_predictors()] for candidate in details.candidates],
            "scores": list(details.val_aggregate_scores),
            "best_idx": details.best_idx,
            "total_metric_calls": details.total_metric_calls,
            "num_full_val_evals": details.num_full_val_evals,
        }
        case["completions"] = [row["completion"] for row in lm.calls]
        return {"ok": True, "value": canonical(value), "consumed": len(lm.calls)}
    except Exception as exc:  # noqa: BLE001
        case["completions"] = [row["completion"] for row in lm.calls]
        return {"ok": False, "error": optimizer_error(exc), "consumed": len(lm.calls)}


RUNNERS = {
    "predict": run_predict,
    "cot": run_cot,
    "react": run_react,
    "best_of_n": run_best_of_n,
    "refine": run_refine,
    "multichain": run_multichain,
    "bootstrap": run_bootstrap,
    "random_search": run_random_search,
    "copro": run_copro,
    "mipro": run_mipro,
    "simba": run_simba,
    "gepa": run_gepa,
}


def make_case(kind, seed_value, index, rng):
    if kind == "predict":
        adapter = rng.choice(["xml", "chat", "json"])
        mutation, completion = mutate_typed(typed_completion(adapter), adapter, rng)
        completions = [completion, typed_completion("json")]
        extra = {"adapter": adapter, "mutation": mutation}
        if (seed_value + index) % 4 != 0:
            extra["instructions"] = INSTRUCTION_PROFILES[(seed_value * 2 + index) % len(INSTRUCTION_PROFILES)]
            extra["state_roundtrip"] = (seed_value + index) % 2 == 0
    elif kind == "cot":
        adapter = rng.choice(["xml", "chat", "json"])
        mutation, completion = mutate_cot(cot_completion(adapter), adapter, rng)
        completions = [completion, cot_completion("json")]
        extra = {"adapter": adapter, "mutation": mutation}
    elif kind == "react":
        completions = react_script(rng, force_execution_error=(seed_value + index) % 5 == 0)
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
    elif kind == "copro":
        completions = []
        extra = {
            "adapter": "xml",
            "mutation": "directed_copro_stream",
            "directed_seed": rng.getrandbits(63),
            "breadth": rng.choice([2, 3]),
            "depth": rng.choice([0, 1, 2]),
            "max_errors": rng.choice([0, 1, 10]),
        }
    elif kind == "mipro":
        completions = []
        extra = {
            "adapter": "xml",
            "mutation": "directed_mipro_stream",
            "directed_seed": rng.getrandbits(63),
            "mutation_percent": rng.choice([0, 10, 25]),
            "num_candidates": 2,
            "num_trials": rng.choice([1, 2, 3]),
            "optimizer_seed": rng.choice([0, 1, 9]),
            "max_errors": rng.choice([0, 1, 10]),
        }
    elif kind == "simba":
        completions = []
        extra = {
            "adapter": "xml",
            "mutation": "directed_simba_stream",
            "directed_seed": rng.getrandbits(63),
            "mutation_percent": rng.choice([0, 10, 25]),
            "bsize": rng.choice([2, 3]),
            "num_candidates": rng.choice([2, 3]),
            "max_steps": rng.choice([0, 1, 2]),
            "max_demos": rng.choice([0, 1]),
            "optimizer_seed": rng.choice([0, 1, 9]),
        }
    elif kind == "gepa":
        completions = []
        extra = {
            "adapter": "xml",
            "mutation": "directed_gepa_stream",
            "directed_seed": rng.getrandbits(63),
            "mutation_percent": rng.choice([0, 10, 25]),
            "max_metric_calls": rng.choice([8, 12, 16]),
            "optimizer_seed": rng.choice([0, 1, 9]),
            "use_merge": rng.choice([False, True]),
        }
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
    global _active_case
    case["_request_messages"] = []
    _active_case = case
    try:
        case["dspy"] = RUNNERS[kind](case)
    finally:
        _active_case = None
    messages = case.pop("_request_messages")
    case["request_hashes"] = [fingerprint_messages(row) for row in messages]
    return case


def generate(args):
    rows = []
    seed_values = [int(part, 0) for part in args.seeds.split(",")]
    kinds = ["predict", "cot", "react", "best_of_n", "refine", "multichain", "bootstrap", "random_search", "copro", "mipro", "simba", "gepa"]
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
        # DSPy feedback prompts inspect Python source. Record the pinned 3.5.0
        # source once so the native harness can supply the same explicit strings.
        "module_code": inspect.getsource(dspy.Predict),
        "reward_code": inspect.getsource(wrapper_reward),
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
        # Adapter parse, ReAct terminal and the stable optimizer/evaluation
        # categories in exact_errors are public cross-language categories. Other
        # Python exception classes are not Zig's public error interface, so those
        # remain broad; consumed calls and request hashes are exact.
        exact_errors = {"adapter_parse", "react_no_submit", "react_submit_failed", "attempt_count_mismatch", "missing_field", "execution_canceled", "no_candidates"}
        same_failure = (not expected["ok"] and not actual.get("ok") and
                        (expected["error"] not in exact_errors or actual.get("error") == expected["error"]))
        same_consumption = actual.get("consumed") == expected["consumed"]
        same_requests = actual.get("request_hashes") == case["request_hashes"]
        same_error_count = ("error_count" not in expected and "error_count" not in actual) or actual.get("error_count") == expected.get("error_count")
        if not ((same_success or same_failure) and same_consumption and same_requests and same_error_count):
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
