"""Golden callback event order from real DSPy 3.5.0 with a scripted text engine.

Records every `BaseCallback` handler invocation in order: handler name, call
index (call IDs numbered by first start), parent call index (DSPy's
ACTIVE_CALL_ID when the start handler runs) and exception class name.
Usage: uv run --locked gen_callbacks.py [out_dir]
"""

import json
import pathlib
import sys

import dspy
from dspy.utils.callback import ACTIVE_CALL_ID, BaseCallback

import reference as ref

KINDS = ("module", "lm", "adapter_format", "adapter_parse", "tool", "evaluate")


class Log:
    def __init__(self):
        self.events = []
        self.index = {}

    def start(self, label, kind, call_id):
        # Every active callback sees the same ID; the first start numbers it.
        self.index.setdefault(call_id, len(self.index))
        parent = ACTIVE_CALL_ID.get()
        self.events.append({
            "callback": label,
            "handler": f"on_{kind}_start",
            "call": self.index[call_id],
            "parent": None if parent is None else self.index[parent],
            "exception": None,
        })

    def end(self, label, kind, call_id, exception):
        parent = ACTIVE_CALL_ID.get()
        self.events.append({
            "callback": label,
            "handler": f"on_{kind}_end",
            "call": self.index[call_id],
            "parent": None if parent is None else self.index[parent],
            "exception": None if exception is None else type(exception).__name__,
        })


def recorder(log, label):
    handlers = {}
    for kind in KINDS:
        handlers[f"on_{kind}_start"] = (
            lambda kind: lambda self, call_id, instance, inputs: log.start(label, kind, call_id))(kind)
        handlers[f"on_{kind}_end"] = (
            lambda kind: lambda self, call_id, outputs, exception=None: log.end(label, kind, call_id, exception))(kind)
    return type("Recorder", (BaseCallback,), handlers)()


class ScriptedLM(ref.ReferenceLM):
    def __init__(self, answers):
        super().__init__(model="mock/callbacks-3.5", model_type="chat", temperature=0.0, cache=False)
        self.answers = iter(answers)

    def complete(self, request):
        return ref.text_response(self.model, next(self.answers))


def search(query: str) -> list[str]:
    """Search the corpus."""
    return ["Apollo 11 landed on the Moon in 1969."]


def turn(thought, calls):
    return (f"<next_thought>\n{thought}\n</next_thought>\n\n<tool_calls>\n"
            + json.dumps({"tool_calls": calls}) + "\n</tool_calls>")


QUESTION = "When did Apollo 11 land?"


def predict(callbacks):
    dspy.configure(callbacks=callbacks)
    return dspy.Predict("question -> answer")(question=QUESTION)


def chain_of_thought(callbacks):
    dspy.configure(callbacks=callbacks)
    return dspy.ChainOfThought("question -> answer")(question=QUESTION)


def react(callbacks):
    dspy.configure(callbacks=callbacks)
    return dspy.ReAct("question -> answer", tools=[search])(question=QUESTION)


def evaluate(callbacks):
    dspy.configure(callbacks=callbacks)
    devset = [dspy.Example(question=QUESTION, answer="1969").with_inputs("question")] * 2
    # One thread keeps the recorded order deterministic; worker threads inherit ACTIVE_CALL_ID either way.
    evaluator = dspy.Evaluate(
        devset=devset, metric=lambda example, pred, trace=None: example.answer == pred.answer, num_threads=1)
    return evaluator(dspy.Predict("question -> answer"))


def instance_callbacks(callbacks, instance):
    dspy.configure(callbacks=callbacks)
    program = dspy.ChainOfThought("question -> answer")
    # Assigned after construction: ChainOfThought(callbacks=) configures its inner Predict.
    program.callbacks = instance
    return program(question=QUESTION)


CASES = [
    ("predict", None, predict, ["<answer>\n1969\n</answer>"]),
    ("chain_of_thought", None, chain_of_thought, [ref.xml("Apollo 11 landed in 1969.", "1969")]),
    ("json_fallback", dspy.ChatAdapter(), predict, ["not chat", '{"answer": "1969"}']),
    ("module_failure", dspy.ChatAdapter(), predict, ["not chat", "not json"]),
    ("react", None, react, [
        turn("Search first", [{"name": "search", "args": {"query": "moon landing"}}]),
        turn("Done", [{"name": "submit", "args": {"answer": "1969"}}]),
    ]),
    ("instance_callbacks", None, instance_callbacks, [ref.xml("Apollo 11 landed in 1969.", "1969")]),
    ("evaluate", None, evaluate, ["<answer>\n1969\n</answer>", "<answer>\n1970\n</answer>"]),
]


def run(name, adapter, program, answers):
    log = Log()
    lm = ScriptedLM(answers)
    dspy.configure(lm=lm, adapter=adapter)
    settings = [recorder(log, "settings")]
    try:
        if program is instance_callbacks:
            program(settings, [recorder(log, "instance")])
        else:
            program(settings)
    except Exception:  # noqa: BLE001 - the recorded end handlers carry the class.
        pass
    if next(lm.answers, None) is not None:
        raise AssertionError(f"{name}: unconsumed scripted completion")
    dspy.configure(callbacks=[])
    return {"name": name, "adapter": "chat" if adapter else "xml", "completions": answers, "events": log.events}


def main():
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2] / "tests" / "fixtures"
    out.mkdir(parents=True, exist_ok=True)
    cases = [run(*case) for case in CASES]
    (out / "callbacks.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
