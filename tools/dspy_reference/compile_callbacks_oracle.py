"""DSPy 3.5.1 compile-callback hierarchy oracle and comparator.

The source receipt records semantic ordering, parent nesting, trainset input
presence, input/output exposure, and success/failure for optimizer compile callbacks. Random call IDs
and Python exception classes are deliberately normalized away.
"""

import json
import sys

import dspy
from dspy.utils.callback import BaseCallback


class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.z = dspy.Predict("question -> answer")

    def forward(self, question):
        return dspy.Prediction(answer=question)


class Recorder(BaseCallback):
    def __init__(self):
        self.raw = []

    def clear(self):
        self.raw.clear()

    def on_compile_start(self, call_id, instance, inputs):
        trainset = inputs.get("trainset")
        self.raw.append(
            {
                "phase": "start",
                "id": call_id,
                "class": type(instance).__name__,
                "trainset_len": len(trainset) if trainset is not None and not isinstance(trainset, str) else None,
                "student_type": type(inputs.get("student")).__name__,
                "trainset_type": type(trainset).__name__,
            }
        )

    def on_compile_end(self, call_id, outputs, exception=None):
        self.raw.append(
            {
                "phase": "fail" if exception is not None else "end",
                "id": call_id,
                "outcome": "failure" if exception is not None else "success",
                "output_type": None if exception is not None else type(outputs).__name__,
                "exception_exposed": exception is not None,
            }
        )


def normalize(raw):
    active = []
    starts = {}
    events = []
    for item in raw:
        if item["phase"] == "start":
            ordinal = len(starts)
            parent_id = active[-1] if active else None
            starts[item["id"]] = {
                "ordinal": ordinal,
                "parent": parent_id,
                "class": item["class"],
            }
            active.append(item["id"])
            events.append(
                {
                    "phase": "start",
                    "class": item["class"],
                    "ordinal": ordinal,
                    "parent": starts[parent_id]["ordinal"] if parent_id is not None else None,
                    "trainset_len": item["trainset_len"],
                    "student_type": item["student_type"],
                    "trainset_type": item["trainset_type"],
                    "outcome": None,
                }
            )
            continue
        started = starts[item["id"]]
        events.append(
            {
                "phase": item["phase"],
                "class": started["class"],
                "ordinal": started["ordinal"],
                "parent": started["parent"] if started["parent"] is None else starts[started["parent"]]["ordinal"],
                "trainset_len": None,
                "outcome": item["outcome"],
                "output_type": item["output_type"],
                "exception_exposed": item["exception_exposed"],
            }
        )
        if active and active[-1] == item["id"]:
            active.pop()
    return events


def train_rows(count):
    return [dspy.Example(question=f"q{i}", answer=f"a{i}").with_inputs("question") for i in range(count)]


def metric(example, prediction, trace=None):
    return True


class Recursive(dspy.LabeledFewShot):
    def compile(self, student, *, trainset, depth=0):
        if depth == 0:
            return self.compile(student, trainset=trainset, depth=1)
        return student.reset_copy()


def receipt():
    recorder = Recorder()
    dspy.configure(callbacks=[recorder])
    cases = []

    def run(name, fn):
        recorder.clear()
        failure = None
        try:
            fn()
        except Exception as exc:
            failure = type(exc).__name__
        cases.append({"name": name, "raised": failure is not None, "events": normalize(recorder.raw)})

    run(
        "nested_success",
        lambda: dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=0, max_labeled_demos=1).compile(
            Program(), trainset=train_rows(1)
        ),
    )
    run(
        "nested_failure_empty_trainset",
        lambda: dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=0, max_labeled_demos=1).compile(
            Program(), trainset=[]
        ),
    )
    run("direct_labeled_success", lambda: dspy.LabeledFewShot(k=1).compile(Program(), trainset=train_rows(1)))
    run("recursive_same_optimizer_suppressed", lambda: Recursive(k=1).compile(Program(), trainset=train_rows(1)))

    dspy.configure(callbacks=[])
    recorder.clear()
    dspy.LabeledFewShot(k=1).compile(Program(), trainset=train_rows(1))
    cases.append({"name": "negative_no_callbacks", "raised": False, "events": normalize(recorder.raw)})
    return {"cases": cases}


def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def compare(source, native):
    errors = []
    if source != native:
        source_cases = {case["name"]: case for case in source.get("cases", [])}
        native_cases = {case["name"]: case for case in native.get("cases", [])}
        if sorted(source_cases) != sorted(native_cases):
            errors.append(f"case names differ: {sorted(source_cases)} != {sorted(native_cases)}")
        for name in sorted(source_cases.keys() & native_cases.keys()):
            if source_cases[name] != native_cases[name]:
                errors.append(f"{name}: source={source_cases[name]!r} native={native_cases[name]!r}")
    if errors:
        print("compile callback mismatch:")
        for error in errors:
            print(error)
        return 1
    total = sum(len(case["events"]) for case in source["cases"])
    print(f"compile callback oracle: {len(source['cases'])} cases, {total} events matched")
    return 0


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "generate":
        data = receipt()
        with open(sys.argv[2], "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        return compare(load(sys.argv[2]), load(sys.argv[3]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
