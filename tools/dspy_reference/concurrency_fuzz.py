#!/usr/bin/env python3
"""Seeded concurrent-evaluation differential fuzzing against real DSPy 3.5.0.

The deterministic arithmetic module uses no LM. Parallel cases keep max_errors
above the number of examples so every scheduled row finishes; serial cases also
exercise deterministic error-limit cancellation. Timing-dependent parallel
cancellation and straggler resubmission cannot be stable differential oracles.
"""
import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "tools/dspy_reference")
import dspy  # noqa: E402
import module_fuzz as mf  # noqa: E402

if dspy.__version__ != "3.5.0":
    raise RuntimeError("This fuzzer requires DSPy 3.5.0")
ROOT = Path(__file__).resolve().parents[2]


class ArithmeticModule(dspy.Module):
    def __init__(self, thread_ids):
        super().__init__()
        self.thread_ids = thread_ids

    def forward(self, value, program_fail, correct):
        self.thread_ids.add(threading.get_ident())
        # A tiny yield makes worker-use evidence deterministic instead of
        # depending on one fast worker consuming the whole queue first.
        time.sleep(0.002)
        if program_fail:
            raise RuntimeError("program failure")
        return dspy.Prediction(answer=2 * value + (0 if correct else 1))


def metric(example, pred, trace=None):
    if example.metric_fail:
        raise ValueError("metric failure")
    return float(pred.answer == 2 * example.value)


def make_case(seed, index, rng):
    count = rng.choice([4, 5, 8, 12])
    rows = []
    for row_index in range(count):
        rows.append({
            "value": rng.randrange(-100, 101),
            "program_fail": rng.randrange(100) < 22,
            "metric_fail": rng.randrange(100) < 18,
            "correct": rng.randrange(100) < 68,
        })
    num_threads = rng.choice([1, 2, 4])
    max_errors = rng.choice([1, 2, count + 1]) if num_threads == 1 else count + 1
    return {
        "id": f"{seed}/{index}",
        "seed": seed,
        "case_index": index,
        "num_threads": num_threads,
        "max_errors": max_errors,
        "failure_score": rng.choice([0.0, -0.25, 0.5]),
        "rows": rows,
    }



def valid_worker_count(count, num_threads):
    return isinstance(count, int) and 1 <= count <= num_threads



def concurrency_error(exc):
    if type(exc) is Exception and str(exc) == "Execution cancelled due to errors or interruption.":
        return "execution_canceled"
    return mf.error_outcome(exc)

def run_dspy(case):
    devset = [dspy.Example(**row).with_inputs("value", "program_fail", "correct") for row in case["rows"]]
    evaluator = dspy.Evaluate(
        devset=devset,
        metric=metric,
        num_threads=case["num_threads"],
        display_progress=False,
        max_errors=case["max_errors"],
        failure_score=case["failure_score"],
    )
    thread_ids = set()
    try:
        result = evaluator(ArithmeticModule(thread_ids))
        rows = []
        for _, prediction, score in result.results:
            rows.append({
                "answer": prediction.get("answer") if prediction else None,
                "score": score,
            })
        return len(thread_ids), {"ok": True, "value": mf.canonical({"score": result.score, "rows": rows})}
    except Exception as exc:  # noqa: BLE001
        return len(thread_ids), {"ok": False, "error": concurrency_error(exc)}


def generate(path, cases, seeds):
    rows = []
    for seed in seeds:
        rng = random.Random(seed)
        for index in range(cases):
            case = make_case(seed, index, rng)
            worker_count, case["dspy"] = run_dspy(case)
            if not valid_worker_count(worker_count, case["num_threads"]):
                raise RuntimeError(f"invalid DSPy worker count for {case['id']}: {worker_count}")
            rows.append(case)
    receipt = {"format": "dszig-concurrency-fuzz-v1", "dspy": dspy.__version__, "count": len(rows), "cases": rows}
    Path(path).write_text(json.dumps(receipt, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    successes = sum(1 for row in rows if row["dspy"]["ok"])
    print(f"generated {len(rows)} concurrent-evaluation cases ({successes} DSPy successes)")


def compare(receipt_path, native_path):
    expected = json.load(open(receipt_path, encoding="utf-8"))
    native = json.load(open(native_path, encoding="utf-8"))
    native_rows = {row["id"]: row for row in native["rows"]}
    mismatches = []
    missing = []
    for case in expected["cases"]:
        row = native_rows.get(case["id"])
        if row is None:
            missing.append(case["id"])
            continue
        want = case["dspy"]
        got = row["outcome"]
        same = want["ok"] == got["ok"] and (not want["ok"] or want["value"] == mf.canonical(got["value"]))
        if same and not want["ok"] and want["error"] == "execution_canceled":
            same = got.get("error") == "ExecutionCanceled"

        # Distinct-worker use is scheduler-dependent: even correctly configured
        # parallel workers can leave one fast worker or the caller to consume a
        # tiny deterministic queue before the others wake. It is therefore not
        # a behavioral equality oracle. The stable invariant is only that work
        # stays inside the configured worker bound.
        if not valid_worker_count(row.get("worker_count"), case["num_threads"]):
            same = False
        if not same:
            mismatches.append({"case": case, "native": {"outcome": got, "worker_count": row.get("worker_count")}})
    extra = sorted(set(native_rows) - {case["id"] for case in expected["cases"]})
    if mismatches or missing or extra:
        path = ROOT / "zig-out" / "concurrency_fuzz_mismatches.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"mismatch_count": len(mismatches), "missing": missing, "extra_ids": extra,
                                    "mismatches": mismatches}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"concurrency fuzz: {len(mismatches)} mismatches, {len(missing)} missing, {len(extra)} extra; details: {path}")
        return 1
    successes = sum(1 for row in expected["cases"] if row["dspy"]["ok"])
    print(f"ok: DSZig matched DSPy concurrent-evaluation outcomes for {len(expected['cases'])} seeded cases "
          f"({successes} successes, {len(expected['cases']) - successes} failures)")
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("output")
    gen.add_argument("--cases", type=int, default=50)
    gen.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    comp = sub.add_parser("compare")
    comp.add_argument("receipt")
    comp.add_argument("native")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.output, args.cases, args.seeds)
    else:
        raise SystemExit(compare(args.receipt, args.native))


if __name__ == "__main__":
    main()
