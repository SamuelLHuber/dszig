"""DSPy 3.5.1 ParallelExecutor straggler-resubmission scenarios (#9912).

Unlike gen_parallel.py these are live timing scenarios: they prove the
observable resubmission semantics — at most two attempts per item, first
completion wins, timeout=0 and straggler_limit=0 disable resubmission —
by counting actual worker invocations per item and comparing winner tags.
Margins are wide (1s detection vs 2.5s tasks) so counts survive loaded CI.
"""

import json
import logging
import pathlib
import sys
import threading
import time

from dspy.utils.parallelizer import ParallelExecutor


def scenario(name, threads, timeout, limit, sleep_s, items=1):
    lock = threading.Lock()
    invocations = {}

    def work(i):
        with lock:
            ordinal = invocations.get(i, 0)
            invocations[i] = ordinal + 1
        time.sleep(sleep_s)
        return f"ord-{ordinal}"

    executor = ParallelExecutor(
        num_threads=threads, max_errors=100, disable_progress_bar=True,
        timeout=timeout, straggler_limit=limit,
    )
    results = executor.execute(work, list(range(items)))
    return {
        "name": name,
        "invocations": [invocations.get(i, 0) for i in range(items)],
        "results": results,
    }


def main():
    logging.disable(logging.CRITICAL)
    out = pathlib.Path(sys.argv[1])
    cases = [
        # The #9912 discriminator: a still-running duplicate must NOT itself
        # be resubmitted, so exactly 2 invocations. Three workers matter: with
        # only two, a chained third attempt would stay queued behind saturated
        # workers until the terminal decision and never run — the chain would
        # be invisible even where it existed (3.5.0 semantics).
        # The original ends at 3.5s, ahead of the duplicate, so the winner
        # tag must be ord-0: first completion wins, the duplicate is dropped.
        scenario("chain_limit", 3, 1, 3, 3.5),
        # timeout=0 disables resubmission entirely.
        scenario("timeout_disabled", 2, 0, 3, 1.5),
        # straggler_limit=0 never admits resubmission.
        scenario("limit_zero", 2, 1, 0, 1.5),
        # Fast tasks never straggle: exactly one invocation each.
        scenario("no_stragglers", 2, 1, 3, 0.05, items=3),
    ]
    data = {"dspy": __import__("dspy").__version__, "cases": cases}
    (out / "straggler.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("straggler scenarios recorded", flush=True)


if __name__ == "__main__":
    main()
