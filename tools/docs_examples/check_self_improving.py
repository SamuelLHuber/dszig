#!/usr/bin/env python3
"""Executable checks for examples/self_improving.zig.

The example is the production loop the DSPy deployment/observability/optimizer
tracking docs describe, expressed with deterministic offline primitives:
callbacks, evaluation, compile, immutable versioned state, production traces,
feedback, re-optimization and OTLP export. This harness checks outcomes and
artifact contents, not merely process exit status.
"""

import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]


def validate_output(text: str) -> list[str]:
    problems = []
    required = [
        "self-improving-service: logging enabled",
        "evaluation: baseline 50.0%",
        "optimization: v1 100.0% saved zig-out/self_improving_v1.json (680 bytes)",
        "serve: payment failed -> technical (trace steps 1)",
        "re-optimization: v2 100.0% from feedback (v1 drifted to 66.7%)",
        "serve: rolled-forward payment failed -> billing",
    ]
    for needle in required:
        if needle not in text:
            problems.append(f"missing output: {needle}")
    summary = next((line for line in text.splitlines() if line.startswith("summary: ")), "")
    for needle in (
        "baseline=50.0",
        "v1=100.0",
        "drifted=66.7",
        "v2=100.0",
        "compile3/3",
        "eval4",
    ):
        if needle not in summary:
            problems.append(f"missing summary fact: {needle}")
    for marker in ("otlp=", " trace=", " history="):
        if marker not in summary:
            problems.append(f"missing observability counter: {marker.strip()}")
    return problems


def demos(path: pathlib.Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["metadata"]["dependency_versions"]["dspy"] != "3.5.0":
        raise ValueError(f"{path} does not carry DSPy 3.5.0 version metadata")
    return data["classify"]["demos"]


def validate_artifacts(root: pathlib.Path) -> list[str]:
    problems = []
    v1_path = root / "zig-out/self_improving_v1.json"
    v2_path = root / "zig-out/self_improving_v2.json"
    try:
        v1 = demos(v1_path)
        v2 = demos(v2_path)
    except Exception as exc:  # deliberately reported as validation failure
        return [str(exc)]
    if any(row.get("text") == "payment failed" for row in v1):
        problems.append("v1 unexpectedly contains production feedback before the feedback event")
    if not any(row.get("text") == "payment failed" and row.get("label") == "billing" for row in v2):
        problems.append("v2 does not contain the payment-failed feedback example")
    if not any(row.get("augmented") is True for row in v2):
        problems.append("v2 does not retain a bootstrapped trace demo")
    if len(v2) <= len(v1):
        problems.append("v2 is not a distinct re-optimized artifact")
    return problems


def main() -> int:
    exe = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "zig-out/bin/self_improving"
    if exe.exists():
        run = subprocess.run([str(exe)], cwd=ROOT, text=True, capture_output=True)
    else:
        # `zig build self_improving` runs the example directly; installing into
        # zig-out/bin is a separate build-step concern.
        run = subprocess.run(["zig", "build", "self_improving"], cwd=ROOT, text=True, capture_output=True)
    problems = []
    if run.returncode != 0:
        problems.append(f"example exited {run.returncode}: {run.stderr[-1000:]}")
    problems.extend(validate_output(run.stdout))
    problems.extend(validate_artifacts(ROOT))

    # Negative control: removing the production-feedback demo must make the
    # artifact proof fail; otherwise the check above would be vacuous.
    with tempfile.TemporaryDirectory() as td:
        shadow = pathlib.Path(td)
        (shadow / "zig-out").mkdir()
        for name in ("self_improving_v1.json", "self_improving_v2.json"):
            source = ROOT / "zig-out" / name
            if source.exists():
                data = json.loads(source.read_text(encoding="utf-8"))
                if name.endswith("v2.json"):
                    data["classify"]["demos"] = [
                        row for row in data["classify"]["demos"] if row.get("text") != "payment failed"
                    ]
                (shadow / "zig-out" / name).write_text(json.dumps(data), encoding="utf-8")
        if not validate_artifacts(shadow):
            problems.append("negative control passed after removing production feedback")

    if problems:
        for problem in problems:
            print(f"self-improving example check failed: {problem}", file=sys.stderr)
        return 1
    print("ok: self-improving production example output, versioned artifacts, feedback re-optimization, callbacks and OTLP evidence validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
