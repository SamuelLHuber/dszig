"""Run DSZig longitudinal microbenchmarks and print a Markdown report.

The Zig benchmark emits raw repetition arrays. This coordinator owns the
loopback OpenAI-compatible server for wire cases, validates that every wire
body is stable across warmup and measured repetitions, and optionally writes
one machine-readable JSON artifact for longitudinal trend storage.

    python3 tools/dspy_reference/perf_bench.py zig-out/fast/bin/perf_bench [reps] [json-out]
"""

import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.records = []

    def add(self, model, count, digest):
        with self.lock:
            self.records.append({"model": model, "bytes": count, "sha256": digest})


STATE = State()
WIRE_MODEL = re.compile(r"^wire-in-(\d+)-out-(\d+?)(?:-warm)?$")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        remaining = length
        digest = hashlib.sha256()
        chunks = []
        while remaining:
            chunk = self.rfile.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            digest.update(chunk)
            chunks.append(chunk)
            remaining -= len(chunk)
        body_bytes = b"".join(chunks)
        try:
            request = json.loads(body_bytes)
            model = request.get("model", "")
        except Exception:
            model = ""
        match = WIRE_MODEL.match(model)
        output_size = int(match.group(2)) if match else -1
        if output_size not in {1024, 1024 * 1024}:
            self.send_error(400, "unknown benchmark wire model")
            return
        STATE.add(model, length, digest.hexdigest())
        payload = {
            "id": "chatcmpl-perf-bench",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "x" * output_size},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": output_size, "total_tokens": output_size + 1},
        }
        response = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))]


def run_mode(binary, mode, reps, base_url=None):
    command = [binary, mode, str(reps)] if base_url is None else [binary, mode, base_url, str(reps)]
    proc = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return json.loads(proc.stdout)


def git_stdout(arguments):
    try:
        return subprocess.check_output(["git"] + arguments, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def revision_metadata(binary):
    commit = git_stdout(["rev-parse", "HEAD"]) or "unknown"
    dirty = bool(git_stdout(["status", "--porcelain"]))
    with open(binary, "rb") as artifact_binary:
        binary_digest = hashlib.sha256(artifact_binary.read()).hexdigest()
    try:
        zig_version = subprocess.check_output(["zig", "version"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        zig_version = "unknown"
    return {
        "commit": commit,
        "dirty": dirty,
        "label": commit if not dirty else f"{commit}+dirty",
        "zig_version": zig_version,
        "optimize_mode": os.environ.get("DSZIG_PERF_OPTIMIZE", "unknown"),
        "binary_sha256": binary_digest,
    }


def markdown(benchmarks, reps):
    print("| Benchmark | Case | p50 ms | p99 ms | p100 ms | Median peak heap B | Median alloc count | Median alloc bytes |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for benchmark in benchmarks:
        for case in benchmark["cases"]:
            seconds = case["seconds"]
            print(
                f"| {benchmark['benchmark']} | `{case['name']}` | "
                f"{pct(seconds, 0.5) * 1e3:.3f} | "
                f"{(format(case['seconds_p99'] * 1e3, '.3f') if case['seconds_p99'] is not None else 'n/a')} | {case['seconds_p100'] * 1e3:.3f} | "
                f"{statistics.median(case['heap_peak_bytes']):,.0f} | "
                f"{statistics.median(case['allocation_counts']):,.0f} | {statistics.median(case['allocation_bytes']):,.0f} |"
            )
    if reps < 100:
        print()
        print(
            f"Note: with {reps} measured repetitions, p99 is omitted as not meaningful and p100 is only the worst observed sample, "
            "not a stable distributional bound. Use 100+ repetitions for p99 trend decisions; treat p100 as noise-sensitive."
        )


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else "zig-out/fast/bin/perf_bench"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    json_out = sys.argv[3] if len(sys.argv) > 3 else None
    if reps < 1:
        raise SystemExit("reps must be positive")

    benchmarks = [
        run_mode(binary, "adapter", reps),
        run_mode(binary, "cache", reps),
        run_mode(binary, "json", reps),
        run_mode(binary, "parallel", reps),
        run_mode(binary, "persistence", reps),
    ]
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        wire = run_mode(binary, "wire", reps, base_url)
    finally:
        server.shutdown()
        server.server_close()

    # The Zig harness performs one warmup plus `reps` measured calls per case.
    for case in wire["cases"]:
        records = [record for record in STATE.records if record["model"] == case["name"]]
        if len(records) != reps + 1:
            raise RuntimeError(f"{case['name']}: expected {reps + 1} wire requests, got {len(records)}")
        byte_counts = sorted({record["bytes"] for record in records})
        digests = sorted({record["sha256"] for record in records})
        if len(byte_counts) != 1 or len(digests) != 1:
            raise RuntimeError(f"{case['name']}: non-reproducible wire body")
        case["wire_bytes"] = byte_counts[0]
        case["wire_sha256"] = digests[0]
    benchmarks.append(wire)

    for benchmark in benchmarks:
        for case in benchmark["cases"]:
            case["seconds_p50"] = pct(case["seconds"], 0.5)
            case["seconds_p99"] = pct(case["seconds"], 0.99) if reps >= 100 else None
            case["seconds_p100"] = pct(case["seconds"], 1.0)
            case["p99_meaningful"] = reps >= 100
            case["heap_peak_bytes_median"] = statistics.median(case["heap_peak_bytes"])
            case["heap_peak_bytes_max"] = max(case["heap_peak_bytes"])
            case["allocation_count_median"] = statistics.median(case["allocation_counts"])
            case["allocation_bytes_median"] = statistics.median(case["allocation_bytes"])

    artifact = {
        "schema_version": 2,
        "revision": revision_metadata(binary),
        "reps": reps,
        "machine": {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count()},
        "workloads": {
            "adapter": {"adapters": ["chat", "json", "xml"], "histories": [0, 10, 100], "nested_history": 10},
            "cache": {"key_bytes": [1024, 1048576, 8388608], "eviction": {"inserts": 128, "capacity": 64}, "hit_sweep": {"entries": 4096, "hits": 256}, "dump_load_entries": 32},
            "json": {"bytes": 1048576, "operations": ["serialize", "parse_chat"]},
            "parallel": {"tasks": 128, "iterations_per_task": 65536, "workers": [1, 4, 16]},
            "persistence": {"demo_counts": [0, 10, 100]},
            "wire": {"cases": [{"input": 1024, "output": 1024}, {"input": 8388608, "output": 1024}, {"input": 1024, "output": 1048576}]},
        },
        "benchmarks": benchmarks,
    }
    if json_out:
        with open(json_out, "w", encoding="utf-8") as out:
            json.dump(artifact, out, indent=2)
            out.write("\n")
    markdown(benchmarks, reps)


if __name__ == "__main__":
    main()
