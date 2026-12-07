"""Compare one image prompt through DSPy and DSZig against a local server.

Both runtimes send the same bytes as an inline PNG to the same OpenAI-compatible
endpoint. The server counts exact request bytes; tracemalloc measures DSPy and a
counting allocator measures DSZig. Input bytes are created before measurement:
they model caller-owned media, matching Image.fromBorrowedEncodedBytes.

    uv run --locked media_bench.py /path/to/media_bench [reps]
"""

import base64
import hashlib
import json
import statistics
import subprocess
import sys
import threading
import time
import tracemalloc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import dspy


class VisionSignature(dspy.Signature):
    """Answer briefly."""

    question: str = dspy.InputField()
    photo: dspy.Image = dspy.InputField()
    answer: str = dspy.OutputField()


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.records = []

    def add(self, runtime, count, digest):
        with self.lock:
            self.records.append({"runtime": runtime, "bytes": count, "sha256": digest})

    def take(self):
        with self.lock:
            out = self.records
            self.records = []
            return out


STATE = State()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        remaining = length
        digest = hashlib.sha256()
        while remaining:
            chunk = self.rfile.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            digest.update(chunk)
            remaining -= len(chunk)
        runtime = self.headers.get("X-Bench-Runtime", "unknown")
        STATE.add(runtime, length, digest.hexdigest())
        content = "[[ ## answer ## ]]\nok\n\n[[ ## completed ## ]]\n"
        payload = {
            "id": "chatcmpl-bench",
            "object": "chat.completion",
            "created": 0,
            "model": "bench-vision",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        body = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def median(values):
    return statistics.median(values) if values else 0


def size_label(size):
    if size % (1024 * 1024) == 0:
        return f"{size // (1024 * 1024)} MiB"
    if size % 1024 == 0:
        return f"{size // 1024} KiB"
    return str(size)


def run_dspy(base_url, raw, reps):
    lm = dspy.LM("openai/bench-vision", engine="lm15", model_type="chat", api_base=base_url, api_key="bench", cache=False, num_retries=0, timeout=30, max_tokens=None, temperature=None)
    totals, peaks = [], []
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        predictor = dspy.Predict(VisionSignature)
        # Warm lazy client/adapter state before tracing; measured peaks are
        # steady-state request allocations rather than one-time startup noise.
        encoded = base64.b64encode(raw).decode("ascii")
        warmup = predictor(question="what is shown?", photo=dspy.Image("data:image/png;base64," + encoded))
        if warmup.answer != "ok":
            raise RuntimeError(f"unexpected warmup answer: {warmup.answer!r}")
        for _ in range(reps):
            tracemalloc.start()
            start = time.perf_counter()
            encoded = base64.b64encode(raw).decode("ascii")
            image = dspy.Image("data:image/png;base64," + encoded)
            answer = predictor(question="what is shown?", photo=image)
            if answer.answer != "ok":
                raise RuntimeError(f"unexpected answer: {answer.answer!r}")
            totals.append(time.perf_counter() - start)
            _, peak = tracemalloc.get_traced_memory()
            peaks.append(peak)
            tracemalloc.stop()
    return {"total_seconds": totals, "heap_peak_bytes": peaks}


def run_dszig(binary, base_url, raw_size, reps):
    proc = subprocess.run(
        [binary, base_url, str(raw_size), str(reps)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return json.loads(proc.stdout)


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else "zig-out/fast/bin/media_bench"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    rows = []
    try:
        for size in (1024 * 1024, 8 * 1024 * 1024, 32 * 1024 * 1024):
            raw = (bytes((index * 131 + 17) % 256 for index in range(256)) * (size // 256 + 1))[:size]
            STATE.take()
            dspy_result = run_dspy(base_url, raw, reps)
            dspy_wire = STATE.take()
            STATE.take()
            zig_result = run_dszig(binary, base_url, size, reps)
            zig_wire = STATE.take()
            rows.append({
                "bytes": size,
                "wire_bytes": {
                    "dspy": [r["bytes"] for r in dspy_wire],
                    "dszig": [r["bytes"] for r in zig_wire],
                },
                "wire_sha256": {
                    "dspy": sorted({r["sha256"] for r in dspy_wire}),
                    "dszig": sorted({r["sha256"] for r in zig_wire}),
                },
                "dspy": {
                    "median_seconds": median(dspy_result["total_seconds"]),
                    "median_heap_peak_bytes": median(dspy_result["heap_peak_bytes"]),
                    "total_seconds": dspy_result["total_seconds"],
                    "heap_peak_bytes": dspy_result["heap_peak_bytes"],
                },
                "dszig": {
                    "median_seconds": median(zig_result["total_seconds"]),
                    "median_heap_peak_bytes": median(zig_result["heap_peak_bytes"]),
                    "total_seconds": zig_result["total_seconds"],
                    "heap_peak_bytes": zig_result["heap_peak_bytes"],
                },
            })
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    print("| media bytes | wire DSPy | wire DSZig | body SHA-256 match | peak DSPy | peak DSZig | median time DSPy | median time DSZig |")
    print("| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {size_label(row['bytes'])} | {median(row['wire_bytes']['dspy']):.0f} | {median(row['wire_bytes']['dszig']):.0f}"
            f" | {'yes' if row['wire_sha256']['dspy'] == row['wire_sha256']['dszig'] and len(row['wire_sha256']['dspy']) == 1 else 'no'}"
            f" | {row['dspy']['median_heap_peak_bytes']:.0f} | {row['dszig']['median_heap_peak_bytes']:.0f}"
            f" | {row['dspy']['median_seconds']:.6f}s | {row['dszig']['median_seconds']:.6f}s |"
        )
    print(json.dumps({"media": rows}, separators=(",", ":")))


if __name__ == "__main__":
    main()
