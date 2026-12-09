#!/usr/bin/env python3
"""Seeded OpenAI wire JSON/SSE differential fuzzing against real DSPy 3.5.0.

The localhost server returns exact deterministic wire bytes. JSON cases exercise
DSPy's public `dspy.LM` convenience output. SSE cases exercise the lm15 engine's
canonical event stream; both sides use one request and no network beyond
loopback.
"""
import argparse
import contextlib
import hashlib
import io
import json
import random
import sys
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "tools/dspy_reference")
import dspy  # noqa: E402
import file_oracle as fo  # noqa: E402
import module_fuzz as mf  # noqa: E402
from dspy._vendor.lm15 import Config, Message, Request, RouterConfig  # noqa: E402
from dspy.clients.engines.lm15_engine import LM15Engine  # noqa: E402
from dspy.clients.call_result import convenience_output  # noqa: E402

if dspy.__version__ != "3.5.0":
    raise RuntimeError("This fuzzer requires DSPy 3.5.0")


def responses_payload(text="answer"):
    return {"id": "wire-fuzz", "model": "gpt-4o", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": text}]}]}


def chat_payload(text="answer"):
    return {"id": "chat-wire-fuzz", "model": "gpt-4o", "choices": [
        {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def mutate_json_payload(api, payload, mutation, rng):
    value = json.loads(json.dumps(payload, ensure_ascii=False))
    if api == "responses":
        item = value.get("output", [{}])[0] if isinstance(value.get("output"), list) and value.get("output") else {}
        content = item.get("content", []) if isinstance(item, dict) else []
        if mutation == "status_failed":
            value["status"] = "failed"
        elif mutation == "server_error":
            value["error"] = {"code": "fixture_error", "message": "source fixture error"}
        elif mutation == "output_null":
            value["output"] = None
        elif mutation == "output_fallback":
            value["output"] = []
            value["output_text"] = "fallback"
        elif mutation == "empty_output":
            value["output"] = []
        elif mutation == "refusal":
            value["output"] = [{"type": "message", "content": [{"type": "refusal", "refusal": "not allowed"}]}]
        elif mutation == "empty_refusal":
            value["output"] = [{"type": "message", "content": [{"type": "refusal", "refusal": ""}]}]
        elif mutation == "split_text":
            value["output"] = [{"type": "message", "content": [
                {"type": "output_text", "text": "ans"}, {"type": "text", "text": "wer"}]}]
        elif mutation == "unicode_text":
            value["output"] = [{"type": "message", "content": [
                {"type": "output_text", "text": "雪😀\nanswer"}]}]
        elif mutation == "text_none":
            if content: content[0]["text"] = None
        elif mutation == "text_bool":
            if content: content[0]["text"] = True
        elif mutation == "text_list":
            if content: content[0]["text"] = [1, "x"]
        elif mutation == "reasoning":
            value["output"] = [{"type": "reasoning", "summary": [{"text": "first"}, {"text": "second"}]}]
            value["output_text"] = "fallback"
        elif mutation == "tool_call":
            value["output"] = [{"type": "function_call", "name": "probe", "arguments": "{}"}]
        elif mutation == "tool_item_id":
            value["output"] = [{"type": "function_call", "id": "item_id", "name": "probe", "arguments": "{}"}]
        elif mutation == "tool_partial_json":
            value["output"] = [{"type": "function_call", "name": "probe", "arguments": "{\"bad\":"}]
        elif mutation == "tool_list_json":
            value["output"] = [{"type": "function_call", "name": "probe", "arguments": "[1,2]"}]
        elif mutation == "tool_unicode":
            value["output"] = [{"type": "function_call", "name": "probe", "arguments": json.dumps({"é": "😀\n\x7f"}, ensure_ascii=False)}]
        elif mutation == "output_wrong_type":
            value["output"] = "answer"
        elif mutation == "message_missing_content":
            value["output"] = [{"type": "message"}]
        elif mutation == "content_empty_list":
            value["output"] = [{"type": "message", "content": []}]
        elif mutation == "text_missing":
            value["output"] = [{"type": "message", "content": [{"type": "output_text"}]}]
        elif mutation == "tool_missing_name":
            value["output"] = [{"type": "function_call", "arguments": "{}"}]
        elif mutation == "tool_missing_arguments":
            value["output"] = [{"type": "function_call", "name": "probe"}]
        elif mutation == "ignored_entries":
            value["output"] = [None, 17, {}, {"type": "unknown"}]
            value["output_text"] = "fallback"
    else:
        choice = value["choices"][0]
        message = choice.setdefault("message", {})
        if mutation in ("status_failed", "server_error"):
            value["error"] = {"message": "source fixture error", "type": "server_error", "code": "fixture_error"}
        elif mutation in ("output_null", "text_none"):
            message["content"] = None
        elif mutation in ("output_fallback", "empty_output"):
            message["content"] = ""
        elif mutation == "refusal":
            message["content"] = None
            message["refusal"] = "not allowed"
        elif mutation == "empty_refusal":
            message["content"] = None
            message["refusal"] = ""
        elif mutation == "split_text":
            message["content"] = [{"type": "text", "text": "ans"}, {"type": "text", "text": "wer"}]
        elif mutation == "unicode_text":
            message["content"] = "雪😀\nanswer"
        elif mutation == "text_bool":
            message["content"] = True
        elif mutation == "text_list":
            message["content"] = [1, "x"]
        elif mutation == "reasoning":
            message["content"] = None
            message["reasoning_content"] = "first\nsecond"
        elif mutation in ("tool_call", "tool_item_id", "tool_partial_json", "tool_list_json", "tool_unicode"):
            arguments = {
                "tool_call": "{}",
                "tool_item_id": "{}",
                "tool_partial_json": "{\"bad\":",
                "tool_list_json": "[1,2]",
                "tool_unicode": json.dumps({"é": "😀\n\x7f"}, ensure_ascii=False),
            }[mutation]
            call_id = "item_id" if mutation == "tool_item_id" else "call_0"
            message["content"] = None
            message["tool_calls"] = [{"id": call_id, "type": "function", "function": {"name": "probe", "arguments": arguments}}]
        elif mutation == "choices_empty":
            value["choices"] = []
        elif mutation == "choices_missing":
            value.pop("choices", None)
        elif mutation == "message_missing":
            choice.pop("message", None)
        elif mutation == "content_missing":
            message.pop("content", None)
        elif mutation == "tool_missing_name":
            message["content"] = None
            message["tool_calls"] = [{"id": "call_0", "type": "function", "function": {"arguments": "{}"}}]
        elif mutation == "tool_missing_arguments":
            message["content"] = None
            message["tool_calls"] = [{"id": "call_0", "type": "function", "function": {"name": "probe"}}]
        elif mutation == "ignored_entries":
            value["choices"] = [None, 17, {}, {"type": "unknown"}, choice]
    return value


JSON_MUTATIONS = [
    "identity", "status_failed", "server_error", "output_null", "output_fallback",
    "empty_output", "refusal", "empty_refusal", "split_text", "unicode_text",
    "text_none", "text_bool", "text_list", "reasoning", "tool_call", "tool_item_id",
    "tool_partial_json", "tool_list_json", "tool_unicode", "output_wrong_type",
    "message_missing_content", "content_empty_list", "text_missing", "tool_missing_name",
    "tool_missing_arguments", "choices_empty", "choices_missing", "message_missing",
    "content_missing", "ignored_entries",
]
WIRE_MUTATIONS = ["none"] * 8 + ["truncate", "append_garbage", "bad_quote", "duplicate_close"]


def mutate_wire_bytes(raw, mutation):
    if mutation == "truncate":
        return raw[:max(1, len(raw) // 2)]
    if mutation == "append_garbage":
        return raw + b" garbage"
    if mutation == "bad_quote":
        return raw.replace(b'"', b"'", 1)
    if mutation == "duplicate_close":
        return raw + b"}}]"
    return raw


def sse_frame(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def chat_sse_body(mutation, rng):
    chunks = []
    texts = ["hel", "lo"] if rng.randrange(2) == 0 else ["雪", "😀", "answer"]
    for index, text in enumerate(texts):
        delta = {"content": text}
        if index == 0 and mutation != "omit_role":
            delta["role"] = "assistant"
        chunks.append({"id": "chatcmpl-wire", "object": "chat.completion.chunk", "created": 1,
                       "model": "gpt-4o", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
    if mutation == "tool_call":
        chunks.append({"id": "chatcmpl-wire", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o",
                       "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_0", "type": "function",
                       "function": {"name": "probe", "arguments": "{\"q\":"}}]}, "finish_reason": None}]})
        chunks.append({"id": "chatcmpl-wire", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o",
                       "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"Paris\"}"}}]},
                                    "finish_reason": None}]})
    finish = "length" if mutation == "finish_length" else "stop"
    final = {"id": "chatcmpl-wire", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o",
             "choices": [{"index": 0, "delta": {}, "finish_reason": None if mutation == "missing_finish" else finish}]}
    if mutation != "usage_absent":
        final["usage"] = None if mutation == "usage_null" else {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    if mutation == "unknown_fields":
        final["provider_extension"] = {"nested": [1, True, None]}
    chunks.append(final)

    if mutation == "split_data_lines":
        first = json.dumps(chunks[0], ensure_ascii=False, separators=(",", ":"))
        body = "data: " + first[:len(first) // 2] + "\ndata: " + first[len(first) // 2:] + "\n\n"
        start = 1
    else:
        body = ""
        start = 0
    for index, chunk in enumerate(chunks[start:], start):
        if mutation == "malformed_chunk_json" and index == min(1, len(chunks) - 1):
            body += "data: {\"id\":\"broken\"\n\n"
        else:
            body += sse_frame(chunk)
        if mutation == "comment_keepalive" and index == 0:
            body += ": keepalive\n\n"
    if mutation == "error_event":
        body += sse_frame({"error": {"message": "stream fixture error", "type": "server_error", "code": "fixture_error"}})
    if mutation != "no_done":
        body += "data: [DONE]\n\n"
    if mutation == "after_done":
        body += sse_frame(chunks[0])
    return body


SSE_MUTATIONS = [
    "identity", "omit_role", "usage_absent", "usage_null", "missing_finish", "finish_length",
    "tool_call", "unicode", "unknown_fields", "split_data_lines", "comment_keepalive",
    "malformed_chunk_json", "no_done", "after_done", "error_event",
]


PROMPT_PROFILES = [
    "probe",
    "雪😀\nsecond line",
    "  leading indentation\n\tand a tab\ntrail  ",
    "probe-" + "x" * 512,
]
OPTION_PROFILES = [
    {},
    {"temperature": 0.7},
    {"max_tokens": 17},
    {"top_p": 0.5},
    {"temperature": 0.0, "max_tokens": 3, "top_p": 1.0},
]
HISTORY_PROFILES = ["single", "short_turn", "unicode_turn"]


def request_shape(seed, index):
    prompt = PROMPT_PROFILES[(seed + index) % len(PROMPT_PROFILES)]
    options = OPTION_PROFILES[(seed * 2 + index) % len(OPTION_PROFILES)]
    history = HISTORY_PROFILES[(seed + 2 * index) % len(HISTORY_PROFILES)]
    if history == "short_turn":
        messages = [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": prompt},
        ]
    elif history == "unicode_turn":
        messages = [
            {"role": "user", "content": "最初の質問 😀"},
            {"role": "assistant", "content": "回答\n次の行"},
            {"role": "user", "content": prompt},
        ]
    else:
        messages = [{"role": "user", "content": prompt}]
    return {"messages": messages, "options": options}


def lm15_messages(shape):
    rows = []
    for row in shape["messages"]:
        if row["role"] == "user":
            rows.append(Message.user(row["content"]))
        elif row["role"] == "assistant":
            rows.append(Message.assistant(row["content"]))
        else:
            raise RuntimeError(f"unsupported request-profile role: {row['role']}")
    return tuple(rows)


def make_case(seed, index, rng):
    family = rng.choice(["responses_json", "chat_json", "chat_sse"])
    case = {"id": f"{seed}/{index}/{family}", "seed": seed, "case_index": index, "family": family,
            "request_shape": request_shape(seed, index)}
    if family == "chat_sse":
        mutation = "identity" if index == 0 else rng.choice(SSE_MUTATIONS)
        if mutation == "unicode":
            body = chat_sse_body("identity", random.Random(rng.getrandbits(63))).replace("hel", "雪").replace("lo", "😀")
        else:
            body = chat_sse_body(mutation, rng)
        case.update({"api": "chat", "wire": "sse", "mutation": mutation, "body": body})
    else:
        api = "responses" if family == "responses_json" else "chat"
        mutation = "identity" if index == 0 else rng.choice(JSON_MUTATIONS)
        base = responses_payload() if api == "responses" else chat_payload()
        payload = mutate_json_payload(api, base, mutation, rng)
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        wire_mutation = "none" if index == 0 else rng.choice(WIRE_MUTATIONS)
        raw = mutate_wire_bytes(raw, wire_mutation)
        case.update({"api": api, "wire": "json", "mutation": mutation, "wire_mutation": wire_mutation,
                     "payload": payload, "body": raw.decode("utf-8", errors="surrogateescape")})
    return case


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        request_body = self.rfile.read(length) if length else b""
        self.server.request_records.append({
            "bytes": length,
            "sha256": hashlib.sha256(request_body).hexdigest(),
        })
        body = self.server.body
        self.send_response(200)
        self.send_header("Content-Type", self.server.content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def usage_row(usage):
    if usage is None:
        return None
    return [getattr(usage, name) for name in (
        "input_tokens", "output_tokens", "total_tokens", "cache_read_tokens", "cache_write_tokens",
        "reasoning_tokens", "input_audio_tokens", "output_audio_tokens")]


def event_row(event):
    kind = event.type
    if kind == "start":
        return ["start", event.id, event.model]
    if kind == "delta":
        delta = event.delta
        part = None if getattr(delta, "part_index", None) is None else str(delta.part_index)
        if delta.type == "text":
            return ["text", part, delta.text, delta.logprobs_complete]
        if delta.type == "thinking":
            return ["thinking", part, delta.text]
        if delta.type == "tool_call":
            return ["tool", part, delta.id, delta.name, delta.input]
        if delta.type in ("audio", "image"):
            return [delta.type, part, delta.data, delta.url, delta.file_id, delta.media_type]
        if delta.type == "citation":
            return ["citation", part, delta.text, delta.url, delta.title]
        return [delta.type, part]
    if kind == "end":
        return ["end", event.finish_reason, usage_row(event.usage)]
    detail = event.error
    return ["error", detail.code, getattr(detail, "provider_code", ""), detail.message]


def run_dspy_case(case, server, stream_engine):
    body = case["body"].encode("utf-8", errors="surrogateescape")
    server.body = body
    server.content_type = "text/event-stream" if case["wire"] == "sse" else "application/json"
    if case["wire"] == "sse":
        shape = case["request_shape"]
        request = Request(model="openai-chat:gpt-4o", messages=lm15_messages(shape), config=Config(**shape["options"]))
        rows = []
        try:
            for event in stream_engine.stream(request):
                rows.append(event_row(event))
            return {"ok": True, "value": mf.canonical(rows)}
        except Exception as exc:  # noqa: BLE001
            # Compare the exact canonical prefix consumed before the failure;
            # error types themselves remain broad because Zig exposes a smaller
            # public error enum than Python exception classes.
            return {"ok": False, "error": mf.error_outcome(exc), "value": mf.canonical(rows)}
    model_type = "responses" if case["api"] == "responses" else "chat"
    model = dspy.LM("openai/gpt-4o", engine="lm15", model_type=model_type,
                    api_base=f"http://127.0.0.1:{server.server_port}/v1",
                    api_key="wire-fuzz-not-a-secret", cache=False, num_retries=0,
                    timeout=2, max_tokens=None, temperature=None)
    shape = case["request_shape"]
    request = Request(model="openai/gpt-4o", messages=lm15_messages(shape), config=Config(**shape["options"]))

    def call():
        response = model(request)
        output = convenience_output(response, logprobs=False)
        return [output] if model_type == "responses" or len(output) > 1 else [output["text"]]

    result = fo.observe(call)
    if result["ok"]:
        return {"ok": True, "value": mf.canonical(result["value"])}
    # Python exposes concrete exception classes/messages while DSZig's public
    # provider boundary intentionally exposes the broad error.LMFailure. Keep
    # the Python evidence for audit and mismatch reports, but do not pretend it
    # is a cross-language error-interface equality oracle.
    return {"ok": False, "error": "other:" + result.get("error", "Exception"),
            "python_error": result.get("error"), "python_message": result.get("message")}


def generate(path, cases, seeds):
    rows = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.request_records = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    config = RouterConfig(api_keys={"openai": "wire-fuzz-not-a-secret", "openai-chat": "wire-fuzz-not-a-secret"},
                          base_urls={"openai": base, "openai-chat": base})
    stream_engine = LM15Engine(config, model_type="chat")
    try:
        for seed in seeds:
            rng = random.Random(seed)
            for index in range(cases):
                case = make_case(seed, index, rng)
                before_requests = len(server.request_records)
                with contextlib.redirect_stderr(io.StringIO()):
                    case["dspy"] = run_dspy_case(case, server, stream_engine)
                records = server.request_records[before_requests:]
                if len(records) != 1:
                    raise RuntimeError(f"{case['id']}: expected one DSPy wire request, got {len(records)}")
                case["dspy_request"] = records[0]
                rows.append(case)
    finally:
        stream_engine.close()
        server.shutdown()
        server.server_close()
        thread.join()
    receipt = {"format": "dszig-wire-fuzz-v1", "dspy": dspy.__version__, "count": len(rows), "cases": rows}
    with open(path, "w", encoding="utf-8") as output:
        json.dump(receipt, output, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        output.write("\n")
    successes = sum(1 for row in rows if row["dspy"]["ok"])
    print(f"generated {len(rows)} wire cases ({successes} DSPy successes)")


def compare(receipt_path, native_path, report=None):
    if report is None:
        root = Path(__file__).resolve().parents[2]
        root.joinpath("zig-out").mkdir(exist_ok=True)
        report = str(root / "zig-out" / "wire_fuzz_mismatches.json")
    expected = json.load(open(receipt_path, encoding="utf-8"))
    native = json.load(open(native_path, encoding="utf-8"))
    expected_rows = {row["id"]: row for row in expected["cases"]}
    native_rows = {row["id"]: row for row in native["rows"]}
    mismatches = []
    for case_id, case in expected_rows.items():
        row = native_rows.get(case_id)
        if row is None:
            continue
        want = case["dspy"]
        got = row["outcome"]
        same = want["ok"] == got["ok"]
        if same and case.get("dspy_request") != row.get("request"):
            same = False
        if same and ("value" in want) != ("value" in got):
            same = False
        if same and "value" in want:
            got_value = got["value"]
            if not got["ok"] and isinstance(got_value, list):
                # DSZig's sink is the lower-level provider stream and observes
                # the terminal provider-error event. DSPy exposes the checked
                # lm15 engine stream, whose guard raises before yielding that
                # event. Compare the public prefix both engines yield.
                got_value = [row for row in got_value if not (isinstance(row, list) and row and row[0] == "error")]
            same = want["value"] == mf.canonical(got_value)
        if not same:
            mismatches.append({"case": case, "native": got})
    missing = sorted(set(expected_rows) - set(native_rows))
    extra = sorted(set(native_rows) - set(expected_rows))
    if mismatches or missing or extra:
        details = {"mismatch_count": len(mismatches), "missing": missing, "extra_ids": extra, "mismatches": mismatches}
        with open(report, "w", encoding="utf-8") as output:
            json.dump(details, output, ensure_ascii=False, indent=2)
        print(f"wire fuzz: {len(mismatches)} mismatches, {len(missing)} missing, {len(extra)} extra; details: {report}")
        return 1
    successes = sum(1 for row in expected["cases"] if row["dspy"]["ok"])
    print(f"ok: DSZig matched DSPy wire outcomes for {len(expected['cases'])} seeded cases ({successes} successes, {len(expected['cases']) - successes} failures)")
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
