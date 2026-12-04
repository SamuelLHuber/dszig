"""OpenTelemetry/OpenInference equality control for dszig.otel.

Runs a DSPy 3.5.0 ReAct program under openinference-instrumentation-dspy's
DSPyInstrumentor (what Langfuse and Phoenix use) with an in-memory exporter,
then decodes the OTLP protobuf request tools/otel_consumer.zig exported for
the native mirror of the same program, and requires:
  * a valid ExportTraceServiceRequest (opentelemetry-proto);
  * one trace with the same span tree: names, nesting, order, span kinds
    (openinference.span.kind) and OK status;
  * every OpenInference attribute key DSPy emits on a span, except keys the
    native ScriptedLM cannot produce (token counts) and native tool-call
    message parts (DSZig sends ReAct turns as text), and JSON-valued
    input/output payloads that parse.
Usage: otel_oracle.py <otlp.pb>
"""
import json
import re
import sys

import dspy
from dspy.utils.dummies import DummyLM
from openinference.instrumentation.dspy import DSPyInstrumentor
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

SKIPPED = re.compile(r"^llm\.token_count\.|\.message\.(tool_calls|tool_call_id|name)\b")


def lookup(city: str) -> str:
    return "Paris"


def source_spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    DSPyInstrumentor().instrument(tracer_provider=provider)
    lm = DummyLM(
        [
            {"next_thought": "Look up.", "tool_calls": {"tool_calls": [{"name": "lookup", "args": {"city": "France"}}]}},
            {"next_thought": "Done.", "tool_calls": {"tool_calls": [{"name": "submit", "args": {"answer": "Paris"}}]}},
        ],
        adapter=dspy.JSONAdapter(),
    )
    dspy.configure(lm=lm, adapter=dspy.JSONAdapter())
    agent = dspy.ReAct("question -> answer", tools=[lookup], max_iters=2)
    assert agent(question="Capital of France?").answer == "Paris"
    spans = []
    for span in exporter.get_finished_spans():
        spans.append({
            "id": span.context.span_id,
            "parent": span.parent.span_id if span.parent else None,
            "trace": span.context.trace_id,
            "name": span.name,
            "start": span.start_time,
            "ok": span.status.status_code.name in ("OK", "UNSET"),
            "attributes": dict(span.attributes),
        })
    return spans


def native_spans(path):
    request = ExportTraceServiceRequest()
    with open(path, "rb") as f:
        request.ParseFromString(f.read())
    resource = request.resource_spans[0]
    service = {a.key: a.value.string_value for a in resource.resource.attributes}
    assert service["service.name"] == "dszig-otel-oracle", service
    spans = []
    for scope in resource.scope_spans:
        assert scope.scope.name == "dszig"
        for span in scope.spans:
            attributes = {}
            for kv in span.attributes:
                which = kv.value.WhichOneof("value")
                attributes[kv.key] = getattr(kv.value, which)
            spans.append({
                "id": span.span_id,
                "parent": span.parent_span_id or None,
                "trace": span.trace_id,
                "name": span.name,
                "start": span.start_time_unix_nano,
                "ok": span.status.code == 1,
                "attributes": attributes,
            })
    return spans


def tree(spans):
    """Canonical (name, kind, children) tree; LM span names are normalised
    because the class differs (DummyLM vs LM)."""
    traces = {s["trace"] for s in spans}
    assert len(traces) == 1, f"expected one trace, got {len(traces)}"
    by_parent = {}
    for s in spans:
        by_parent.setdefault(s["parent"], []).append(s)
    roots = by_parent.get(None, [])
    assert len(roots) == 1, [r["name"] for r in roots]

    def node(s):
        kind = s["attributes"].get("openinference.span.kind")
        name = "<LM>.__call__" if kind == "LLM" else s["name"]
        children = sorted(by_parent.get(s["id"], []), key=lambda c: c["start"])
        return (name, kind, s["ok"], tuple(node(c) for c in children))

    return node(roots[0])


def flat(spans):
    out = []

    def walk(s, by_parent):
        out.append(s)
        for c in sorted(by_parent.get(s["id"], []), key=lambda c: c["start"]):
            walk(c, by_parent)

    by_parent = {}
    for s in spans:
        by_parent.setdefault(s["parent"], []).append(s)
    walk(by_parent[None][0], by_parent)
    return out


def main():
    source = source_spans()
    native = native_spans(sys.argv[1])
    expected, actual = tree(source), tree(native)
    if expected != actual:
        print("span trees differ\nDSPy:  ", expected, "\nDSZig: ", actual, file=sys.stderr)
        sys.exit(1)
    missing = []
    for want, got in zip(flat(source), flat(native)):
        for key in want["attributes"]:
            if not SKIPPED.search(key) and key not in got["attributes"]:
                missing.append(f"{got['name']}: {key}")
        for side in ("input", "output"):
            if got["attributes"].get(f"{side}.mime_type") == "application/json":
                json.loads(got["attributes"][f"{side}.value"])
    if missing:
        print("missing OpenInference attributes:\n  " + "\n  ".join(missing), file=sys.stderr)
        sys.exit(1)
    print(f"otel: {len(native)} spans match DSPy 3.5.0 + openinference-instrumentation-dspy (tree, kinds, status, attribute keys)")


if __name__ == "__main__":
    main()
