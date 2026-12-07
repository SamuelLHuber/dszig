"""One-shot OTLP/HTTP receiver for the env-configured exporter check.

Binds an ephemeral port, writes it to argv[1], accepts one trace export and
asserts what `otel_consumer --env` should have sent from the OTEL_* variables
check.sh sets: the `/v1/traces` path appended to OTEL_EXPORTER_OTLP_ENDPOINT,
the OTEL_EXPORTER_OTLP_HEADERS (Langfuse-style Basic auth), the
OTEL_SERVICE_NAME resource attribute, and the 11-span ReAct trace. It answers
with a JSON body larger than the client's discard buffer, as Langfuse does.
"""

import http.server
import sys

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

received = []


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        request = ExportTraceServiceRequest()
        request.ParseFromString(body)
        received.append((self.path, self.headers, request))
        reply = b'{"partialSuccess":{}}' * 64
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


def main():
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    server.timeout = 120
    with open(sys.argv[1], "w") as f:
        f.write(str(server.server_address[1]))
    server.handle_request()
    assert len(received) == 1, "no OTLP export received"
    path, headers, request = received[0]
    assert path == "/api/public/otel/v1/traces", path
    assert headers["Authorization"] == "Basic cGstbGYtdGVzdDpzay1sZi10ZXN0", dict(headers)
    assert headers["x-langfuse-ingestion-version"] == "4", dict(headers)
    assert headers["Content-Type"] == "application/x-protobuf", dict(headers)
    (resource_spans,) = request.resource_spans
    service = [a.value.string_value for a in resource_spans.resource.attributes if a.key == "service.name"]
    assert service == ["dszig env check"], service
    spans = [s for scope in resource_spans.scope_spans for s in scope.spans]
    assert len(spans) == 11, len(spans)
    print("OTLP env config: endpoint, headers and service name reached the receiver (11 spans)")


if __name__ == "__main__":
    main()
