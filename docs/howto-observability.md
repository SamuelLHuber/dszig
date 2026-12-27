# Observability

## Observability

DSZig has the same three layers DSPy 3.5.0 has, on caller-reserved memory.

| Layer | DSPy 3.5.0 | DSZig | Leaves the process? | Check |
|---|---|---|---|---|
| History | `dspy.inspect_history()`, global list capped at 10,000 | `HistoryLog` on `Context.history`: FIFO over a fixed byte buffer and at most 10,000 entry slots; `inspect` renders, `dump`/`restore` persist JSONL | No (unless you `dump`) | Byte-exact `pretty_print_history` fixture, plain and colored |
| Callbacks | `dspy.configure(callbacks=[...])`, `BaseCallback` | `callback.Callback` list on `Context.callbacks` (plus per-instance `callbacks`); each `Event` is a start or end of `module`, `lm`, `adapter_format`, `adapter_parse`, `tool`, `evaluate` or optimizer `compile`, DSPy's `on_*_start/end` hooks | Only through your handler | `tests/callback.zig` replays DSPy 3.5.0 callback fixtures; `compile_callbacks_oracle.py` proves nested optimizer parentage, trainset input presence, compiled-program output exposure, failure delivery and recursion suppression |
| OTLP | OpenInference `DSPyInstrumentor` (Langfuse, Phoenix); MLflow autolog | `otel.Exporter`, a `callback.Callback` that sends OTLP/HTTP protobuf with OpenInference attributes; `otel.EnvConfig` reads the standard `OTEL_*` variables | Yes | `otel_oracle.py`: same span tree, kinds, status and attribute keys as DSPyInstrumentor on DSPy 3.5.0; compile tests decode optimizer parent spans and per-candidate `Evaluate.__call__` metric output; `otlp_env_receiver.py`: endpoint, headers and service name from `OTEL_*` reach a local OTLP receiver |

Callback semantics follow `dspy/utils/callback.py`: settings callbacks run
before instance callbacks, in registration order; each call gets an id and its
parent's id; end events run on success and failure; handlers return nothing,
so they cannot replace the result. `Module.__call__` (`dszig.call`, `Predict.call`) and each
sub-predictor call inside a composite module (e.g. ReAct) report a module call,
as Source does; a bare `forward` does not. Optimizer `compile` events expose the optimizer instance, typed borrowed views
of the student and trainset, and the trainset size at start; they expose the
compiled program as a typed borrowed `status.View` (or the error value) at end.
Nested different optimizers are parent/child calls; recursive re-entry into the
same compile frame is suppressed like DSPy `_ACTIVE_COMPILES`. Pointer-based
optimizers key suppression by instance identity. Value-receiver optimizers have
no stable instance address in Zig, so suppression is type-scoped for them; do
not rely on nesting two separately configured optimizers of the same value type.

```zig
var bytes: [8 * 1024 * 1024]u8 = undefined;
var slots: [dszig.history_log.max_entries]dszig.history_log.Span = undefined;
var history: dszig.HistoryLog = .init(io, &bytes, &slots);

var env: dszig.otel.EnvConfig = undefined; // fixed storage; must outlive the sink
try env.read(init.environ_map); // OTEL_EXPORTER_OTLP_*, OTEL_SERVICE_NAME
var client: std.http.Client = .{ .allocator = gpa, .io = io };
var http = env.httpSink(&client);
var exporter: dszig.otel.Exporter = try .init(gpa, io, http.sink(), env.config(.{}));
defer exporter.deinit();
const callbacks = [_]dszig.Callback{exporter.callback()};

ctx.history = &history;
ctx.callbacks = if (env.disabled) &.{} else &callbacks; // OTEL_SDK_DISABLED / OTEL_TRACES_EXPORTER=none
_ = try dszig.call(&program, ctx, input);
try history.inspect(stdout, 1, true, &scratch); // dspy.inspect_history(n=1)
```

`HttpSink` also takes an explicit `endpoint` and `headers` if you configure in
code instead.

**Environment variables** (OpenTelemetry SDK spec, as the Python OTLP exporter
reads them; copied once into the fixed `EnvConfig`, 2 KiB endpoint, 16 headers
in 8 KiB, 256-byte service name, else `error.OtelEnvTooLong`):

| Variable | Effect |
|---|---|
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | Full traces URL, used as is |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Base URL; DSZig appends `/v1/traces`. Default `http://localhost:4318/v1/traces` |
| `OTEL_EXPORTER_OTLP_HEADERS`, `OTEL_EXPORTER_OTLP_TRACES_HEADERS` | `key=value,key2=value2`, values percent-decoded; traces headers override same-named general ones |
| `OTEL_SERVICE_NAME` | `service.name` resource attribute; else `service.name` from `OTEL_RESOURCE_ATTRIBUTES`; else `Config.service_name` |
| `OTEL_EXPORTER_OTLP_PROTOCOL`, `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL` | Only `http/protobuf` (the default); `grpc` and `http/json` fail with `error.UnsupportedOtlpProtocol` |
| `OTEL_SDK_DISABLED=true`, `OTEL_TRACES_EXPORTER=none` | Sets `env.disabled` and skips the remaining variables; skip registering the exporter. Exporters other than `otlp` fail with `error.UnsupportedOtelExporter`. Empty variables count as unset |

Timeout, compression, certificate and other `OTEL_*` variables are not read:
export is synchronous, uncompressed and uses `std.http.Client`'s TLS defaults.
Only traces are exported; DSZig sends no OTLP metrics or logs.

**Langfuse** (EU shown; US is `https://us.cloud.langfuse.com/api/public/otel`):

```sh
export OTEL_EXPORTER_OTLP_ENDPOINT="https://cloud.langfuse.com/api/public/otel"
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic%20$(printf '%s' "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" | base64 -w0)"
export OTEL_SERVICE_NAME=my-app
```

Langfuse takes OTLP over HTTP only, which is what DSZig sends.

- **Phoenix:** `OTEL_EXPORTER_OTLP_ENDPOINT=http://<host>:6006`.
- **MLflow:** `OTEL_EXPORTER_OTLP_ENDPOINT=<tracking server>` and
  `OTEL_EXPORTER_OTLP_HEADERS=x-mlflow-experiment-id=<id>`. MLflow reads
  OpenInference spans. DSZig deliberately emits compile roots, nested optimizer
  children and per-candidate evaluation spans itself; it does not reproduce
  `mlflow.dspy.autolog()`'s Python-only callback injection or exact proprietary
  run layout. Registering `otel.Exporter` is the explicit hook.
- **Any OpenTelemetry Collector:** the default `http://localhost:4318`.

**Memory:** `Exporter.init` reserves everything once: `spans_max` open-span
slots of `span_bytes_max` attribute bytes, one batch of `batch_bytes_max`
finished spans, and one request frame. Nothing grows afterwards. A full batch is
sent before the next span is added. Attributes that do not fit their slot are
counted in the span's `dropped_attributes_count`, input and output values are
cut at `value_bytes_max` on a UTF-8 boundary, and spans beyond `spans_max` are
counted in `dropped_spans`. A failed export is counted in `export_failures` and
logged; it never fails the traced program. `deinit` sends the last batch.

**Differences from DSPyInstrumentor:** native signatures have no class name,
so the inner Predict span is always `Predict(StringSignature).forward`.
LM spans are named `LM.__call__`. Native ReAct sends tool turns as text, so LM
spans carry no `message.tool_calls` attributes. Token counts are set only when
the provider reports them.

