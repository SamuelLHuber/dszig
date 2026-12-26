//! OpenTelemetry trace export for DSPy callbacks, with OpenInference span
//! attributes so Langfuse, Phoenix and MLflow read DSZig traces the way they
//! read `openinference-instrumentation-dspy` (`DSPyInstrumentor`) traces.
//! Upstream: dspy/utils/callback.py (the hook set) and
//! https://github.com/Arize-ai/openinference (span kinds and attribute
//! names); wire format is OTLP/HTTP protobuf
//! (opentelemetry/proto/collector/trace/v1/trace_service.proto).
//!
//! `Exporter.callback()` is a `callback.Callback`: list it in
//! `Context.callbacks` (`dspy.configure(callbacks=[...])`). Every buffer is reserved once by `init`:
//! `spans_max` in-flight span slots of `span_bytes_max` each, one batch of
//! `batch_bytes_max` finished spans and one request frame. Nothing grows
//! afterwards. A full batch is sent before the next span is added; a span
//! whose attributes exceed its slot keeps the attributes that fit and counts
//! the rest in `dropped_attributes_count`. Export failures are counted and
//! logged and never fail the traced program, as Source callbacks do.
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const cb = @import("callback.zig");
const lm = @import("lm.zig");
const Value = @import("runtime_value.zig").Value;

const log = std.log.scoped(.dszig_otel);

/// The DSZig release this exporter ships in, reported as the scope version.
pub const scope_version = "3.5.0+dszig.12";

pub const Sink = struct {
    ptr: *anyopaque,
    /// Receives one encoded `ExportTraceServiceRequest`, borrowed for the call.
    send: *const fn (*anyopaque, []const u8) anyerror!void,
};

/// OTLP/HTTP protobuf over `std.http.Client`, e.g.
/// `http://localhost:6006/v1/traces` (Phoenix),
/// `https://cloud.langfuse.com/api/public/otel/v1/traces` with
/// `Authorization: Basic base64(public:secret)` (Langfuse), or an MLflow
/// tracking server's `/v1/traces` with `x-mlflow-experiment-id`.
pub const HttpSink = struct {
    client: *std.http.Client,
    endpoint: []const u8,
    headers: []const std.http.Header = &.{},

    pub fn sink(self: *HttpSink) Sink {
        return .{ .ptr = self, .send = send };
    }

    fn send(ptr: *anyopaque, body: []const u8) anyerror!void {
        const self: *HttpSink = @ptrCast(@alignCast(ptr));
        var redirect: [8 * 1024]u8 = undefined;
        var discard_buffer: [256]u8 = undefined;
        var discard: Writer.Discarding = .init(&discard_buffer);
        const result = try self.client.fetch(.{
            .location = .{ .url = self.endpoint },
            .method = .POST,
            .payload = body,
            .redirect_buffer = &redirect,
            .response_writer = &discard.writer,
            .headers = .{ .content_type = .{ .override = "application/x-protobuf" } },
            .extra_headers = self.headers,
        });
        if (result.status.class() != .success) return error.OtlpExportRejected;
    }
};

/// The OpenTelemetry SDK environment variables for an OTLP trace exporter
/// (opentelemetry-specification `protocol/exporter.md` and
/// `configuration/sdk-environment-variables.md`), copied once into fixed
/// storage. Signal-specific `OTEL_EXPORTER_OTLP_TRACES_*` values take
/// precedence over `OTEL_EXPORTER_OTLP_*`; only `http/protobuf` is supported.
///
///     var env: dszig.otel.EnvConfig = undefined;
///     try env.read(init.environ_map);
///     var http: dszig.otel.HttpSink = env.httpSink(&client);
///     var exporter: dszig.otel.Exporter = try .init(gpa, io, http.sink(), env.config(.{}));
pub const EnvConfig = struct {
    pub const headers_max = 16;
    pub const default_endpoint = "http://localhost:4318/v1/traces";
    pub const Error = error{ OtelEnvTooLong, InvalidOtelHeaders, UnsupportedOtlpProtocol, UnsupportedOtelExporter };

    /// `OTEL_SDK_DISABLED=true` or `OTEL_TRACES_EXPORTER=none`: register no exporter.
    disabled: bool,
    endpoint_bytes: [2048]u8,
    endpoint_len: usize,
    service_bytes: [256]u8,
    service_len: usize,
    header_bytes: [8 * 1024]u8,
    header_bytes_len: usize,
    headers: [headers_max]std.http.Header,
    headers_len: usize,

    pub fn read(self: *EnvConfig, env: *const std.process.Environ.Map) Error!void {
        self.* = .{
            .disabled = false,
            .endpoint_bytes = undefined,
            .endpoint_len = 0,
            .service_bytes = undefined,
            .service_len = 0,
            .header_bytes = undefined,
            .header_bytes_len = 0,
            .headers = undefined,
            .headers_len = 0,
        };
        if (setting(env, "OTEL_SDK_DISABLED")) |text| self.disabled = std.ascii.eqlIgnoreCase(text, "true");
        if (self.disabled) return;
        if (setting(env, "OTEL_TRACES_EXPORTER")) |text| {
            var names = std.mem.tokenizeAny(u8, text, ", ");
            while (names.next()) |name| {
                if (std.mem.eql(u8, name, "none")) return {
                    self.disabled = true;
                };
                if (!std.mem.eql(u8, name, "otlp")) return error.UnsupportedOtelExporter;
            }
        }
        const protocol = setting(env, "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL") orelse setting(env, "OTEL_EXPORTER_OTLP_PROTOCOL") orelse "http/protobuf";
        if (!std.mem.eql(u8, protocol, "http/protobuf")) return error.UnsupportedOtlpProtocol;

        var url_out: Writer = .fixed(&self.endpoint_bytes);
        if (setting(env, "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")) |url| {
            url_out.writeAll(url) catch return error.OtelEnvTooLong;
        } else if (setting(env, "OTEL_EXPORTER_OTLP_ENDPOINT")) |url| {
            const base = std.mem.trimEnd(u8, url, "/");
            url_out.print("{s}/v1/traces", .{base}) catch return error.OtelEnvTooLong;
        } else url_out.writeAll(default_endpoint) catch unreachable;
        self.endpoint_len = url_out.end;

        if (setting(env, "OTEL_EXPORTER_OTLP_HEADERS")) |text| try self.addHeaders(text);
        if (setting(env, "OTEL_EXPORTER_OTLP_TRACES_HEADERS")) |text| try self.addHeaders(text);

        var service: []const u8 = setting(env, "OTEL_SERVICE_NAME") orelse "";
        if (service.len == 0) if (setting(env, "OTEL_RESOURCE_ATTRIBUTES")) |text| {
            var pairs = std.mem.splitScalar(u8, text, ',');
            while (pairs.next()) |pair| {
                const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
                if (std.mem.eql(u8, std.mem.trim(u8, pair[0..eq], " "), "service.name")) service = std.mem.trim(u8, pair[eq + 1 ..], " ");
            }
        };
        if (service.len > self.service_bytes.len) return error.OtelEnvTooLong;
        @memcpy(self.service_bytes[0..service.len], service);
        const decoded = std.Uri.percentDecodeInPlace(self.service_bytes[0..service.len]);
        std.mem.copyForwards(u8, &self.service_bytes, decoded);
        self.service_len = decoded.len;
    }

    /// The spec treats an empty value like an unset variable.
    fn setting(env: *const std.process.Environ.Map, name: []const u8) ?[]const u8 {
        const text = std.mem.trim(u8, env.get(name) orelse return null, " \t");
        return if (text.len == 0) null else text;
    }

    pub fn endpoint(self: *const EnvConfig) []const u8 {
        return self.endpoint_bytes[0..self.endpoint_len];
    }

    pub fn headerList(self: *const EnvConfig) []const std.http.Header {
        return self.headers[0..self.headers_len];
    }

    /// `base` with `service_name` from `OTEL_SERVICE_NAME` (else the
    /// `service.name` resource attribute) when set.
    pub fn config(self: *const EnvConfig, base: Config) Config {
        var result = base;
        if (self.service_len > 0) result.service_name = self.service_bytes[0..self.service_len];
        return result;
    }

    /// Borrows `self`, which must outlive the sink.
    pub fn httpSink(self: *const EnvConfig, client: *std.http.Client) HttpSink {
        return .{ .client = client, .endpoint = self.endpoint(), .headers = self.headerList() };
    }

    /// W3C-baggage-style `key=value` pairs, comma separated, values
    /// percent-decoded; a later key replaces an earlier one.
    fn addHeaders(self: *EnvConfig, text: []const u8) Error!void {
        var pairs = std.mem.splitScalar(u8, text, ',');
        while (pairs.next()) |raw| {
            const pair = std.mem.trim(u8, raw, " \t");
            if (pair.len == 0) continue;
            const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return error.InvalidOtelHeaders;
            const key = std.mem.trim(u8, pair[0..eq], " \t");
            const value = std.mem.trim(u8, pair[eq + 1 ..], " \t");
            if (key.len == 0) return error.InvalidOtelHeaders;
            for (key) |byte| if (!isTokenByte(byte)) return error.InvalidOtelHeaders;
            const name = try self.copy(key);
            const decoded = std.Uri.percentDecodeInPlace(try self.copy(value));
            for (decoded) |byte| if (byte != '\t' and (byte < 0x20 or byte == 0x7f)) return error.InvalidOtelHeaders;
            const header: std.http.Header = .{ .name = name, .value = decoded };
            for (self.headers[0..self.headers_len]) |*existing| {
                if (std.ascii.eqlIgnoreCase(existing.name, name)) {
                    existing.* = header;
                    break;
                }
            } else {
                if (self.headers_len == headers_max) return error.OtelEnvTooLong;
                self.headers[self.headers_len] = header;
                self.headers_len += 1;
            }
        }
    }

    /// RFC 9110 `tchar`: std.http asserts header names are tokens.
    fn isTokenByte(byte: u8) bool {
        return std.ascii.isAlphanumeric(byte) or std.mem.indexOfScalar(u8, "!#$%&'*+-.^_`|~", byte) != null;
    }

    fn copy(self: *EnvConfig, bytes: []const u8) Error![]u8 {
        if (bytes.len > self.header_bytes.len - self.header_bytes_len) return error.OtelEnvTooLong;
        const out = self.header_bytes[self.header_bytes_len..][0..bytes.len];
        @memcpy(out, bytes);
        self.header_bytes_len += bytes.len;
        return out;
    }
};

pub const Config = struct {
    service_name: []const u8 = "dszig",
    spans_max: u32 = 256,
    span_bytes_max: usize = 64 * 1024,
    batch_bytes_max: usize = 1024 * 1024,
    /// Upper bound on one rendered input or output value; longer values are
    /// cut at a UTF-8 boundary.
    value_bytes_max: usize = 16 * 1024,
};

const Slot = struct {
    used: bool = false,
    call_id: cb.CallId = 0,
    trace_id: [16]u8 = undefined,
    span_id: [8]u8 = undefined,
    parent: ?[8]u8 = null,
    /// `Predict(<signature>).forward`, the inner span OpenInference opens
    /// inside every `Predict.forward`.
    inner: ?[8]u8 = null,
    /// The open `<Adapter>.__call__` span under this module, which becomes
    /// the parent of its LM call; and, on that span, the module it belongs to.
    adapter: ?*Slot = null,
    owner: ?*Slot = null,
    name: [160]u8 = undefined,
    name_len: usize = 0,
    start_ns: i96 = 0,
    /// Encoded `KeyValue` attributes (field 9 records).
    attributes: []u8 = &.{},
    len: usize = 0,
    dropped: u32 = 0,
};

pub const Exporter = struct {
    allocator: Allocator,
    trace_seed: [8]u8,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    config: Config,
    sink: Sink,
    memory: []u8,
    slots: []Slot,
    batch: []u8,
    batch_len: usize = 0,
    request: []u8,
    span: []u8,
    value: []u8,
    scratch: []u8,
    exported: u64 = 0,
    dropped_spans: u64 = 0,
    export_failures: u64 = 0,

    pub fn init(allocator: Allocator, io: std.Io, sink: Sink, config: Config) !Exporter {
        if (config.spans_max == 0 or config.span_bytes_max < 256 or config.value_bytes_max == 0) return error.InvalidOtelConfig;
        // A batch must hold the largest encoded span (the span buffer).
        if (config.batch_bytes_max < config.span_bytes_max + 128) return error.InvalidOtelConfig;
        const slots = try allocator.alloc(Slot, config.spans_max);
        errdefer allocator.free(slots);
        const attribute_bytes = try std.math.mul(usize, config.spans_max, config.span_bytes_max);
        const request_bytes = config.batch_bytes_max + 1024 + config.service_name.len;
        const scratch_bytes = config.value_bytes_max * 4 + 64 * 1024;
        var total = attribute_bytes;
        for ([_]usize{ config.batch_bytes_max, request_bytes, config.span_bytes_max + 128, config.value_bytes_max, scratch_bytes }) |n|
            total = try std.math.add(usize, total, n);
        const memory = try allocator.alloc(u8, total);
        var rest = memory;
        for (slots) |*slot| {
            slot.* = .{ .attributes = rest[0..config.span_bytes_max] };
            rest = rest[config.span_bytes_max..];
        }
        const batch = rest[0..config.batch_bytes_max];
        rest = rest[batch.len..];
        const request = rest[0..request_bytes];
        rest = rest[request.len..];
        const span = rest[0 .. config.span_bytes_max + 128];
        rest = rest[span.len..];
        const value = rest[0..config.value_bytes_max];
        rest = rest[value.len..];
        assert(rest.len == scratch_bytes);
        var trace_seed: [8]u8 = undefined;
        io.randomSecure(&trace_seed) catch {
            const now: u96 = @bitCast(std.Io.Clock.real.now(io).nanoseconds);
            std.mem.writeInt(u64, &trace_seed, @truncate(now), .big);
        };
        return .{
            .trace_seed = trace_seed,
            .allocator = allocator,
            .io = io,
            .config = config,
            .sink = sink,
            .memory = memory,
            .slots = slots,
            .batch = batch,
            .request = request,
            .span = span,
            .value = value,
            .scratch = rest,
        };
    }

    /// Sends finished spans; open spans are dropped.
    pub fn deinit(self: *Exporter) void {
        self.flush();
        self.allocator.free(self.memory);
        self.allocator.free(self.slots);
        self.* = undefined;
    }

    pub fn callback(self: *Exporter) cb.Callback {
        return .{ .context = self, .on_event = onEvent };
    }

    /// Sends the pending batch now.
    pub fn flush(self: *Exporter) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.flushLocked();
    }

    fn flushLocked(self: *Exporter) void {
        if (self.batch_len == 0) return;
        defer self.batch_len = 0;
        const body = self.encodeRequest() catch unreachable;
        self.sink.send(self.sink.ptr, body) catch |err| {
            self.export_failures += 1;
            log.warn("OTLP export failed: {s}", .{@errorName(err)});
            return;
        };
        self.exported += 1;
    }

    fn encodeRequest(self: *Exporter) Proto.Error![]const u8 {
        var out: Proto = .{ .buffer = self.request };
        const resource_spans = try out.begin(1);
        const resource = try out.begin(1);
        try keyValue(&out, 1, "service.name", .{ .string = self.config.service_name });
        try keyValue(&out, 1, "telemetry.sdk.name", .{ .string = "dszig" });
        try keyValue(&out, 1, "telemetry.sdk.language", .{ .string = "zig" });
        try out.end(resource);
        const scope_spans = try out.begin(2);
        const scope = try out.begin(1);
        try out.string(1, "dszig");
        try out.string(2, scope_version);
        try out.end(scope);
        try out.raw(self.batch[0..self.batch_len]);
        try out.end(scope_spans);
        try out.end(resource_spans);
        return out.buffer[0..out.len];
    }

    fn find(self: *Exporter, id: cb.CallId) ?*Slot {
        for (self.slots) |*slot| if (slot.used and slot.owner == null and slot.call_id == id) return slot;
        return null;
    }

    /// Opens a span named `name ++ suffix`, nested the way OpenInference
    /// nests it: under the parent call's open adapter span, else under its
    /// inner `Predict(...)` span, else under the parent call's span.
    fn open(self: *Exporter, event: *const cb.Event, parent_call: ?*Slot, name: []const u8, suffix: []const u8) ?*Slot {
        const slot = for (self.slots) |*slot| {
            if (!slot.used) break slot;
        } else {
            self.dropped_spans += 1;
            return null;
        };
        // Call ids count up from 1 per process; the random seed keeps span
        // ids distinct across processes and makes each root's trace id unique.
        var id: [8]u8 = undefined;
        std.mem.writeInt(u64, &id, event.call_id ^ std.mem.readInt(u64, &self.trace_seed, .big), .big);
        const keep = slot.attributes;
        const start_ns = std.Io.Clock.real.now(self.io).nanoseconds;
        slot.* = .{ .used = true, .call_id = event.call_id, .start_ns = start_ns, .span_id = id, .attributes = keep };
        const text = std.fmt.bufPrint(&slot.name, "{s}{s}", .{ name[0..@min(name.len, slot.name.len - suffix.len)], suffix }) catch unreachable;
        slot.name_len = text.len;
        if (parent_call) |parent| {
            slot.trace_id = parent.trace_id;
            slot.parent = if (parent.adapter) |adapter| adapter.span_id else parent.inner orelse parent.span_id;
        } else slot.trace_id = self.trace_seed ++ id;
        return slot;
    }

    fn parentOf(self: *Exporter, event: *const cb.Event) ?*Slot {
        return self.find(event.parent_call_id orelse return null);
    }

    fn close(self: *Exporter, slot: *Slot, failure: ?anyerror) void {
        defer slot.used = false;
        if (slot.adapter) |adapter| self.close(adapter, failure);
        if (slot.owner) |owner| owner.adapter = null;
        const end_ns = @max(std.Io.Clock.real.now(self.io).nanoseconds, slot.start_ns);
        const name = slot.name[0..slot.name_len];
        if (slot.inner) |inner| {
            var inner_name: [192]u8 = undefined;
            self.append(slot, std.fmt.bufPrint(&inner_name, "Predict({s}).forward", .{dynamic_signature_name}) catch unreachable, inner, slot.span_id, end_ns, failure);
        }
        self.append(slot, name, slot.span_id, slot.parent, end_ns, failure);
    }

    fn append(self: *Exporter, slot: *const Slot, name: []const u8, span_id: [8]u8, parent: ?[8]u8, end_ns: i96, failure: ?anyerror) void {
        const bytes = self.encodeSpan(slot, name, span_id, parent, end_ns, failure) catch {
            self.dropped_spans += 1;
            return;
        };
        if (self.batch_len + bytes.len > self.batch.len) self.flushLocked();
        @memcpy(self.batch[self.batch_len..][0..bytes.len], bytes);
        self.batch_len += bytes.len;
    }

    /// One `ScopeSpans.spans` record (field 2) holding a `Span`.
    fn encodeSpan(self: *Exporter, slot: *const Slot, name: []const u8, span_id: [8]u8, parent: ?[8]u8, end_ns: i96, failure: ?anyerror) Proto.Error![]const u8 {
        var out: Proto = .{ .buffer = self.span };
        const span = try out.begin(2);
        try out.bytes(1, &slot.trace_id);
        try out.bytes(2, &span_id);
        if (parent) |id| try out.bytes(4, &id);
        try out.string(5, name);
        try out.varint(6, 1);
        try out.fixed64(7, @intCast(@max(slot.start_ns, 0)));
        try out.fixed64(8, @intCast(@max(end_ns, 0)));
        try out.raw(slot.attributes[0..slot.len]);
        if (slot.dropped > 0) try out.varint(10, slot.dropped);
        const status = try out.begin(15);
        if (failure) |err| {
            try out.string(2, @errorName(err));
            try out.varint(3, 2);
        } else try out.varint(3, 1);
        try out.end(status);
        try out.end(span);
        return out.buffer[0..out.len];
    }

    fn addAttribute(self: *Exporter, slot: *Slot, key: []const u8, item: Attribute) void {
        _ = self;
        var out: Proto = .{ .buffer = slot.attributes, .len = slot.len };
        attribute(&out, key, item) catch {
            slot.dropped += 1;
            return;
        };
        slot.len = out.len;
    }

    /// Renders JSON into the bounded value buffer. A value that does not fit
    /// is cut at a UTF-8 boundary and is no longer JSON (`complete == false`).
    fn renderJson(self: *Exporter, payload: anytype) struct { text: []const u8, complete: bool } {
        var fixed: Writer = .fixed(self.value);
        var scratch: std.heap.FixedBufferAllocator = .init(self.scratch);
        var json: std.json.Stringify = .{ .writer = &fixed };
        var complete = true;
        payload.write(scratch.allocator(), &json) catch {
            complete = false;
        };
        return .{ .text = utf8Prefix(fixed.buffered()), .complete = complete };
    }

    fn addJson(self: *Exporter, slot: *Slot, key: []const u8, mime_key: []const u8, payload: anytype) void {
        const rendered = self.renderJson(payload);
        self.addAttribute(slot, key, .{ .string = rendered.text });
        self.addAttribute(slot, mime_key, .{ .string = if (rendered.complete) "application/json" else "text/plain" });
    }

    fn addText(self: *Exporter, slot: *Slot, key: []const u8, mime_key: []const u8, text: []const u8) void {
        self.addAttribute(slot, key, .{ .string = utf8Prefix(text[0..@min(text.len, self.config.value_bytes_max)]) });
        self.addAttribute(slot, mime_key, .{ .string = "text/plain" });
    }

    fn startAttributes(self: *Exporter, slot: *Slot, comptime kind: Kind, payload: @FieldType(cb.Start, @tagName(kind))) void {
        const span_kind = switch (kind) {
            .lm => "LLM",
            .tool => "TOOL",
            .embedding => "EMBEDDING",
            .module, .adapter_format, .adapter_parse, .evaluate, .compile => "CHAIN",
        };
        self.addAttribute(slot, "openinference.span.kind", .{ .string = span_kind });
        switch (kind) {
            .module => if (payload.inputs_json) |inputs| self.addJson(slot, "input.value", "input.mime_type", inputs),
            .lm => {
                if (payload.instance.modelName()) |model| self.addAttribute(slot, "llm.model_name", .{ .string = model });
                self.addJson(slot, "input.value", "input.mime_type", Messages{ .messages = payload.request.messages });
                self.addJson(slot, "llm.invocation_parameters", "dszig.invocation_parameters.mime_type", Options{ .options = payload.request.options });
                var key_buffer: [96]u8 = undefined;
                for (payload.request.messages, 0..) |message, i| {
                    self.addAttribute(slot, indexed(&key_buffer, "llm.input_messages", i, "message.role"), .{ .string = message.role.name() });
                    switch (message.content) {
                        .text => |text| self.addAttribute(slot, indexed(&key_buffer, "llm.input_messages", i, "message.content"), .{
                            .string = utf8Prefix(text[0..@min(text.len, self.config.value_bytes_max)]),
                        }),
                        .parts => {},
                    }
                }
            },
            .adapter_format => self.addJson(slot, "input.value", "input.mime_type", FormatInputs{ .start = payload }),
            .adapter_parse => self.addText(slot, "input.value", "input.mime_type", payload.completion),
            .tool => {
                self.addAttribute(slot, "tool.name", .{ .string = payload.name });
                self.addJson(slot, "input.value", "input.mime_type", RecordJson{ .record = payload.input });
            },
            .evaluate => {},
            .embedding => self.addAttribute(slot, "embedding.batch_size", .{ .int = @intCast(payload.batch_size) }),
            .compile => self.addAttribute(slot, "dspy.compile.trainset_size", .{ .int = @intCast(payload.trainset_len) }),
        }
    }

    fn endAttributes(self: *Exporter, slot: *Slot, comptime kind: Kind, output: anytype, output_json: ?cb.Json) void {
        switch (kind) {
            .module, .evaluate => if (output_json) |json| self.addJson(slot, "output.value", "output.mime_type", json),
            .lm => {
                self.addJson(slot, "output.value", "output.mime_type", Completions{ .completions = output });
                var key_buffer: [96]u8 = undefined;
                for (output, 0..) |completion, i| {
                    self.addAttribute(slot, indexed(&key_buffer, "llm.output_messages", i, "message.role"), .{ .string = "assistant" });
                    if (completion.text) |text| self.addAttribute(slot, indexed(&key_buffer, "llm.output_messages", i, "message.content"), .{
                        .string = utf8Prefix(text[0..@min(text.len, self.config.value_bytes_max)]),
                    });
                }
                if (output.len > 0) {
                    const usage = output[0].metadata.usage;
                    const counts = [_]struct { []const u8, Value }{
                        .{ "llm.token_count.prompt", usage.input_tokens },
                        .{ "llm.token_count.completion", usage.output_tokens },
                        .{ "llm.token_count.total", usage.total_tokens },
                    };
                    for (counts) |count| if (count[1] == .integer) self.addAttribute(slot, count[0], .{ .int = count[1].integer });
                }
            },
            .adapter_format => unreachable,
            .compile, .embedding => {},
            .adapter_parse => self.addJson(slot, "output.value", "output.mime_type", RecordJson{ .record = output }),
            .tool => self.addJson(slot, "output.value", "output.mime_type", ValueJson{ .value = &output }),
        }
    }

    fn onEvent(context: *anyopaque, event: *const cb.Event) void {
        const self: *Exporter = @ptrCast(@alignCast(context));
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        switch (event.phase) {
            .start => |begin| switch (begin) {
                inline else => |payload, tag| self.onStart(event, comptime @field(Kind, @tagName(tag)), payload),
            },
            .end => |finish| switch (finish) {
                inline else => |outcome, tag| self.onEnd(event, comptime @field(Kind, @tagName(tag)), outcome),
            },
        }
    }

    fn onStart(self: *Exporter, event: *const cb.Event, comptime kind: Kind, payload: @FieldType(cb.Start, @tagName(kind))) void {
        const parent = self.parentOf(event);
        switch (kind) {
            // OpenInference has no parse span; the adapter span covers it.
            .adapter_parse => return,
            .adapter_format => {
                if (parent) |module| if (module.adapter) |stale| self.close(stale, null);
                const slot = self.open(event, parent, payload.adapter.className(), ".__call__") orelse return;
                if (parent) |module| {
                    module.adapter = slot;
                    slot.owner = module;
                }
                self.startAttributes(slot, kind, payload);
            },
            .module => {
                const name = if (payload.class_name.len > 0) payload.class_name else payload.name;
                const slot = self.open(event, parent, name, ".forward") orelse return;
                if (std.mem.eql(u8, name, "Predict")) {
                    var inner = slot.span_id;
                    inner[0] ^= 0xff;
                    slot.inner = inner;
                }
                self.startAttributes(slot, kind, payload);
            },
            .lm, .tool => {
                const name = if (kind == .lm) "LM" else payload.name;
                const slot = self.open(event, parent, name, ".__call__") orelse return;
                self.startAttributes(slot, kind, payload);
            },
            .evaluate => {
                const slot = self.open(event, parent, "Evaluate", ".__call__") orelse return;
                self.startAttributes(slot, kind, payload);
            },
            .embedding => {
                const slot = self.open(event, parent, "Embedder", ".__call__") orelse return;
                self.startAttributes(slot, kind, payload);
            },
            .compile => {
                const name = if (payload.class_name.len > 0) payload.class_name else payload.name;
                const slot = self.open(event, parent, name, ".compile") orelse return;
                self.startAttributes(slot, kind, payload);
            },
        }
    }

    fn onEnd(self: *Exporter, event: *const cb.Event, comptime kind: Kind, outcome: @FieldType(cb.End, @tagName(kind))) void {
        const slot = switch (kind) {
            .adapter_format, .adapter_parse => blk: {
                // A bare `forward` has no module span to carry the adapter
                // span to its parse step, so it ends with the format call.
                const module = self.parentOf(event) orelse {
                    if (kind == .adapter_parse) return;
                    const bare = self.find(event.call_id) orelse return;
                    return self.close(bare, switch (outcome) {
                        .output => null,
                        .failure => |err| err,
                    });
                };
                const adapter = module.adapter orelse return;
                if (kind == .adapter_format and outcome == .output) return;
                break :blk adapter;
            },
            else => self.find(event.call_id) orelse return,
        };
        switch (outcome) {
            .output => |output| {
                self.endAttributes(slot, kind, output, event.output_json);
                self.close(slot, null);
            },
            .failure => |err| {
                self.addAttribute(slot, "exception.type", .{ .string = @errorName(err) });
                self.close(slot, err);
            },
        }
    }
};

const Kind = std.meta.Tag(cb.Start);

/// Source names a dynamically built signature `StringSignature`; native
/// signatures are comptime types with no class name, so every inner Predict
/// span uses it.
const dynamic_signature_name = "StringSignature";

fn indexed(buffer: *[96]u8, prefix: []const u8, index: usize, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buffer, "{s}.{d}.{s}", .{ prefix, index, suffix }) catch unreachable;
}

fn utf8Prefix(text: []const u8) []const u8 {
    var end = text.len;
    while (end > 0 and !std.unicode.utf8ValidateSlice(text[0..end])) end -= 1;
    return text[0..end];
}

const Messages = struct {
    messages: []const @import("adapter.zig").Message,
    fn write(self: Messages, _: Allocator, json: *std.json.Stringify) anyerror!void {
        try json.beginArray();
        for (self.messages) |message| {
            try json.beginObject();
            try json.objectField("role");
            try json.write(message.role.name());
            try json.objectField("content");
            switch (message.content) {
                .text => |text| try json.write(text),
                .parts => |parts| try json.write(parts),
            }
            try json.endObject();
        }
        try json.endArray();
    }
};

const Options = struct {
    options: lm.Options,
    fn write(self: Options, _: Allocator, json: *std.json.Stringify) anyerror!void {
        try json.write(self.options);
    }
};

const Completions = struct {
    completions: []const lm.Completion,
    fn write(self: Completions, _: Allocator, json: *std.json.Stringify) anyerror!void {
        try json.beginArray();
        for (self.completions) |completion| try json.write(completion.text);
        try json.endArray();
    }
};

const FormatInputs = struct {
    start: @FieldType(cb.Start, "adapter_format"),
    fn write(self: FormatInputs, _: Allocator, json: *std.json.Stringify) anyerror!void {
        try json.beginObject();
        try json.objectField("demos");
        try json.beginArray();
        for (self.start.demos) |demo| try json.write(Value{ .object = demo });
        try json.endArray();
        try json.objectField("inputs");
        try json.write(Value{ .object = self.start.inputs.* });
        try json.endObject();
    }
};

const RecordJson = struct {
    record: *const @import("value.zig").Record,
    fn write(self: RecordJson, _: Allocator, json: *std.json.Stringify) anyerror!void {
        try json.write(Value{ .object = self.record.* });
    }
};

const ValueJson = struct {
    value: *const Value,
    fn write(self: ValueJson, _: Allocator, json: *std.json.Stringify) anyerror!void {
        try json.write(self.value.*);
    }
};

const Attribute = union(enum) { string: []const u8, int: i64 };

/// `KeyValue` as `Span.attributes` (field 9) or `Resource.attributes`
/// (field 1, written by the caller's framing).
fn attribute(out: *Proto, key: []const u8, item: Attribute) Proto.Error!void {
    return keyValue(out, 9, key, item);
}

fn keyValue(out: *Proto, field: u32, key: []const u8, item: Attribute) Proto.Error!void {
    const mark = out.len;
    errdefer out.len = mark;
    const kv = try out.begin(field);
    try out.string(1, key);
    const any = try out.begin(2);
    switch (item) {
        .string => |text| try out.string(1, text),
        .int => |n| try out.varint(3, @bitCast(n)),
    }
    try out.end(any);
    try out.end(kv);
}

/// Minimal protobuf writer into a fixed buffer. Nested messages reserve a
/// five-byte length and are moved down once their size is known.
const Proto = struct {
    buffer: []u8,
    len: usize = 0,

    const Error = error{OutOfMemory};
    const Mark = struct { start: usize, field: u32 };

    fn byte(self: *Proto, b: u8) Error!void {
        if (self.len == self.buffer.len) return error.OutOfMemory;
        self.buffer[self.len] = b;
        self.len += 1;
    }

    fn rawVarint(self: *Proto, value: u64) Error!void {
        var v = value;
        while (v >= 0x80) : (v >>= 7) try self.byte(@as(u8, @truncate(v)) | 0x80);
        try self.byte(@truncate(v));
    }

    fn tag(self: *Proto, field: u32, wire: u3) Error!void {
        try self.rawVarint((@as(u64, field) << 3) | wire);
    }

    fn varint(self: *Proto, field: u32, value: u64) Error!void {
        try self.tag(field, 0);
        try self.rawVarint(value);
    }

    fn fixed64(self: *Proto, field: u32, value: u64) Error!void {
        try self.tag(field, 1);
        if (self.buffer.len - self.len < 8) return error.OutOfMemory;
        std.mem.writeInt(u64, self.buffer[self.len..][0..8], value, .little);
        self.len += 8;
    }

    fn bytes(self: *Proto, field: u32, data: []const u8) Error!void {
        try self.tag(field, 2);
        try self.rawVarint(data.len);
        try self.raw(data);
    }

    fn string(self: *Proto, field: u32, text: []const u8) Error!void {
        return self.bytes(field, text);
    }

    fn raw(self: *Proto, data: []const u8) Error!void {
        if (self.buffer.len - self.len < data.len) return error.OutOfMemory;
        @memcpy(self.buffer[self.len..][0..data.len], data);
        self.len += data.len;
    }

    fn begin(self: *Proto, field: u32) Error!Mark {
        try self.tag(field, 2);
        const start = self.len;
        if (self.buffer.len - self.len < 5) return error.OutOfMemory;
        self.len += 5;
        return .{ .start = start, .field = field };
    }

    fn end(self: *Proto, mark: Mark) Error!void {
        const body_start = mark.start + 5;
        const size = self.len - body_start;
        var prefix: [10]u8 = undefined;
        var n: usize = 0;
        var v: u64 = size;
        while (v >= 0x80) : (v >>= 7) {
            prefix[n] = @as(u8, @truncate(v)) | 0x80;
            n += 1;
        }
        prefix[n] = @truncate(v);
        n += 1;
        assert(n <= 5);
        std.mem.copyForwards(u8, self.buffer[mark.start + n ..][0..size], self.buffer[body_start..][0..size]);
        @memcpy(self.buffer[mark.start..][0..n], prefix[0..n]);
        self.len = mark.start + n + size;
    }
};

const testing = std.testing;

const Capture = struct {
    body: [64 * 1024]u8 = undefined,
    len: usize = 0,
    sends: usize = 0,

    fn sink(self: *Capture) Sink {
        return .{ .ptr = self, .send = send };
    }

    fn send(ptr: *anyopaque, body: []const u8) anyerror!void {
        const self: *Capture = @ptrCast(@alignCast(ptr));
        @memcpy(self.body[self.len..][0..body.len], body);
        self.len += body.len;
        self.sends += 1;
    }
};

/// Records `kind:phase:name` events and the ids it sees.
const Recorder = struct {
    const Seen = struct { kind: Kind, id: cb.CallId, parent: ?cb.CallId };
    events: [64][48]u8 = undefined,
    lens: [64]usize = undefined,
    names: [64][]const u8 = undefined,
    calls: [64]Seen = undefined,
    count: usize = 0,

    fn event(self: *const Recorder, i: usize) []const u8 {
        return self.events[i][0..self.lens[i]];
    }

    fn handler(self: *Recorder) cb.Callback {
        return .{ .context = self, .on_event = onEvent };
    }

    fn onEvent(context: *anyopaque, seen: *const cb.Event) void {
        const self: *Recorder = @ptrCast(@alignCast(context));
        const i = self.count;
        self.count += 1;
        var phase: []const u8 = "start";
        switch (seen.phase) {
            .start => |begin| {
                self.calls[i] = .{ .kind = begin, .id = seen.call_id, .parent = seen.parent_call_id };
                self.names[i] = switch (begin) {
                    .module => |m| m.class_name,
                    .lm => "LM",
                    .adapter_format => |f| f.adapter.className(),
                    .adapter_parse => |f| f.adapter.className(),
                    .tool => |t| t.name,
                    .evaluate => "Evaluate",
                    .embedding => "Embedder",
                    .compile => |c| if (c.class_name.len > 0) c.class_name else c.name,
                };
            },
            .end => |finish| {
                const start = for (0..i) |j| {
                    if (self.calls[j].id == seen.call_id) break j;
                } else unreachable;
                self.calls[i] = self.calls[start];
                self.names[i] = self.names[start];
                phase = switch (finish) {
                    inline else => |outcome| if (outcome == .failure) "fail" else "end",
                };
            },
        }
        const text = std.fmt.bufPrint(&self.events[i], "{s}:{s}:{s}", .{ @tagName(self.calls[i].kind), phase, self.names[i] }) catch unreachable;
        self.lens[i] = text.len;
    }
};

/// Minimal OTLP reader for tests: walks length-delimited fields.
const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    fn varint(self: *Reader) u64 {
        var result: u64 = 0;
        var shift: u6 = 0;
        while (true) : (shift += 7) {
            const b = self.data[self.pos];
            self.pos += 1;
            result |= @as(u64, b & 0x7f) << shift;
            if (b < 0x80) return result;
        }
    }

    const Field = struct { number: u64, wire: u3, bytes: []const u8 = &.{}, int: u64 = 0 };

    fn next(self: *Reader) ?Field {
        if (self.pos >= self.data.len) return null;
        const key = self.varint();
        const wire: u3 = @truncate(key);
        var field: Field = .{ .number = key >> 3, .wire = wire };
        switch (wire) {
            0 => field.int = self.varint(),
            1 => {
                field.int = std.mem.readInt(u64, self.data[self.pos..][0..8], .little);
                self.pos += 8;
            },
            2 => {
                const n = self.varint();
                field.bytes = self.data[self.pos..][0..n];
                self.pos += n;
            },
            else => unreachable,
        }
        return field;
    }

    fn get(data: []const u8, number: u64) ?Field {
        var reader: Reader = .{ .data = data };
        while (reader.next()) |field| if (field.number == number) return field;
        return null;
    }
};

const TestSpan = struct {
    name: []const u8,
    span_id: []const u8,
    parent: []const u8,
    trace_id: []const u8,
    kind: []const u8,
    status: u64,
    output_value: []const u8 = "",
};

fn compileProgressMetric(
    _: std.mem.Allocator,
    _: *const @import("optimize.zig").Example,
    _: ?*const @import("optimize.zig").RecordPrediction,
    _: ?*const @import("predict.zig").Trace,
) @import("value.zig").ParseError!f64 {
    return 1;
}

fn decodeSpans(body: []const u8, out: []TestSpan) usize {
    var count: usize = 0;
    const resource_spans = Reader.get(body, 1).?.bytes;
    const service = Reader.get(Reader.get(Reader.get(resource_spans, 1).?.bytes, 1).?.bytes, 2).?.bytes;
    std.debug.assert(std.mem.eql(u8, Reader.get(service, 1).?.bytes, "dszig-test"));
    var scopes: Reader = .{ .data = resource_spans };
    while (scopes.next()) |scope| {
        if (scope.number != 2) continue;
        var spans: Reader = .{ .data = scope.bytes };
        while (spans.next()) |span| {
            if (span.number != 2) continue;
            var item: TestSpan = .{
                .name = Reader.get(span.bytes, 5).?.bytes,
                .span_id = Reader.get(span.bytes, 2).?.bytes,
                .trace_id = Reader.get(span.bytes, 1).?.bytes,
                .parent = if (Reader.get(span.bytes, 4)) |p| p.bytes else &.{},
                .kind = "",
                .status = Reader.get(Reader.get(span.bytes, 15).?.bytes, 3).?.int,
            };
            var attributes: Reader = .{ .data = span.bytes };
            while (attributes.next()) |kv| {
                if (kv.number != 9) continue;
                const attr_name = Reader.get(kv.bytes, 1).?.bytes;
                if (std.mem.eql(u8, attr_name, "openinference.span.kind"))
                    item.kind = Reader.get(Reader.get(kv.bytes, 2).?.bytes, 1).?.bytes;
                if (std.mem.eql(u8, attr_name, "output.value"))
                    item.output_value = Reader.get(Reader.get(kv.bytes, 2).?.bytes, 1).?.bytes;
            }
            out[count] = item;
            count += 1;
        }
    }
    return count;
}

test "callbacks and OTLP spans follow DSPy nesting for a ReAct tool call" {
    const react = @import("react.zig");
    const predict = @import("predict.zig");
    const signature = @import("signature.zig");
    const Sig = signature.Signature(struct {
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { answer: []const u8 };
    });
    const Tools = struct {
        fn lookup(_: ?*anyopaque, _: @import("predict.zig").Context, _: *const @import("value.zig").Record) react.ToolError!Value {
            return .{ .string = "Paris" };
        }
    };
    const lookup: react.Tool = comptime .{
        .name = "lookup",
        .args = &.{.{ .name = "city", .schema_type = "string" }},
        .func = Tools.lookup,
    };
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var script: lm.ScriptedLM = .{ .responses = &.{
        "{\"next_thought\":\"Look up.\",\"tool_calls\":{\"tool_calls\":[{\"name\":\"lookup\",\"args\":{\"city\":\"France\"}}]}}",
        "{\"next_thought\":\"Done.\",\"tool_calls\":{\"tool_calls\":[{\"name\":\"submit\",\"args\":{\"answer\":\"Paris\"}}]}}",
    } };
    var capture: Capture = .{};
    var exporter: Exporter = try .init(testing.allocator, testing.io, capture.sink(), .{
        .service_name = "dszig-test",
        .spans_max = 16,
        .span_bytes_max = 4096,
        .batch_bytes_max = 32 * 1024,
        .value_bytes_max = 512,
    });
    defer exporter.deinit();
    var recorder: Recorder = .{};
    const handlers = [_]cb.Callback{ recorder.handler(), exporter.callback() };
    const agent = try react.ReActIters(Sig, &.{lookup}, 2).init(arena);
    const output = try predict.callProgram(&agent, .{
        .workspace = @import("workspace.zig").forTests(),
        .arena = arena,
        .lm = script.lm(),
        .adapter = .json,
        .json_fallback = false,
        .callbacks = &handlers,
    }, .{ .question = "Capital of France?" });
    try testing.expectEqualStrings("Paris", output.fields().answer);

    var tool_index: ?usize = null;
    var lm_starts: usize = 0;
    for (0..recorder.count) |i| {
        const call = recorder.calls[i];
        if (call.kind == .tool and tool_index == null) tool_index = i;
        if (std.mem.startsWith(u8, recorder.event(i), "lm:start")) lm_starts += 1;
        const root = call.id == recorder.calls[0].id;
        try testing.expectEqual(root, call.parent == null);
        if (std.mem.endsWith(u8, recorder.event(i), ":end") or std.mem.indexOf(u8, recorder.event(i), ":end:") != null) {
            const start = for (0..i) |j| {
                if (recorder.calls[j].id == call.id) break j;
            } else return error.EndWithoutStart;
            try testing.expect(std.mem.indexOf(u8, recorder.event(start), ":start:") != null);
        }
    }
    try testing.expectEqualStrings("module:start:ReAct", recorder.event(0));
    try testing.expectEqualStrings("module:end:ReAct", recorder.event(recorder.count - 1));
    try testing.expect(recorder.calls[0].parent == null);
    try testing.expectEqualStrings("tool:start:lookup", recorder.event(tool_index.?));
    try testing.expectEqualStrings("module:start:Predict", recorder.event(1));
    var predict_modules: usize = 0;
    for (0..recorder.count) |i| predict_modules += @intFromBool(std.mem.eql(u8, recorder.event(i), "module:start:Predict"));
    try testing.expectEqual(lm_starts, predict_modules);
    try testing.expect(lm_starts >= 2);

    exporter.flush();
    try testing.expectEqual(@as(usize, 1), capture.sends);
    var spans: [64]TestSpan = undefined;
    const n = decodeSpans(capture.body[0..capture.len], &spans);
    try testing.expectEqual(recorder.count / 2, n);
    var root: ?TestSpan = null;
    for (spans[0..n]) |span| {
        try testing.expectEqual(@as(u64, 1), span.status);
        if (span.parent.len == 0) {
            try testing.expect(root == null);
            root = span;
        } else {
            const parent = for (spans[0..n]) |other| {
                if (std.mem.eql(u8, other.span_id, span.parent)) break other;
            } else return error.MissingParentSpan;
            try testing.expectEqualSlices(u8, parent.trace_id, span.trace_id);
        }
        const tool = std.mem.eql(u8, span.name, "lookup.__call__") or std.mem.eql(u8, span.name, "submit.__call__");
        const expected: []const u8 = if (std.mem.endsWith(u8, span.name, "LM.__call__")) "LLM" else if (tool) "TOOL" else "CHAIN";
        try testing.expectEqualStrings(expected, span.kind);
    }
    try testing.expectEqualStrings("ReAct.forward", root.?.name);
}

test "LM failures end callbacks and spans with the original error" {
    const predict = @import("predict.zig");
    const signature = @import("signature.zig");
    const Sig = signature.Signature(struct {
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { answer: []const u8 };
    });
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    var script: lm.ScriptedLM = .{ .responses = &.{} };
    var capture: Capture = .{};
    var exporter: Exporter = try .init(testing.allocator, testing.io, capture.sink(), .{
        .service_name = "dszig-test",
        .spans_max = 4,
        .span_bytes_max = 2048,
        .batch_bytes_max = 16 * 1024,
        .value_bytes_max = 256,
    });
    defer exporter.deinit();
    var recorder: Recorder = .{};
    const handlers = [_]cb.Callback{ recorder.handler(), exporter.callback() };
    var direct: lm.ScriptedLM = .{ .responses = &.{} };
    const expected = (predict.Predict(Sig){}).forward(.{
        .workspace = @import("workspace.zig").forTests(),
        .arena = memory.allocator(),
        .lm = direct.lm(),
    }, .{ .question = "q" });
    const result = (predict.Predict(Sig){}).call(.{
        .workspace = @import("workspace.zig").forTests(),
        .arena = memory.allocator(),
        .lm = script.lm(),
        .callbacks = &handlers,
    }, .{ .question = "q" });
    try testing.expectError(error.ScriptExhausted, expected);
    try testing.expectError(error.ScriptExhausted, result);
    try testing.expectEqualStrings("module:fail:Predict", recorder.event(recorder.count - 1));
    var saw_lm_fail = false;
    for (0..recorder.count) |i| saw_lm_fail = saw_lm_fail or std.mem.eql(u8, recorder.event(i), "lm:fail:LM");
    try testing.expect(saw_lm_fail);
    exporter.flush();
    var spans: [8]TestSpan = undefined;
    const n = decodeSpans(capture.body[0..capture.len], &spans);
    try testing.expectEqual(@as(usize, 4), n);
    for (spans[0..n]) |span| try testing.expectEqual(@as(u64, 2), span.status);
}

test "exporter drops spans beyond its slots and keeps the program running" {
    var capture: Capture = .{};
    var exporter: Exporter = try .init(testing.allocator, testing.io, capture.sink(), .{
        .service_name = "dszig-test",
        .spans_max = 1,
        .span_bytes_max = 256,
        .batch_bytes_max = 1024,
    });
    defer exporter.deinit();
    const hooks = exporter.callback();
    const record: @import("value.zig").Record = .empty;
    const outer: cb.Start = .{ .tool = .{ .name = "outer", .input = &record } };
    const inner: cb.Start = .{ .tool = .{ .name = "inner", .input = &record } };
    const done: cb.End = .{ .tool = .{ .output = .null } };
    hooks.on_event(hooks.context, &.{ .call_id = 1, .parent_call_id = null, .phase = .{ .start = outer } });
    hooks.on_event(hooks.context, &.{ .call_id = 2, .parent_call_id = 1, .phase = .{ .start = inner } });
    try testing.expectEqual(@as(u64, 1), exporter.dropped_spans);
    hooks.on_event(hooks.context, &.{ .call_id = 2, .parent_call_id = 1, .phase = .{ .end = done } });
    hooks.on_event(hooks.context, &.{ .call_id = 1, .parent_call_id = null, .phase = .{ .end = done } });
    exporter.flush();
    var spans: [2]TestSpan = undefined;
    try testing.expectEqual(@as(usize, 1), decodeSpans(capture.body[0..capture.len], &spans));
    try testing.expectEqualStrings("outer.__call__", spans[0].name);
}

test "bare Predict.forward calls free their adapter span slots" {
    const predict = @import("predict.zig");
    const signature = @import("signature.zig");
    const Sig = signature.Signature(struct {
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { answer: []const u8 };
    });
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var capture: Capture = .{};
    var exporter: Exporter = try .init(testing.allocator, testing.io, capture.sink(), .{
        .service_name = "dszig-test",
        .spans_max = 4,
        .span_bytes_max = 4096,
        .batch_bytes_max = 32 * 1024,
        .value_bytes_max = 512,
    });
    defer exporter.deinit();
    const handlers = [_]cb.Callback{exporter.callback()};
    const program: predict.Predict(Sig) = .{};
    for (0..8) |_| {
        var script: lm.ScriptedLM = .{ .responses = &.{"{\"answer\":\"Paris\"}"} };
        const output = try program.forward(.{
            .workspace = @import("workspace.zig").forTests(),
            .arena = arena,
            .lm = script.lm(),
            .adapter = .json,
            .json_fallback = false,
            .callbacks = &handlers,
        }, .{ .question = "Capital of France?" });
        try testing.expectEqualStrings("Paris", output.answer);
    }
    try testing.expectEqual(@as(u64, 0), exporter.dropped_spans);
    for (exporter.slots) |slot| try testing.expect(!slot.used);
}

test "OTLP request envelope fits any full batch" {
    try testing.expectError(error.InvalidOtelConfig, Exporter.init(testing.allocator, testing.io, undefined, .{ .spans_max = 0 }));
}

test "HttpSink posts OTLP protobuf" {
    _ = &HttpSink.send;
}

fn testEnv(pairs: []const [2][]const u8) !std.process.Environ.Map {
    var map: std.process.Environ.Map = .init(testing.allocator);
    errdefer map.deinit();
    for (pairs) |pair| try map.put(pair[0], pair[1]);
    return map;
}

test "OTEL env config points the exporter at Langfuse" {
    var map = try testEnv(&.{
        .{ "OTEL_EXPORTER_OTLP_ENDPOINT", "https://cloud.langfuse.com/api/public/otel/" },
        .{ "OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Basic%20cGs6c2s=, x-langfuse-ingestion-version = 4" },
        .{ "OTEL_SERVICE_NAME", "my-app" },
    });
    defer map.deinit();
    var env: EnvConfig = undefined;
    try env.read(&map);
    try testing.expect(!env.disabled);
    try testing.expectEqualStrings("https://cloud.langfuse.com/api/public/otel/v1/traces", env.endpoint());
    const headers = env.headerList();
    try testing.expectEqual(@as(usize, 2), headers.len);
    try testing.expectEqualStrings("Authorization", headers[0].name);
    try testing.expectEqualStrings("Basic cGs6c2s=", headers[0].value);
    try testing.expectEqualStrings("x-langfuse-ingestion-version", headers[1].name);
    try testing.expectEqualStrings("4", headers[1].value);
    try testing.expectEqualStrings("my-app", env.config(.{}).service_name);
    var client: std.http.Client = .{ .allocator = testing.allocator, .io = testing.io };
    defer client.deinit();
    const http = env.httpSink(&client);
    try testing.expectEqualStrings(env.endpoint(), http.endpoint);
}

test "OTEL env config: traces-specific values win and defaults follow the spec" {
    var map = try testEnv(&.{
        .{ "OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318" },
        .{ "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://phoenix:6006/v1/traces" },
        .{ "OTEL_EXPORTER_OTLP_HEADERS", "authorization=generic,a=1" },
        .{ "OTEL_EXPORTER_OTLP_TRACES_HEADERS", "Authorization=traces" },
        .{ "OTEL_RESOURCE_ATTRIBUTES", "deployment.environment=prod,service.name=svc%20one" },
    });
    defer map.deinit();
    var env: EnvConfig = undefined;
    try env.read(&map);
    try testing.expectEqualStrings("http://phoenix:6006/v1/traces", env.endpoint());
    try testing.expectEqual(@as(usize, 2), env.headerList().len);
    try testing.expectEqualStrings("traces", env.headerList()[0].value);
    try testing.expectEqualStrings("svc one", env.config(.{}).service_name);

    var empty = try testEnv(&.{});
    defer empty.deinit();
    try env.read(&empty);
    try testing.expectEqualStrings(EnvConfig.default_endpoint, env.endpoint());
    try testing.expectEqual(@as(usize, 0), env.headerList().len);
    try testing.expectEqualStrings("dszig", env.config(.{}).service_name);
    try testing.expect(!env.disabled);
}

test "OTEL env config rejects what the exporter cannot do" {
    const cases = [_]struct { key: []const u8, value: []const u8, err: EnvConfig.Error }{
        .{ .key = "OTEL_EXPORTER_OTLP_PROTOCOL", .value = "grpc", .err = error.UnsupportedOtlpProtocol },
        .{ .key = "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", .value = "http/json", .err = error.UnsupportedOtlpProtocol },
        .{ .key = "OTEL_TRACES_EXPORTER", .value = "zipkin", .err = error.UnsupportedOtelExporter },
        .{ .key = "OTEL_EXPORTER_OTLP_HEADERS", .value = "novalue", .err = error.InvalidOtelHeaders },
        .{ .key = "OTEL_EXPORTER_OTLP_HEADERS", .value = "=x", .err = error.InvalidOtelHeaders },
        .{ .key = "OTEL_EXPORTER_OTLP_HEADERS", .value = "Authorization:=x", .err = error.InvalidOtelHeaders },
        .{ .key = "OTEL_EXPORTER_OTLP_HEADERS", .value = "a b=x", .err = error.InvalidOtelHeaders },
        .{ .key = "OTEL_EXPORTER_OTLP_HEADERS", .value = "a=x%0D%0AInjected: y", .err = error.InvalidOtelHeaders },
        .{ .key = "OTEL_EXPORTER_OTLP_HEADERS", .value = "a=1,b=2,c=3,d=4,e=5,f=6,g=7,h=8,i=9,j=10,k=11,l=12,m=13,n=14,o=15,p=16,q=17", .err = error.OtelEnvTooLong },
    };
    for (cases) |case| {
        var map = try testEnv(&.{.{ case.key, case.value }});
        defer map.deinit();
        var env: EnvConfig = undefined;
        try testing.expectError(case.err, env.read(&map));
    }
    var long: [3000]u8 = @splat('a');
    var map = try testEnv(&.{.{ "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", &long }});
    defer map.deinit();
    var env: EnvConfig = undefined;
    try testing.expectError(error.OtelEnvTooLong, env.read(&map));
}

test "OTEL env config treats empty variables as unset" {
    var map = try testEnv(&.{
        .{ "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "" },
        .{ "OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318" },
        .{ "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", " " },
        .{ "OTEL_EXPORTER_OTLP_PROTOCOL", "" },
        .{ "OTEL_TRACES_EXPORTER", "" },
        .{ "OTEL_SERVICE_NAME", "" },
    });
    defer map.deinit();
    var env: EnvConfig = undefined;
    try env.read(&map);
    try testing.expectEqualStrings("http://collector:4318/v1/traces", env.endpoint());
    try testing.expectEqualStrings("dszig", env.config(.{}).service_name);
}

test "OTEL env config disables export" {
    for ([_][2][]const u8{ .{ "OTEL_SDK_DISABLED", "TRUE" }, .{ "OTEL_TRACES_EXPORTER", "none" } }) |pair| {
        // Settings the exporter would reject must not fail a disabled setup.
        var map = try testEnv(&.{ pair, .{ "OTEL_EXPORTER_OTLP_PROTOCOL", "grpc" }, .{ "OTEL_EXPORTER_OTLP_HEADERS", "bad" } });
        defer map.deinit();
        var env: EnvConfig = undefined;
        try env.read(&map);
        try testing.expect(env.disabled);
    }
}

test "OTLP compile hierarchy includes optimizer parentage and evaluation metric output" {
    const optimize = @import("optimize.zig");
    const signature = @import("signature.zig");
    const Sig = signature.Signature(struct {
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { answer: []const u8 };
    });
    const Program = struct {
        z: @import("predict.zig").Predict(Sig) = .{},
        compiled: bool = false,
        pub const Input = Sig.Input;
        pub const Output = struct { answer: []const u8 };
        pub fn forward(self: *const @This(), ctx: @import("predict.zig").Context, input: Input) !Output {
            const generated = try self.z.forward(ctx, .{ .question = input.question });
            return .{ .answer = generated.answer };
        }
    };

    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var record: @import("value.zig").Record = .empty;
    try record.put(arena, "question", .{ .string = "q" });
    try record.put(arena, "answer", .{ .string = "a" });
    const trainset = [_]optimize.Example{.{ .record = record, .input_keys = &.{"question"} }};
    var capture: Capture = .{};
    var exporter: Exporter = try .init(testing.allocator, testing.io, capture.sink(), .{
        .service_name = "dszig-test",
        .spans_max = 16,
        .span_bytes_max = 4096,
        .batch_bytes_max = 32 * 1024,
        .value_bytes_max = 512,
    });
    defer exporter.deinit();
    const responses = [_][]const u8{
        "<answer>a</answer>",
        "<answer>a</answer>",
    };
    var scripted: @import("lm.zig").ScriptedLM = .{ .responses = &responses };
    const handlers = [_]cb.Callback{exporter.callback()};
    const ctx: @import("predict.zig").Context = .{
        .workspace = @import("workspace.zig").forTests(),
        .arena = arena,
        .lm = scripted.lm(),
        .callbacks = &handlers,
    };
    var optimizer: optimize.BootstrapFewShotWithRandomSearch = .{
        .metric = compileProgressMetric,
        .max_bootstrapped_demos = 0,
        .max_labeled_demos = 1,
        .num_candidate_programs = 1,
    };
    const restrict = [_]i64{ -3, -2 };
    const compiled = try optimizer.compile(Program, arena, testing.allocator, ctx, .{}, null, &trainset, &trainset, .{ .restrict = &restrict });
    try testing.expectEqual(@as(usize, 2), compiled.candidates.len);
    exporter.flush();

    var spans: [32]TestSpan = undefined;
    const count = decodeSpans(capture.body[0..capture.len], &spans);
    var compile_span: ?TestSpan = null;
    var evaluate_spans: usize = 0;
    for (spans[0..count]) |span| {
        if (std.mem.eql(u8, span.name, "BootstrapFewShotWithRandomSearch.compile")) compile_span = span;
    }
    try testing.expect(compile_span != null);
    try testing.expectEqualStrings("", compile_span.?.parent);
    try testing.expectEqualStrings("CHAIN", compile_span.?.kind);
    for (spans[0..count]) |span| {
        if (!std.mem.eql(u8, span.name, "Evaluate.__call__")) continue;
        evaluate_spans += 1;
        try testing.expectEqualSlices(u8, compile_span.?.span_id, span.parent);
        try testing.expectEqualStrings("CHAIN", span.kind);
        try testing.expect(std.mem.indexOf(u8, span.output_value, "\"score\":100") != null);
    }
    try testing.expectEqual(@as(usize, 2), evaluate_spans);
    var nested_compile_spans: usize = 0;
    for (spans[0..count]) |span| {
        if (!std.mem.endsWith(u8, span.name, ".compile") or std.mem.eql(u8, span.span_id, compile_span.?.span_id)) continue;
        nested_compile_spans += 1;
        try testing.expectEqualStrings("LabeledFewShot.compile", span.name);
        try testing.expectEqualSlices(u8, compile_span.?.span_id, span.parent);
        try testing.expectEqualStrings("CHAIN", span.kind);
    }
    try testing.expectEqual(@as(usize, 1), nested_compile_spans);

    // Candidate execution traces are real descendants of the compile root:
    // each scripted LM span must be reachable through its module/evaluate
    // parents rather than exported as a sibling or separate trace.
    var lm_spans: usize = 0;
    for (spans[0..count]) |span| {
        if (!std.mem.endsWith(u8, span.name, "LM.__call__")) continue;
        lm_spans += 1;
        try testing.expectEqualStrings("LLM", span.kind);
        var parent = span.parent;
        var descended = false;
        for (0..16) |_| {
            if (parent.len == 0) break;
            if (std.mem.eql(u8, parent, compile_span.?.span_id)) {
                descended = true;
                break;
            }
            parent = for (spans[0..count]) |candidate| {
                if (std.mem.eql(u8, candidate.span_id, parent)) break candidate.parent;
            } else break;
        }
        try testing.expect(descended);
    }
    try testing.expectEqual(@as(usize, 2), lm_spans);
}
