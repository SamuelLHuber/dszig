//! Runs the native mirror of tools/dspy_reference/otel_oracle.py's ReAct
//! program with `otel.Exporter` registered as a DSPy callback and writes the
//! exported OTLP `ExportTraceServiceRequest` bodies to the given file. The
//! oracle decodes them with opentelemetry-proto and compares the span tree
//! with what OpenInference's `DSPyInstrumentor` emits for DSPy 3.5.0.
const std = @import("std");
const dszig = @import("dszig");

const Signature = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

fn lookup(_: ?*anyopaque, _: dszig.Context, _: *const dszig.value.Record) dszig.react.ToolError!dszig.Value {
    return .{ .string = "Paris" };
}

const tools = [_]dszig.Tool{.{
    .name = "lookup",
    .args = &.{.{ .name = "city", .schema_type = "string" }},
    .func = lookup,
}};

const FileSink = struct {
    bodies: [4][]u8 = undefined,
    count: usize = 0,
    arena: std.mem.Allocator,

    fn send(ptr: *anyopaque, body: []const u8) anyerror!void {
        const self: *FileSink = @ptrCast(@alignCast(ptr));
        if (self.count == self.bodies.len) return error.TooManyBatches;
        self.bodies[self.count] = try self.arena.dupe(u8, body);
        self.count += 1;
    }
};

var workspace_buffer: [16 * 1024 * 1024]u8 align(16) = undefined;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) {
        std.log.err("usage: otel_consumer <out.pb> | otel_consumer --env", .{});
        return error.InvalidArguments;
    }
    const from_env = std.mem.eql(u8, args[1], "--env");
    var sink: FileSink = .{ .arena = arena };
    var env: dszig.otel.EnvConfig = undefined;
    try env.read(init.environ_map);
    var client: std.http.Client = .{ .allocator = init.gpa, .io = init.io };
    defer client.deinit();
    var http = env.httpSink(&client);
    const target: dszig.otel.Sink = if (from_env) http.sink() else .{ .ptr = &sink, .send = FileSink.send };
    const config: dszig.otel.Config = if (from_env) env.config(.{}) else .{ .service_name = "dszig-otel-oracle" };
    var exporter: dszig.otel.Exporter = try .init(init.gpa, init.io, target, config);
    const handlers = [_]dszig.callback.Callback{exporter.callback()};
    var script: dszig.lm.ScriptedLM = .{ .responses = &.{
        "{\"next_thought\":\"Look up.\",\"tool_calls\":{\"tool_calls\":[{\"name\":\"lookup\",\"args\":{\"city\":\"France\"}}]}}",
        "{\"next_thought\":\"Done.\",\"tool_calls\":{\"tool_calls\":[{\"name\":\"submit\",\"args\":{\"answer\":\"Paris\"}}]}}",
    } };
    var workspace: dszig.Workspace = .init(&workspace_buffer);
    const agent = try dszig.react.ReActIters(Signature, &tools, 2).init(arena);
    const result = try dszig.call(&agent, .{
        .workspace = &workspace,
        .arena = arena,
        .lm = script.lm(),
        .adapter = .json,
        .json_fallback = false,
        .callbacks = if (from_env and env.disabled) &.{} else &handlers,
    }, .{ .question = "Capital of France?" });
    if (!std.mem.eql(u8, result.fields().answer, "Paris")) return error.WrongAnswer;
    exporter.flush();
    const exported = exporter.exported;
    const failures = exporter.export_failures;
    exporter.deinit();
    if (from_env) {
        if (env.disabled) return if (exported == 0 and failures == 0) {} else error.OtlpExportFailed;
        if (exported != 1 or failures != 0) return error.OtlpExportFailed;
        return;
    }
    if (sink.count != 1) return error.UnexpectedBatchCount;
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[1], .data = sink.bodies[0] });
}
