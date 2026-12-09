//! Native consumer for tools/dspy_reference/wire_fuzz.py. It serves each exact
//! wire body on loopback, executes DSZig's OpenAI provider, and serializes the
//! public JSON convenience output or canonical stream events for comparison.
const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;
const Value = dszig.Value;
const Record = dszig.value.Record;

var workspace_buffer: [16 * 1024 * 1024]u8 = undefined;

fn field(row: Value, name: []const u8) !Value {
    if (row != .object) return error.InvalidReceipt;
    return row.object.get(name) orelse error.InvalidReceipt;
}

fn text(row: Value, name: []const u8) ![]const u8 {
    const item = try field(row, name);
    if (item != .string) return error.InvalidReceipt;
    return item.string;
}

fn outcomeRow(arena: Allocator, id: []const u8, request: Value, outcome: union(enum) {
    value: Value,
    failure: []const u8,
    failure_value: struct { name: []const u8, value: Value },
}) !Value {
    var result: Record = .empty;
    try result.ensureTotalCapacity(arena, 3);
    switch (outcome) {
        .value => |value| {
            result.putAssumeCapacity("ok", .{ .bool = true });
            result.putAssumeCapacity("value", value);
        },
        .failure => |name| {
            result.putAssumeCapacity("ok", .{ .bool = false });
            result.putAssumeCapacity("error", .{ .string = name });
        },
        .failure_value => |failure_value| {
            result.putAssumeCapacity("ok", .{ .bool = false });
            result.putAssumeCapacity("error", .{ .string = failure_value.name });
            result.putAssumeCapacity("value", failure_value.value);
        },
    }
    var row: Record = .empty;
    try row.ensureTotalCapacity(arena, 3);
    row.putAssumeCapacity("id", .{ .string = id });
    row.putAssumeCapacity("outcome", .{ .object = result });
    row.putAssumeCapacity("request", request);
    return .{ .object = row };
}

fn arrayRow(arena: Allocator, items: []const Value) !Value {
    var array: dszig.Array = .init(arena);
    try array.ensureTotalCapacity(items.len);
    for (items) |item| array.appendAssumeCapacity(item);
    return .{ .array = array };
}

fn optionalString(value: ?[]const u8) Value {
    return if (value) |text_value| .{ .string = text_value } else .null;
}

fn copiedString(arena: Allocator, value: []const u8) Allocator.Error!Value {
    return .{ .string = try arena.dupe(u8, value) };
}

fn copiedOptionalString(arena: Allocator, value: ?[]const u8) Allocator.Error!Value {
    return if (value) |text_value| copiedString(arena, text_value) else .null;
}

fn usageValue(arena: Allocator, usage: ?dszig.lm.Usage) !Value {
    const item = usage orelse return .null;
    const values = [_]Value{
        item.input_tokens,
        item.output_tokens,
        item.total_tokens,
        item.cache_read_tokens,
        item.cache_write_tokens,
        item.reasoning_tokens,
        item.input_audio_tokens,
        item.output_audio_tokens,
    };
    return arrayRow(arena, &values);
}

fn eventValue(arena: Allocator, event: dszig.lm.OpenAI.StreamEvent) !Value {
    switch (event) {
        .start => |start| {
            const items = [_]Value{ .{ .string = "start" }, try copiedOptionalString(arena, start.id), try copiedString(arena, start.model) };
            return arrayRow(arena, &items);
        },
        .delta => |delta| {
            const part = try copiedOptionalString(arena, delta.part_index);
            switch (delta.data) {
                .text => |text_value| {
                    const items = [_]Value{ .{ .string = "text" }, part, try copiedString(arena, text_value.text), .{ .bool = text_value.logprobs_complete } };
                    return arrayRow(arena, &items);
                },
                .thinking => |thinking| {
                    const items = [_]Value{ .{ .string = "thinking" }, part, try copiedString(arena, thinking) };
                    return arrayRow(arena, &items);
                },
                .tool_call => |tool| {
                    const items = [_]Value{ .{ .string = "tool" }, part, try copiedOptionalString(arena, tool.id), try copiedOptionalString(arena, tool.name), try copiedString(arena, tool.input) };
                    return arrayRow(arena, &items);
                },
                .image => |media| {
                    const items = [_]Value{ .{ .string = "image" }, part, try copiedOptionalString(arena, media.data), try copiedOptionalString(arena, media.url), try copiedOptionalString(arena, media.file_id), try copiedOptionalString(arena, media.media_type) };
                    return arrayRow(arena, &items);
                },
                .audio => |media| {
                    const items = [_]Value{ .{ .string = "audio" }, part, try copiedOptionalString(arena, media.data), try copiedOptionalString(arena, media.url), try copiedOptionalString(arena, media.file_id), try copiedOptionalString(arena, media.media_type) };
                    return arrayRow(arena, &items);
                },
                .citation => |citation| {
                    const items = [_]Value{ .{ .string = "citation" }, part, try copiedOptionalString(arena, citation.text), try copiedOptionalString(arena, citation.url), try copiedOptionalString(arena, citation.title) };
                    return arrayRow(arena, &items);
                },
                .continuation => {
                    const items = [_]Value{ .{ .string = "continuation" }, part };
                    return arrayRow(arena, &items);
                },
            }
        },
        .end => |end| {
            const finish = if (end.finish_reason) |reason| Value{ .string = @tagName(reason) } else .null;
            const items = [_]Value{ .{ .string = "end" }, finish, try usageValue(arena, end.usage) };
            return arrayRow(arena, &items);
        },
        .provider_error => |detail| {
            const items = [_]Value{ .{ .string = "error" }, .{ .string = @tagName(detail.code) }, try copiedString(arena, detail.provider_code), try copiedString(arena, detail.message) };
            return arrayRow(arena, &items);
        },
    }
}

const Capture = struct {
    arena: Allocator,
    rows: dszig.Array,
    failed: bool = false,

    fn observe(ptr: *anyopaque, event: dszig.lm.OpenAI.StreamEvent) dszig.lm.OpenAI.StreamSink.Action {
        const capture: *Capture = @ptrCast(@alignCast(ptr));
        if (capture.failed) return .stop;
        const row = eventValue(capture.arena, event) catch {
            capture.failed = true;
            return .stop;
        };
        capture.rows.ensureTotalCapacity(capture.rows.items.len + 1) catch {
            capture.failed = true;
            return .stop;
        };
        capture.rows.appendAssumeCapacity(row);
        return .proceed;
    }
};

fn hexDigest(arena: Allocator, digest: [32]u8) ![]const u8 {
    const hex = std.fmt.bytesToHex(digest, .lower);
    return arena.dupe(u8, &hex);
}

fn serve(io: std.Io, listener: *std.Io.net.Server, body: []const u8, content_type: []const u8, request_digest: *[32]u8, request_bytes: *usize) !void {
    const socket = try listener.accept(io);
    defer socket.close(io);
    var read_buffer: [8192]u8 = undefined;
    var write_buffer: [2048]u8 = undefined;
    var input = socket.reader(io, &read_buffer);
    var output = socket.writer(io, &write_buffer);
    var server = std.http.Server.init(&input.interface, &output.interface);
    var request = try server.receiveHead();
    var request_body: [8192]u8 = undefined;
    const length = request.head.content_length orelse return error.BadRequest;
    if (length > request_body.len) return error.BadRequest;
    var transfer_buffer: [1024]u8 = undefined;
    const reader = try request.readerExpectContinue(&transfer_buffer);
    try reader.readSliceAll(request_body[0..@intCast(length)]);
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    hasher.update(request_body[0..@intCast(length)]);
    hasher.final(request_digest);
    request_bytes.* = @intCast(length);
    try request.respond(body, .{
        .keep_alive = false,
        .extra_headers = &.{.{ .name = "content-type", .value = content_type }},
    });
}

fn requestMessages(arena: Allocator, shape: Value) ![]const dszig.adapter.Message {
    const rows = try field(shape, "messages");
    if (rows != .array) return error.InvalidReceipt;
    const out = try arena.alloc(dszig.adapter.Message, rows.array.items.len);
    for (out, rows.array.items) |*message, row| {
        const role = try text(row, "role");
        const content = try text(row, "content");
        message.* = .{
            .role = if (std.mem.eql(u8, role, "user")) .user else if (std.mem.eql(u8, role, "assistant")) .assistant else return error.InvalidReceipt,
            .content = .{ .text = content },
        };
    }
    return out;
}

fn numberField(row: Value, name: []const u8) !f64 {
    const item = try field(row, name);
    return switch (item) {
        .integer => |value| @floatFromInt(value),
        .float => |value| value,
        else => error.InvalidReceipt,
    };
}

fn requestOptions(shape: Value) !dszig.lm.Options {
    const row = try field(shape, "options");
    if (row != .object) return error.InvalidReceipt;
    var out: dszig.lm.Options = .{};
    if (row.object.get("temperature")) |_| out.temperature = try numberField(row, "temperature");
    if (row.object.get("top_p")) |_| out.top_p = try numberField(row, "top_p");
    if (row.object.get("max_tokens")) |item| {
        if (item != .integer or item.integer < 0) return error.InvalidReceipt;
        out.max_tokens = @as(?u32, @intCast(item.integer));
    }
    return out;
}

fn runCase(init: std.process.Init, workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    const api = try text(case, "api");
    const wire = try text(case, "wire");
    const body = try text(case, "body");
    const io = init.io;
    var listener = try (try std.Io.net.IpAddress.parse("127.0.0.1", 0)).listen(io, .{});
    defer listener.deinit(io);
    const base_url = try std.fmt.allocPrint(arena, "http://127.0.0.1:{d}/v1", .{listener.socket.address.getPort()});
    var client: std.http.Client = .{ .allocator = arena, .io = io };
    defer client.deinit();
    var provider: dszig.lm.OpenAI = .{
        .client = &client,
        .base_url = base_url,
        .model = "gpt-4o",
        .api = if (std.mem.eql(u8, api, "responses")) .responses else .chat_completions,
        .api_key = "wire-fuzz-not-a-secret",
        .max_retries = 0,
        .timeout_ns = 2 * std.time.ns_per_s,
        .max_response_bytes = 4 * 1024 * 1024,
    };
    const content_type: []const u8 = if (std.mem.eql(u8, wire, "sse")) "text/event-stream" else "application/json";
    var request_digest: [32]u8 = undefined;
    var request_bytes: usize = 0;
    var serving = try io.concurrent(serve, .{ io, &listener, body, content_type, &request_digest, &request_bytes });
    defer serving.cancel(io) catch {};
    var lm = provider.lm();
    lm.model_type = if (std.mem.eql(u8, api, "responses")) .responses else .chat;
    var capture: Capture = .{ .arena = arena, .rows = .init(arena) };
    const shape = try field(case, "request_shape");
    const request_messages = try requestMessages(arena, shape);
    const options = try requestOptions(shape);
    const request: dszig.lm.Request = if (std.mem.eql(u8, wire, "sse"))
        .{ .messages = request_messages, .options = options, .stream_sink = .{ .context = &capture, .on_event = Capture.observe } }
    else
        .{ .messages = request_messages, .options = options };
    _ = workspace;
    var outcome_value: ?Value = null;
    var failure: ?[]const u8 = null;
    if (std.mem.eql(u8, wire, "sse")) {
        if (lm.completeResponses(arena, request)) |_| {
            if (capture.failed) return error.OutOfMemory;
        } else |err| {
            failure = @errorName(err);
        }
        if (!capture.failed) outcome_value = .{ .array = capture.rows };
    } else {
        if (lm.callResult(arena, request)) |result| {
            outcome_value = try result.outputs.toValue(arena);
        } else |err| {
            failure = @errorName(err);
        }
    }
    serving.await(io) catch {};
    var request_row: Record = .empty;
    try request_row.ensureTotalCapacity(arena, 2);
    request_row.putAssumeCapacity("bytes", .{ .integer = @intCast(request_bytes) });
    request_row.putAssumeCapacity("sha256", .{ .string = try hexDigest(arena, request_digest) });
    const request_value: Value = .{ .object = request_row };
    if (failure) |name| {
        if (outcome_value) |value| return outcomeRow(arena, id, request_value, .{ .failure_value = .{ .name = name, .value = value } });
        return outcomeRow(arena, id, request_value, .{ .failure = name });
    }
    return outcomeRow(arena, id, request_value, .{ .value = outcome_value orelse return error.InvalidReceipt });
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 3) {
        std.log.err("usage: wire_fuzz_consumer <wire-fuzz.json> <native-out.json>", .{});
        return error.InvalidArguments;
    }
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(256 * 1024 * 1024));
    const receipt = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    const cases = try field(receipt, "cases");
    if (cases != .array) return error.InvalidReceipt;
    var rows: dszig.Array = .init(arena);
    try rows.ensureTotalCapacity(cases.array.items.len);
    var workspace: dszig.Workspace = .init(&workspace_buffer);
    for (cases.array.items) |case| {
        const id = try text(case, "id");
        rows.appendAssumeCapacity(try runCase(init, &workspace, arena, case, id));
        if (workspace.used() != 0) return error.WorkspaceNotReset;
    }
    var output: Record = .empty;
    try output.ensureTotalCapacity(arena, 3);
    output.putAssumeCapacity("format", .{ .string = "dszig-wire-fuzz-native-v1" });
    output.putAssumeCapacity("count", .{ .integer = @intCast(rows.items.len) });
    output.putAssumeCapacity("rows", .{ .array = rows });
    var rendered: std.Io.Writer.Allocating = .init(arena);
    try dszig.pyjson.writeJson(&rendered.writer, .{ .object = output }, .compact);
    try rendered.writer.writeByte('\n');
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[2], .data = rendered.written() });
}
