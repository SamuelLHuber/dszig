//! Zero-dependency MCP (Model Context Protocol) client: JSON-RPC 2.0 over
//! streamable HTTP and stdio, with DSPy `Tool.from_mcp_tool` conversion parity.
//!
//! DSPy 3.5.1 does not implement MCP transport itself; it relies on the
//! external `mcp` Python SDK and bridges tools through
//! `dspy.utils.mcp.convert_mcp_tool` (dspy/utils/mcp.py). DSZig implements the
//! transport natively — an improvement over the reference, since no external
//! SDK is required. Tool schema and result conversion match the reference
//! exactly; see convertInputSchema and convertToolResult.
//!
//! Protocol: initialize handshake negotiates `protocol_version`, followed by
//! the `notifications/initialized` notification. Streamable-HTTP POSTs accept
//! `application/json` and `text/event-stream` responses; SSE frames carry the
//! JSON-RPC messages in their data lines. The `Mcp-Session-Id` response header
//! is echoed on later requests. Stdio frames are newline-delimited JSON.
//!
//! TigerStyle bounds: one outstanding request per client, bounded response
//! bytes, bounded tool listings, fixed input/output buffers for stdio.

const std = @import("std");
const runtime_value = @import("runtime_value.zig");

const Allocator = std.mem.Allocator;
const Value = runtime_value.Value;
const Record = @import("value.zig").Record;

pub const max_response_bytes = 8 * 1024 * 1024;
pub const max_tools = 512;
pub const max_content_parts = 256;
pub const protocol_version = "2025-03-26";
pub const client_name = "dszig";
pub const client_version = "3.5.1";

pub const Error = error{
    NotInitialized,
    RpcError,
    InvalidResponse,
    TransportClosed,
    TooManyTools,
    ResponseTooLarge,
    UnexpectedEndOfStream,
} || Allocator.Error || error{ FileNotFound, Canceled };

/// One MCP tool descriptor as returned by `tools/list`.
pub const ToolInfo = struct {
    name: []const u8,
    description: []const u8 = "",
    input_schema: Value = .null,
};

/// Result of a `tools/call`, pre-conversion.
pub const CallResult = struct {
    /// Content parts as raw values (text/image/resource objects).
    content: []Value = &.{},
    structured: ?Value = null,
    structured_present: bool = false,
    is_error: bool = false,
};

fn encode(arena: Allocator, v: Value) Allocator.Error![]const u8 {
    var aw: std.Io.Writer.Allocating = .init(arena);
    std.json.Stringify.value(v, .{}, &aw.writer) catch return error.OutOfMemory;
    return aw.written();
}

fn requestBody(arena: Allocator, id: u64, method: []const u8, params: ?Value) Allocator.Error![]const u8 {
    var obj: Record = .empty;
    try obj.put(arena, "jsonrpc", .{ .string = "2.0" });
    try obj.put(arena, "id", .{ .integer = @intCast(id) });
    try obj.put(arena, "method", .{ .string = method });
    if (params) |p| try obj.put(arena, "params", p);
    return encode(arena, .{ .object = obj });
}

fn notificationBody(arena: Allocator, method: []const u8) Allocator.Error![]const u8 {
    var obj: Record = .empty;
    try obj.put(arena, "jsonrpc", .{ .string = "2.0" });
    try obj.put(arena, "method", .{ .string = method });
    return encode(arena, .{ .object = obj });
}

/// Parse one JSON-RPC response frame and return its result member, or raise
/// the server-reported error. Notification frames (no id) are skipped by the
/// caller before this point.
fn parseResponse(arena: Allocator, frame: []const u8, want_id: u64) Error!struct { skip: bool, result: Value } {
    const parsed = std.json.parseFromSliceLeaky(Value, arena, frame, .{}) catch return error.InvalidResponse;
    if (parsed != .object) return error.InvalidResponse;
    // Requests/notifications from the server carry no matching id; skip them.
    const idv = parsed.object.get("id") orelse return .{ .skip = true, .result = .null };
    if (idv != .integer or idv.integer != @as(i64, @intCast(want_id))) return .{ .skip = true, .result = .null };
    if (parsed.object.get("error") != null) return error.RpcError;
    const result = parsed.object.get("result") orelse return error.InvalidResponse;
    return .{ .skip = false, .result = result };
}

/// Extract JSON-RPC frames from an SSE body: each `data:` line of every event
/// is one frame candidate (streamable HTTP servers send one JSON message per
/// event, occasionally across multiple data lines).
fn sseFrames(arena: Allocator, body: []const u8) Allocator.Error![][]const u8 {
    var frames: std.ArrayList([]const u8) = .empty;
    var event_data: std.ArrayList(u8) = .empty;
    var it = std.mem.splitScalar(u8, body, '\n');
    while (it.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (line.len == 0) {
            if (event_data.items.len > 0) {
                try frames.append(arena, try arena.dupe(u8, event_data.items));
                event_data.clearRetainingCapacity();
            }
            continue;
        }
        if (std.mem.startsWith(u8, line, "data:")) {
            var data = line["data:".len..];
            if (data.len > 0 and data[0] == ' ') data = data[1..];
            if (event_data.items.len > 0) try event_data.append(arena, '\n');
            try event_data.appendSlice(arena, data);
        }
    }
    if (event_data.items.len > 0) try frames.append(arena, try arena.dupe(u8, event_data.items));
    return frames.items;
}

pub const HttpOptions = struct {
    headers: []const std.http.Header = &.{},
};

pub const Transport = enum { http, stdio };

pub const Client = struct {
    client: std.http.Client,
    transport: Transport = .http,
    url: []const u8 = "",
    extra_headers: []const std.http.Header = &.{},
    session_id: ?[]const u8 = null,
    initialized: bool = false,
    next_id: u64 = 1,
    server_info: ?Value = null,
    protocol: []const u8 = protocol_version,
    gpa: Allocator,
    io: std.Io,
    child: ?std.process.Child = null,
    read_buf: std.ArrayList(u8) = .empty,

    /// Connect to a streamable-HTTP MCP endpoint. Performs no I/O until
    /// `initialize`.
    pub fn connectHttp(gpa: Allocator, io: std.Io, url: []const u8, options: HttpOptions) !Client {
        return .{
            .client = .{ .allocator = gpa, .io = io },
            .gpa = gpa,
            .io = io,
            .url = url,
            .extra_headers = options.headers,
        };
    }

    /// Spawn a stdio MCP server subprocess and connect over its pipes.
    pub fn connectStdio(gpa: Allocator, io: std.Io, argv: []const []const u8) !Client {
        var client: Client = .{
            .client = .{ .allocator = gpa, .io = io },
            .transport = .stdio,
            .gpa = gpa,
            .io = io,
        };
        client.child = std.process.spawn(io, .{
            .argv = argv,
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .ignore,
        }) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.FileNotFound => error.FileNotFound,
            else => error.TransportClosed,
        };
        return client;
    }

    pub fn deinit(self: *Client) void {
        if (self.child) |*child| {
            if (child.stdin) |stdin_file| {
                stdin_file.close(self.io);
                child.stdin = null;
            }
            child.kill(self.io);
        }
        self.read_buf.deinit(self.gpa);
        self.client.deinit();
    }

    fn takeId(self: *Client) u64 {
        const id = self.next_id;
        self.next_id += 1;
        return id;
    }

    fn exchange(self: *Client, arena: Allocator, body: []const u8, want_id: u64) Error!Value {
        return switch (self.transport) {
            .http => self.exchangeHttp(arena, body, want_id),
            .stdio => self.exchangeStdio(arena, body, want_id),
        };
    }

    fn writeStdio(self: *Client, bytes: []const u8) Error!void {
        const child = &(self.child orelse return error.TransportClosed);
        const stdin_file = child.stdin orelse return error.TransportClosed;
        stdin_file.writeStreamingAll(self.io, bytes) catch return error.TransportClosed;
        stdin_file.writeStreamingAll(self.io, "\n") catch return error.TransportClosed;
    }

    /// Read one newline-delimited frame from the child stdout, keeping
    /// over-read bytes buffered for the next call.
    fn readStdioLine(self: *Client, arena: Allocator) Error![]const u8 {
        const child = &(self.child orelse return error.TransportClosed);
        const stdout_file = child.stdout orelse return error.TransportClosed;
        while (true) {
            if (std.mem.indexOfScalar(u8, self.read_buf.items, '\n')) |pos| {
                const line = try arena.dupe(u8, self.read_buf.items[0..pos]);
                const rest_len = self.read_buf.items.len - pos - 1;
                std.mem.copyForwards(u8, self.read_buf.items[0..rest_len], self.read_buf.items[pos + 1 ..]);
                self.read_buf.shrinkRetainingCapacity(rest_len);
                return line;
            }
            if (self.read_buf.items.len > max_response_bytes) return error.ResponseTooLarge;
            var tmp: [4096]u8 = undefined;
            const n = std.posix.read(stdout_file.handle, &tmp) catch return error.TransportClosed;
            if (n == 0) return error.TransportClosed;
            try self.read_buf.appendSlice(self.gpa, tmp[0..n]);
        }
    }

    fn exchangeStdio(self: *Client, arena: Allocator, body: []const u8, want_id: u64) Error!Value {
        try self.writeStdio(body);
        // Server notifications arrive interleaved; skip frames without the id.
        var skips: usize = 0;
        while (skips < 64) : (skips += 1) {
            const line = try self.readStdioLine(arena);
            if (line.len == 0) continue;
            const parsed = try parseResponse(arena, line, want_id);
            if (!parsed.skip) return parsed.result;
        }
        return error.InvalidResponse;
    }

    /// POST one JSON-RPC body and return the matching result value.
    fn exchangeHttp(self: *Client, arena: Allocator, body: []const u8, want_id: u64) Error!Value {
        var headers: std.ArrayList(std.http.Header) = .empty;
        try headers.append(arena, .{ .name = "accept", .value = "application/json, text/event-stream" });
        if (self.session_id) |sid| try headers.append(arena, .{ .name = "mcp-session-id", .value = sid });
        for (self.extra_headers) |h| try headers.append(arena, h);

        const uri = std.Uri.parse(self.url) catch return error.InvalidResponse;
        var request = self.client.request(.POST, uri, .{
            .redirect_behavior = .unhandled,
            .extra_headers = headers.items,
            .headers = .{ .content_type = .{ .override = "application/json" } },
        }) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.TransportClosed,
        };
        defer request.deinit();

        request.transfer_encoding = .{ .content_length = body.len };
        var payload = request.sendBodyUnflushed(&.{}) catch return error.TransportClosed;
        payload.writer.writeAll(body) catch return error.TransportClosed;
        payload.end() catch return error.TransportClosed;
        request.connection.?.flush() catch return error.TransportClosed;

        var response = request.receiveHead(&.{}) catch return error.TransportClosed;
        const status = response.head.status;
        // Head bytes are invalidated once the body is read; copy first.
        var content_type: []const u8 = "";
        var response_headers = response.head.iterateHeaders();
        while (response_headers.next()) |header| {
            if (std.ascii.eqlIgnoreCase(header.name, "mcp-session-id") and header.value.len > 0) {
                self.session_id = arena.dupe(u8, header.value) catch null;
            } else if (std.ascii.eqlIgnoreCase(header.name, "content-type")) {
                content_type = try arena.dupe(u8, header.value);
            }
        }
        const reader = response.reader(&.{});
        const bytes = reader.allocRemaining(arena, .limited(max_response_bytes)) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.StreamTooLong => error.ResponseTooLarge,
            else => error.TransportClosed,
        };
        if (@backingInt(status) == 202) return .null; // accepted notification
        if (@backingInt(status) >= 400) return error.TransportClosed;

        if (std.mem.indexOf(u8, content_type, "text/event-stream") != null) {
            const frames = try sseFrames(arena, bytes);
            for (frames) |frame| {
                const parsed = try parseResponse(arena, frame, want_id);
                if (!parsed.skip) return parsed.result;
            }
            return error.InvalidResponse;
        }
        const parsed = try parseResponse(arena, bytes, want_id);
        if (parsed.skip) return error.InvalidResponse;
        return parsed.result;
    }

    /// Send a notification; no result is expected or parsed.
    fn notify(self: *Client, arena: Allocator, body: []const u8) Error!void {
        if (self.transport == .stdio) {
            try self.writeStdio(body);
            return;
        }
        // HTTP notifications still flow through exchange with a wildcard id;
        // the server replies 202 with no body.
        _ = try self.exchange(arena, body, 0);
    }

    /// `initialize` handshake followed by `notifications/initialized`.
    pub fn initialize(self: *Client, arena: Allocator) Error!void {
        if (self.initialized) return;
        var params: Record = .empty;
        try params.put(arena, "protocolVersion", .{ .string = protocol_version });
        const capabilities: Record = .empty;
        try params.put(arena, "capabilities", .{ .object = capabilities });
        var info: Record = .empty;
        try info.put(arena, "name", .{ .string = client_name });
        try info.put(arena, "version", .{ .string = client_version });
        try params.put(arena, "clientInfo", .{ .object = info });

        const id = self.takeId();
        const body = try requestBody(arena, id, "initialize", .{ .object = params });
        const result = try self.exchange(arena, body, id);
        if (result == .object) {
            self.server_info = result.object.get("serverInfo");
            if (result.object.get("protocolVersion")) |pv| {
                if (pv == .string) self.protocol = pv.string;
            }
        }
        const note = try notificationBody(arena, "notifications/initialized");
        try self.notify(arena, note);
        self.initialized = true;
    }

    fn requireInit(self: *const Client) Error!void {
        if (!self.initialized) return error.NotInitialized;
    }

    /// `tools/list`: all server tools, bounded by max_tools.
    pub fn listTools(self: *Client, arena: Allocator) Error![]ToolInfo {
        try self.requireInit();
        const id = self.takeId();
        const body = try requestBody(arena, id, "tools/list", null);
        const result = try self.exchange(arena, body, id);
        if (result != .object) return error.InvalidResponse;
        const tools = result.object.get("tools") orelse return error.InvalidResponse;
        if (tools != .array) return error.InvalidResponse;
        if (tools.array.items.len > max_tools) return error.TooManyTools;
        var out = try arena.alloc(ToolInfo, tools.array.items.len);
        for (tools.array.items, 0..) |item, i| {
            if (item != .object) return error.InvalidResponse;
            const name = item.object.get("name") orelse return error.InvalidResponse;
            if (name != .string) return error.InvalidResponse;
            var info: ToolInfo = .{ .name = name.string };
            if (item.object.get("description")) |d| {
                if (d == .string) info.description = d.string;
            }
            if (item.object.get("inputSchema")) |s| info.input_schema = s;
            out[i] = info;
        }
        return out;
    }

    /// `tools/call` with keyword arguments.
    pub fn callTool(self: *Client, arena: Allocator, name: []const u8, arguments: Record) Error!CallResult {
        try self.requireInit();
        var params: Record = .empty;
        try params.put(arena, "name", .{ .string = name });
        try params.put(arena, "arguments", .{ .object = arguments });
        const id = self.takeId();
        const body = try requestBody(arena, id, "tools/call", .{ .object = params });
        const result = try self.exchange(arena, body, id);
        if (result != .object) return error.InvalidResponse;
        var out: CallResult = .{};
        if (result.object.get("isError")) |e| {
            if (e == .bool) out.is_error = e.bool;
        }
        if (result.object.get("structuredContent")) |s| {
            out.structured = s;
            out.structured_present = true;
        }
        if (result.object.get("content")) |c| {
            if (c == .array) {
                if (c.array.items.len > max_content_parts) return error.InvalidResponse;
                out.content = c.array.items;
            }
        }
        return out;
    }
};

// --- DSPy conversion parity (dspy/utils/mcp.py) -------------------------------

/// `_convert_mcp_tool_result` in text mode: concatenate text content parts,
/// unwrap a single part, raise on is_error. Returns the converted value:
/// string for text, array of raw parts when only non-text content exists.
pub fn convertToolResult(arena: Allocator, result: CallResult, structured_mode: bool) Error!Value {
    var texts: std.ArrayList([]const u8) = .empty;
    var non_texts: std.ArrayList(Value) = .empty;
    for (result.content) |part| {
        if (part == .object) {
            const kind = part.object.get("type") orelse Value.null;
            if (kind == .string and std.mem.eql(u8, kind.string, "text")) {
                if (part.object.get("text")) |t| {
                    if (t == .string) {
                        try texts.append(arena, t.string);
                        continue;
                    }
                }
            }
        }
        try non_texts.append(arena, part);
    }
    var tool_content: Value = .null;
    if (texts.items.len == 1) {
        tool_content = .{ .string = texts.items[0] };
    } else if (texts.items.len > 1) {
        var arr: runtime_value.Array = .init(arena);
        for (texts.items) |t| try arr.append(.{ .string = t });
        tool_content = .{ .array = arr };
    }
    if (result.is_error) return error.RpcError;
    if (structured_mode and result.structured_present) return result.structured.?;
    if (texts.items.len > 0) return tool_content;
    var arr: runtime_value.Array = .init(arena);
    for (non_texts.items) |v| try arr.append(v);
    return .{ .array = arr };
}

pub const ArgType = enum { any, string, integer, float, boolean, array, object };

/// `_TYPE_MAPPING` in the reference: json-schema type names to Python types.
pub fn argType(schema_type: ?[]const u8) ArgType {
    const t = schema_type orelse return .any;
    if (std.mem.eql(u8, t, "string")) return .string;
    if (std.mem.eql(u8, t, "integer")) return .integer;
    if (std.mem.eql(u8, t, "number")) return .float;
    if (std.mem.eql(u8, t, "boolean")) return .boolean;
    if (std.mem.eql(u8, t, "array")) return .array;
    if (std.mem.eql(u8, t, "object")) return .object;
    return .any;
}

pub const ToolArg = struct {
    name: []const u8,
    schema: Value,
    arg_type: ArgType,
    /// `description` plus the reference's ` (Required)` suffix.
    desc: []const u8,
};

fn resolveRefs(arena: Allocator, schema: Value, defs: Value) Allocator.Error!Value {
    if (schema != .object) return schema;
    if (schema.object.get("$ref")) |ref| {
        if (ref == .string and std.mem.startsWith(u8, ref.string, "#/$defs/")) {
            const key = ref.string["#/$defs/".len..];
            if (defs == .object) {
                if (defs.object.get(key)) |target| {
                    // The reference merges remaining prop keys over the target.
                    var merged: Record = .empty;
                    if (target == .object) {
                        var tit = target.object.iterator();
                        while (tit.next()) |entry| try merged.put(arena, entry.key_ptr.*, entry.value_ptr.*);
                    }
                    var sit = schema.object.iterator();
                    while (sit.next()) |entry| {
                        if (!std.mem.eql(u8, entry.key_ptr.*, "$ref")) try merged.put(arena, entry.key_ptr.*, entry.value_ptr.*);
                    }
                    return .{ .object = merged };
                }
            }
        }
    }
    // Recurse into nested object/array members like the reference's resolver.
    var out: Record = .empty;
    var it = schema.object.iterator();
    while (it.next()) |entry| {
        const v = entry.value_ptr.*;
        const resolved = switch (v) {
            .object => try resolveRefs(arena, v, defs),
            .array => |a| blk: {
                var arr: runtime_value.Array = .init(arena);
                for (a.items) |item| {
                    if (item == .object) {
                        try arr.append(try resolveRefs(arena, item, defs));
                    } else try arr.append(item);
                }
                break :blk Value{ .array = arr };
            },
            else => v,
        };
        try out.put(arena, entry.key_ptr.*, resolved);
    }
    return .{ .object = out };
}

/// `convert_input_schema_to_tool_args`: per-property schema resolution,
/// type mapping and description text with the required suffix.
pub fn convertInputSchema(arena: Allocator, schema: Value) Allocator.Error![]ToolArg {
    if (schema != .object) return &.{};
    const properties = schema.object.get("properties") orelse return &.{};
    if (properties != .object) return &.{};
    const defs = schema.object.get("$defs") orelse Value.null;
    var required: std.ArrayList([]const u8) = .empty;
    if (schema.object.get("required")) |r| {
        if (r == .array) {
            for (r.array.items) |item| {
                if (item == .string) try required.append(arena, item.string);
            }
        }
    }
    var args: std.ArrayList(ToolArg) = .empty;
    var it = properties.object.iterator();
    while (it.next()) |entry| {
        var prop = entry.value_ptr.*;
        if (defs == .object and defs.object.count() > 0) prop = try resolveRefs(arena, prop, defs);
        var desc: []const u8 = "No description provided.";
        var type_name: ?[]const u8 = null;
        if (prop == .object) {
            if (prop.object.get("description")) |d| {
                if (d == .string) desc = d.string;
            }
            if (prop.object.get("type")) |t| {
                if (t == .string) type_name = t.string;
            }
        }
        var is_required = false;
        for (required.items) |r| {
            if (std.mem.eql(u8, r, entry.key_ptr.*)) is_required = true;
        }
        const full_desc = if (is_required)
            try std.fmt.allocPrint(arena, "{s} (Required)", .{desc})
        else
            desc;
        try args.append(arena, .{
            .name = entry.key_ptr.*,
            .schema = prop,
            .arg_type = argType(type_name),
            .desc = full_desc,
        });
    }
    return args.items;
}

test "sse frames split events on blank lines and join data lines" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const body = "event: message\ndata: {\"a\":1}\n\ndata: part1\ndata: part2\n\n";
    const frames = try sseFrames(arena, body);
    try std.testing.expectEqual(@as(usize, 2), frames.len);
    try std.testing.expectEqualStrings("{\"a\":1}", frames[0]);
    try std.testing.expectEqualStrings("part1\npart2", frames[1]);
}

test "parseResponse skips foreign ids and raises server errors" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const foreign = try parseResponse(arena, "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/x\"}", 3);
    try std.testing.expect(foreign.skip);
    const wrong = try parseResponse(arena, "{\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{}}", 3);
    try std.testing.expect(wrong.skip);
    try std.testing.expectError(error.RpcError, parseResponse(arena, "{\"jsonrpc\":\"2.0\",\"id\":3,\"error\":{\"message\":\"nope\"}}", 3));
    const good = try parseResponse(arena, "{\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{\"x\":1}}", 3);
    try std.testing.expect(!good.skip);
    try std.testing.expect(good.result == .object);
}

test "convertToolResult text concat, unwrap, error propagation" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const text_part = struct {
        fn make(a: Allocator, text: []const u8) !Value {
            var obj: Record = .empty;
            try obj.put(a, "type", .{ .string = "text" });
            try obj.put(a, "text", .{ .string = text });
            return .{ .object = obj };
        }
    };
    const single = try text_part.make(arena, "hello");
    var single_arr = [_]Value{single};
    const one = try convertToolResult(arena, .{ .content = &single_arr }, false);
    try std.testing.expectEqualStrings("hello", one.string);
    var two_parts = [_]Value{ try text_part.make(arena, "a"), try text_part.make(arena, "b") };
    const two = try convertToolResult(arena, .{ .content = &two_parts }, false);
    try std.testing.expect(two == .array);
    try std.testing.expectEqual(@as(usize, 2), two.array.items.len);
    try std.testing.expectError(error.RpcError, convertToolResult(arena, .{ .content = &single_arr, .is_error = true }, false));
    var structured_obj: Record = .empty;
    try structured_obj.put(arena, "k", .{ .integer = 1 });
    const structured = try convertToolResult(arena, .{ .content = &single_arr, .structured = .{ .object = structured_obj }, .structured_present = true }, true);
    try std.testing.expect(structured == .object);
}

test "convertInputSchema type mapping, required suffix, default description" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prop: Record = .empty;
    try prop.put(arena, "type", .{ .string = "integer" });
    var prop2: Record = .empty;
    try prop2.put(arena, "type", .{ .string = "string" });
    try prop2.put(arena, "description", .{ .string = "a name" });
    var props: Record = .empty;
    try props.put(arena, "a", .{ .object = prop });
    try props.put(arena, "name", .{ .object = prop2 });
    var required: runtime_value.Array = .init(arena);
    try required.append(.{ .string = "a" });
    var schema: Record = .empty;
    try schema.put(arena, "properties", .{ .object = props });
    try schema.put(arena, "required", .{ .array = required });
    const args = try convertInputSchema(arena, .{ .object = schema });
    try std.testing.expectEqual(@as(usize, 2), args.len);
    for (args) |arg| {
        if (std.mem.eql(u8, arg.name, "a")) {
            try std.testing.expectEqual(ArgType.integer, arg.arg_type);
            try std.testing.expectEqualStrings("No description provided. (Required)", arg.desc);
        } else {
            try std.testing.expectEqualStrings("a name", arg.desc);
        }
    }
}

test "argType mapping matches the reference table" {
    try std.testing.expectEqual(ArgType.integer, argType("integer"));
    try std.testing.expectEqual(ArgType.float, argType("number"));
    try std.testing.expectEqual(ArgType.boolean, argType("boolean"));
    try std.testing.expectEqual(ArgType.array, argType("array"));
    try std.testing.expectEqual(ArgType.object, argType("object"));
    try std.testing.expectEqual(ArgType.string, argType("string"));
    try std.testing.expectEqual(ArgType.any, argType(null));
    try std.testing.expectEqual(ArgType.any, argType("custom"));
}

// --- ReAct integration: runtime tool conversion ------------------------------

const react = @import("react.zig");
const predict = @import("predict.zig");

/// Closure backing an MCP-converted `react.Tool`; lives in the caller arena.
pub const ToolClosure = struct {
    client: *Client,
    name: []const u8,
};

fn toolTrampoline(context: ?*anyopaque, ctx: predict.Context, args: *const Record) react.ToolError!Value {
    const closure: *ToolClosure = @ptrCast(@alignCast(context orelse return error.ToolFailed));
    const result = closure.client.callTool(ctx.arena, closure.name, args.*) catch return error.ToolFailed;
    return convertToolResult(ctx.arena, result, false) catch return error.ToolFailed;
}

fn schemaTypeName(arg_type: ArgType) []const u8 {
    return switch (arg_type) {
        .string => "string",
        .integer => "integer",
        .float => "number",
        .boolean => "boolean",
        .array => "array",
        .object => "object",
        .any => "Any",
    };
}

/// `dspy.Tool.from_mcp_tool` equivalent: wrap one server tool as a runtime
/// `react.Tool` whose invocation calls through the client. Everything lives
/// in `arena`, which must outlive the tool and the agents using it.
pub fn toolFromMcp(arena: Allocator, client: *Client, info: ToolInfo) Error!react.Tool {
    const closure = try arena.create(ToolClosure);
    closure.* = .{ .client = client, .name = try arena.dupe(u8, info.name) };
    const converted = try convertInputSchema(arena, info.input_schema);
    const args = try arena.alloc(react.Arg, converted.len);
    for (converted, args) |c, *arg| {
        arg.* = .{ .name = c.name, .schema_type = schemaTypeName(c.arg_type), .description = c.desc };
    }
    return .{
        .name = closure.name,
        .desc = info.description,
        .args = args,
        .context = closure,
        .func = toolTrampoline,
    };
}

/// Convert every server tool, ready for `ReAct.initRuntime`.
pub fn toolsFromMcp(arena: Allocator, client: *Client) Error![]react.Tool {
    const infos = try client.listTools(arena);
    const out = try arena.alloc(react.Tool, infos.len);
    for (infos, out) |info, *tool| tool.* = try toolFromMcp(arena, client, info);
    return out;
}
