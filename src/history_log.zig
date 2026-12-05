//! DSPy `GLOBAL_HISTORY` and `inspect_history`.
//! Upstream: dspy/clients/base_lm.py (`MAX_HISTORY_SIZE`, `record_history`,
//! `inspect_history`) and dspy/utils/inspect_history.py (DSPy 3.5.0).
//!
//! A caller-reserved FIFO: entry count is capped at `max_entries` (Source
//! 10,000) and bytes at the reserved buffer; the oldest entries are evicted
//! first, as Source `pop(0)` does. Each entry is stored once as the JSON of
//! Source's history dict, so `dump` persists it and `inspect` renders it
//! without retaining any graph. Nothing grows after init. An entry larger
//! than the whole buffer is counted in `dropped` and skipped; recording never
//! fails the LM call.
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const lm = @import("lm.zig");
const adapter = @import("adapter.zig");
const lm_history = @import("lm_history.zig");

pub const max_entries = lm_history.global_capacity;

pub const Span = struct { offset: usize, len: usize };

pub const HistoryLog = struct {
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    bytes: []u8,
    spans: []Span,
    head: usize = 0,
    count: usize = 0,
    write: usize = 0,
    recorded: u64 = 0,
    dropped: u64 = 0,

    /// `spans.len` is the entry cap; at most `max_entries`.
    pub fn init(io: std.Io, bytes: []u8, spans: []Span) HistoryLog {
        assert(spans.len > 0 and spans.len <= max_entries);
        assert(bytes.len > 0);
        return .{ .io = io, .bytes = bytes, .spans = spans };
    }

    pub fn len(self: *HistoryLog) usize {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.count;
    }

    pub fn clear(self: *HistoryLog) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.head = 0;
        self.count = 0;
        self.write = 0;
    }

    /// Source `record_history` for one completed LM call.
    pub fn record(self: *HistoryLog, model: lm.LM, request: *const lm.Request, outputs: []const lm.Completion) void {
        const timestamp = std.Io.Clock.real.now(self.io).nanoseconds;
        var random: [16]u8 = undefined;
        self.io.randomSecure(&random) catch @memset(&random, 0);
        random[6] = (random[6] & 0x0f) | 0x40;
        random[8] = (random[8] & 0x3f) | 0x80;
        const entry: Entry = .{ .model = model, .request = request, .outputs = outputs, .timestamp_ns = timestamp, .uuid = random };
        var counter: Writer.Discarding = .init(&.{});
        entry.write(&counter.writer) catch {
            self.countDropped();
            return;
        };
        const size: usize = @intCast(counter.fullCount());
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (size == 0 or size > self.bytes.len) {
            self.dropped += 1;
            return;
        }
        var fixed: Writer = .fixed(self.push(size));
        entry.write(&fixed) catch unreachable;
        assert(fixed.end == size);
    }

    /// Appends one already-serialized entry, e.g. a line of a previous
    /// `dump`, so history persists across processes. Returns false when the
    /// entry exceeds the whole buffer.
    pub fn restore(self: *HistoryLog, json: []const u8) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (json.len == 0 or json.len > self.bytes.len) {
            self.dropped += 1;
            return false;
        }
        @memcpy(self.push(json.len), json);
        return true;
    }

    fn push(self: *HistoryLog, size: usize) []u8 {
        assert(size > 0 and size <= self.bytes.len);
        const offset = self.reserve(size);
        self.spans[(self.head + self.count) % self.spans.len] = .{ .offset = offset, .len = size };
        self.count += 1;
        self.write = offset + size;
        self.recorded += 1;
        return self.bytes[offset..][0..size];
    }

    fn countDropped(self: *HistoryLog) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.dropped += 1;
    }

    /// Evicts oldest entries until `size` contiguous bytes are free.
    fn reserve(self: *HistoryLog, size: usize) usize {
        var offset = self.write;
        if (offset + size > self.bytes.len) {
            // Entries after the write position are the oldest; wrap past them.
            while (self.count > 0 and self.spans[self.head].offset >= self.write) self.evict();
            offset = 0;
        }
        while (self.count > 0) {
            const oldest = self.spans[self.head];
            const overlaps = oldest.offset < offset + size and offset < oldest.offset + oldest.len;
            if (self.count < self.spans.len and !overlaps) break;
            self.evict();
        }
        if (self.count == 0) offset = if (offset + size > self.bytes.len) 0 else offset;
        return offset;
    }

    fn evict(self: *HistoryLog) void {
        assert(self.count > 0);
        self.head = (self.head + 1) % self.spans.len;
        self.count -= 1;
    }

    /// The stored JSON of the `index`-th oldest entry; borrowed until the next
    /// `record` or `clear`.
    pub fn entryJson(self: *HistoryLog, index: usize) ?[]const u8 {
        if (index >= self.count) return null;
        const span = self.spans[(self.head + index) % self.spans.len];
        return self.bytes[span.offset..][0..span.len];
    }

    /// Persists every retained entry as JSON Lines, oldest first.
    pub fn dump(self: *HistoryLog, writer: *Writer) Writer.Error!void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (0..self.count) |index| {
            try writer.writeAll(self.entryJson(index).?);
            try writer.writeByte('\n');
        }
    }

    /// Source `dspy.inspect_history(n, file)`: `use_colors` is Source's
    /// `file is None`. `scratch` bounds the parse of one entry.
    pub fn inspect(self: *HistoryLog, writer: *Writer, n: usize, use_colors: bool, scratch: []u8) (Writer.Error || error{ OutOfMemory, InvalidHistoryEntry })!void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const first = self.count - @min(n, self.count);
        for (first..self.count) |index| {
            var fixed: std.heap.FixedBufferAllocator = .init(scratch);
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, fixed.allocator(), self.entryJson(index).?, .{}) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidHistoryEntry,
            };
            try renderEntry(writer, parsed, use_colors);
        }
        try writer.writeAll("\n\n\n\n");
    }
};

const Entry = struct {
    model: lm.LM,
    request: *const lm.Request,
    outputs: []const lm.Completion,
    timestamp_ns: i96,
    uuid: [16]u8,

    fn write(entry: Entry, writer: *Writer) Writer.Error!void {
        var json: std.json.Stringify = .{ .writer = writer, .options = .{} };
        try json.beginObject();
        try json.objectField("prompt");
        try json.write(null);
        try json.objectField("messages");
        try json.beginArray();
        for (entry.request.messages) |message| try writeMessage(&json, message);
        try json.endArray();
        try json.objectField("kwargs");
        try writeKwargs(&json, entry.request.options);
        try json.objectField("outputs");
        try json.beginArray();
        for (entry.outputs) |output| try writeOutput(&json, output);
        try json.endArray();
        try json.objectField("usage");
        try writeUsage(&json, entry.outputs);
        try json.objectField("cost");
        try json.write(null);
        var stamp: [26]u8 = undefined;
        try json.objectField("timestamp");
        try json.write(lm_history.formatIso(entry.timestamp_ns, &stamp) catch "Unknown time");
        const hex = std.fmt.bytesToHex(entry.uuid, .lower);
        var uuid: [36]u8 = undefined;
        _ = std.fmt.bufPrint(&uuid, "{s}-{s}-{s}-{s}-{s}", .{ hex[0..8], hex[8..12], hex[12..16], hex[16..20], hex[20..] }) catch unreachable;
        try json.objectField("uuid");
        try json.write(&uuid);
        try json.objectField("model");
        try json.write(entry.model.modelName());
        try json.objectField("response_model");
        try json.write(if (entry.outputs.len > 0) entry.outputs[0].metadata.model else null);
        try json.objectField("model_type");
        try json.write("chat");
        try json.endObject();
    }
};

fn writeMessage(json: *std.json.Stringify, message: adapter.Message) Writer.Error!void {
    try json.beginObject();
    try json.objectField("role");
    try json.write(message.role.name());
    try json.objectField("content");
    switch (message.content) {
        .text => |text| try json.write(text),
        .parts => |parts| try json.write(parts),
    }
    if (message.tool_calls.len > 0) {
        try json.objectField("tool_calls");
        try json.beginArray();
        for (message.tool_calls) |call| try writeToolCall(json, call.id, call.name, call.arguments);
        try json.endArray();
    }
    if (message.tool_call_id) |id| {
        try json.objectField("tool_call_id");
        try json.write(id);
    }
    try json.endObject();
}

fn writeToolCall(json: *std.json.Stringify, id: []const u8, name: []const u8, arguments: []const u8) Writer.Error!void {
    try json.beginObject();
    try json.objectField("id");
    try json.write(id);
    try json.objectField("type");
    try json.write("function");
    try json.objectField("function");
    try json.beginObject();
    try json.objectField("name");
    try json.write(name);
    try json.objectField("arguments");
    try json.write(arguments);
    try json.endObject();
    try json.endObject();
}

/// Source LM outputs: the text alone, or a dict when reasoning or tool calls
/// accompany it.
fn writeOutput(json: *std.json.Stringify, output: lm.Completion) Writer.Error!void {
    if (output.reasoning == null and output.tool_calls.len == 0) return json.write(output.text orelse "");
    try json.beginObject();
    try json.objectField("text");
    try json.write(output.text);
    if (output.reasoning) |reasoning| {
        try json.objectField("reasoning_content");
        try json.write(reasoning);
    }
    if (output.tool_calls.len > 0) {
        try json.objectField("tool_calls");
        try json.beginArray();
        for (output.tool_calls) |call| try writeToolCall(json, call.id, call.name, call.arguments);
        try json.endArray();
    }
    try json.endObject();
}

fn writeKwargs(json: *std.json.Stringify, options: lm.Options) Writer.Error!void {
    try json.beginObject();
    if (options.temperature) |t| {
        try json.objectField("temperature");
        try json.write(t);
    }
    if (options.top_p) |p| {
        try json.objectField("top_p");
        try json.write(p);
    }
    if (options.max_tokens) |m| {
        try json.objectField("max_tokens");
        try json.write(m);
    }
    try json.endObject();
}

/// LiteLLM usage names, summed over the call's completions' shared response.
fn writeUsage(json: *std.json.Stringify, outputs: []const lm.Completion) Writer.Error!void {
    try json.beginObject();
    if (outputs.len > 0) {
        const usage = outputs[0].metadata.usage;
        const pairs = [_]struct { []const u8, @TypeOf(usage.input_tokens) }{
            .{ "prompt_tokens", usage.input_tokens },
            .{ "completion_tokens", usage.output_tokens },
            .{ "total_tokens", usage.total_tokens },
        };
        for (pairs) |pair| if (pair[1] != .null) {
            try json.objectField(pair[0]);
            try json.write(pair[1]);
        };
    }
    try json.endObject();
}

// ---- Source pretty_print_history ----

fn colored(writer: *Writer, code: []const u8, text: []const u8, end: []const u8, use_colors: bool) Writer.Error!void {
    if (use_colors) try writer.print("\x1b[{s}m", .{code});
    try writer.writeAll(text);
    if (use_colors) try writer.writeAll("\x1b[0m");
    try writer.writeAll(end);
}

/// Python `print(_green(text))`: `_green` left-strips, `print` adds a newline.
fn green(w: *Writer, text: []const u8, c: bool) Writer.Error!void {
    try colored(w, "32", std.mem.trimStart(u8, text, &python_whitespace), "\n\n", c);
}
fn red(w: *Writer, text: []const u8, c: bool) Writer.Error!void {
    try colored(w, "31", text, "\n\n", c);
}
fn blue(w: *Writer, text: []const u8, c: bool) Writer.Error!void {
    try colored(w, "34", text, "\n\n", c);
}

const python_whitespace = [_]u8{ ' ', '\t', '\n', '\r', 0x0b, 0x0c, 0x1c, 0x1d, 0x1e, 0x1f };

fn strip(text: []const u8) []const u8 {
    return std.mem.trim(u8, text, &python_whitespace);
}

fn renderEntry(w: *Writer, entry: std.json.Value, c: bool) (Writer.Error || error{InvalidHistoryEntry})!void {
    if (entry != .object) return error.InvalidHistoryEntry;
    const object = entry.object;
    try w.writeAll("\n\n\n\n");
    var stamp_buffer: [64]u8 = undefined;
    const stamp = if (object.get("timestamp")) |t| (if (t == .string) t.string else "Unknown time") else "Unknown time";
    try blue(w, std.fmt.bufPrint(&stamp_buffer, "[{s}]", .{stamp[0..@min(stamp.len, 60)]}) catch unreachable, c);
    const messages = object.get("messages") orelse return error.InvalidHistoryEntry;
    if (messages != .array) return error.InvalidHistoryEntry;
    for (messages.array.items) |message| {
        if (message != .object) return error.InvalidHistoryEntry;
        const role = message.object.get("role") orelse return error.InvalidHistoryEntry;
        if (role != .string or role.string.len == 0) return error.InvalidHistoryEntry;
        if (c) try w.writeAll("\x1b[31m");
        try w.writeByte(std.ascii.toUpper(role.string[0]));
        for (role.string[1..]) |byte| try w.writeByte(std.ascii.toLower(byte));
        try w.writeAll(" message:");
        if (c) try w.writeAll("\x1b[0m");
        try w.writeAll("\n\n");
        const content = message.object.get("content") orelse .null;
        switch (content) {
            .string => |text| {
                try w.writeAll(strip(text));
                try w.writeByte('\n');
            },
            .array => |parts| for (parts.items) |part| try renderPart(w, part, c),
            else => {},
        }
        if (message.object.get("tool_calls")) |calls| try renderToolCalls(w, calls, c);
        try w.writeAll("\n\n");
    }
    const outputs = object.get("outputs") orelse return error.InvalidHistoryEntry;
    if (outputs != .array or outputs.array.items.len == 0) return error.InvalidHistoryEntry;
    const first = outputs.array.items[0];
    switch (first) {
        .object => |output| {
            if (output.get("text")) |text| if (text == .string and text.string.len > 0) {
                try red(w, "Response:", c);
                try green(w, strip(text.string), c);
            };
            if (output.get("tool_calls")) |calls| try renderToolCalls(w, calls, c);
        },
        .string => |text| {
            try red(w, "Response:", c);
            try green(w, strip(text), c);
        },
        else => return error.InvalidHistoryEntry,
    }
    if (outputs.array.items.len > 1) {
        var choices: [64]u8 = undefined;
        const text = std.fmt.bufPrint(&choices, " \t (and {d} other completions)", .{outputs.array.items.len - 1}) catch unreachable;
        try colored(w, "31", text, "\n", c);
    }
}

fn renderToolCalls(w: *Writer, calls: std.json.Value, c: bool) (Writer.Error || error{InvalidHistoryEntry})!void {
    if (calls == .null) return;
    if (calls != .array) return error.InvalidHistoryEntry;
    if (calls.array.items.len == 0) return;
    try red(w, "Tool calls:", c);
    for (calls.array.items) |call| {
        if (call != .object) return error.InvalidHistoryEntry;
        const function = call.object.get("function");
        var name: []const u8 = "<unknown>";
        var arguments: std.json.Value = .{ .object = .empty };
        if (call.object.get("name")) |n| if (n == .string) {
            name = n.string;
        };
        if (call.object.get("args") orelse call.object.get("arguments")) |a| arguments = a;
        if (function) |f| if (f == .object) {
            if (f.object.get("name")) |n| if (n == .string and n.string.len > 0) {
                name = n.string;
            };
            if (f.object.get("arguments")) |a| if (a != .null) {
                arguments = a;
            };
        };
        if (c) try w.writeAll("\x1b[32m");
        try w.writeAll(std.mem.trimStart(u8, name, &python_whitespace));
        try w.writeAll(": ");
        try writeArguments(w, arguments);
        if (c) try w.writeAll("\x1b[0m");
        try w.writeAll("\n\n");
    }
}

/// `json.loads` a string argument when valid, then `json.dumps(...,
/// ensure_ascii=False)` containers or `str()` anything else.
fn writeArguments(w: *Writer, arguments: std.json.Value) Writer.Error!void {
    switch (arguments) {
        .string => |text| {
            var buffer: [16 * 1024]u8 = undefined;
            var fixed: std.heap.FixedBufferAllocator = .init(&buffer);
            const decoded = std.json.parseFromSliceLeaky(std.json.Value, fixed.allocator(), text, .{}) catch return w.writeAll(text);
            if (decoded == .object or decoded == .array) return pythonDumps(w, decoded);
            return w.writeAll(text);
        },
        .object, .array => try pythonDumps(w, arguments),
        else => try pythonDumps(w, arguments),
    }
}

/// Python `json.dumps(value, ensure_ascii=False)`.
pub fn pythonDumps(w: *Writer, v: std.json.Value) Writer.Error!void {
    switch (v) {
        .null => try w.writeAll("null"),
        .bool => |b| try w.writeAll(if (b) "true" else "false"),
        .integer => |i| try w.print("{d}", .{i}),
        .float => |f| try w.print("{d}", .{f}),
        .number_string => |s| try w.writeAll(s),
        .string => |s| try pythonString(w, s),
        .array => |a| {
            try w.writeByte('[');
            for (a.items, 0..) |item, i| {
                if (i > 0) try w.writeAll(", ");
                try pythonDumps(w, item);
            }
            try w.writeByte(']');
        },
        .object => |o| {
            try w.writeByte('{');
            var it = o.iterator();
            var i: usize = 0;
            while (it.next()) |kv| : (i += 1) {
                if (i > 0) try w.writeAll(", ");
                try pythonString(w, kv.key_ptr.*);
                try w.writeAll(": ");
                try pythonDumps(w, kv.value_ptr.*);
            }
            try w.writeByte('}');
        },
    }
}

fn pythonString(w: *Writer, s: []const u8) Writer.Error!void {
    try w.writeByte('"');
    for (s) |byte| switch (byte) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0x08 => try w.writeAll("\\b"),
        0x0c => try w.writeAll("\\f"),
        0...0x07, 0x0b, 0x0e...0x1f => try w.print("\\u{x:0>4}", .{byte}),
        else => try w.writeByte(byte),
    };
    try w.writeByte('"');
}

fn renderPart(w: *Writer, part: std.json.Value, c: bool) (Writer.Error || error{InvalidHistoryEntry})!void {
    if (part != .object) return error.InvalidHistoryEntry;
    const o = part.object;
    const kind = if (o.get("type")) |t| (if (t == .string) t.string else "") else "";
    if (std.mem.eql(u8, kind, "text")) {
        const text = if (o.get("text")) |t| (if (t == .string) t.string else "") else "";
        try w.writeAll(strip(text));
        return w.writeByte('\n');
    }
    const media = [_][]const u8{ "image", "audio", "video", "document", "binary" };
    for (media) |m| if (std.mem.eql(u8, kind, m)) {
        if (c) try w.writeAll("\x1b[34m");
        const media_type = if (o.get("media_type")) |t| (if (t == .string) t.string else "") else "";
        try w.print("<{s} {s}: ", .{ kind, media_type });
        if (o.get("data")) |data| if (data != .null) {
            const length = if (data == .string) std.unicode.utf8CountCodepoints(data.string) catch data.string.len else 0;
            try w.print("base64 ({d} chars)", .{length});
        } else try writeWhere(w, o) else try writeWhere(w, o);
        try w.writeByte('>');
        if (c) try w.writeAll("\x1b[0m");
        return w.writeAll("\n\n");
    };
    if (std.mem.eql(u8, kind, "tool_call")) {
        if (c) try w.writeAll("\x1b[32m");
        const name = if (o.get("name")) |n| (if (n == .string) n.string else "None") else "None";
        try w.print("{s}: ", .{std.mem.trimStart(u8, name, &python_whitespace)});
        try pythonDumps(w, o.get("input") orelse .{ .object = .empty });
        if (c) try w.writeAll("\x1b[0m");
        return w.writeAll("\n\n");
    }
    if (c) try w.writeAll("\x1b[34m");
    try w.print("<{s}>", .{kind});
    if (c) try w.writeAll("\x1b[0m");
    try w.writeAll("\n\n");
}

fn writeWhere(w: *Writer, o: std.json.ObjectMap) Writer.Error!void {
    for ([_][]const u8{ "url", "file_id", "path" }) |key| if (o.get(key)) |v| if (v == .string and v.string.len > 0) return w.writeAll(v.string);
}

const testing = std.testing;

const fixture_entries = [_][]const u8{
    \\{"prompt": null, "messages": [{"role": "system", "content": "  Be brief.\n"}, {"role": "user", "content": [{"type": "text", "text": "What is 2+2?"}, {"type": "image_url", "image_url": {"url": "x"}}]}], "kwargs": {}, "outputs": ["  4\n"], "usage": {}, "cost": null, "timestamp": "2026-12-04T21:00:00.123456", "uuid": "u", "model": "m", "response_model": null, "model_type": "chat"}
    ,
    \\{"prompt": null, "messages": [{"role": "user", "content": "Weather?"}], "kwargs": {}, "outputs": [{"text": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\": \"Bern\", \"n\": 2}"}}]}, "second"], "usage": {}, "cost": null, "timestamp": "2026-12-04T21:00:01", "uuid": "v", "model": "m", "response_model": null, "model_type": "chat"}
    ,
};

// Generated by DSPy 3.5.0 dspy.utils.inspect_history.pretty_print_history
// over fixture_entries with n=2, to a file and to stdout.
const fixture_plain = "\n\n\n\n[2026-12-04T21:00:00.123456]\n\nSystem message:\n\nBe brief.\n\n\nUser message:\n\nWhat is 2+2?\n<image_url>\n\n\n\nResponse:\n\n4\n\n\n\n\n\n[2026-12-04T21:00:01]\n\nUser message:\n\nWeather?\n\n\nTool calls:\n\nweather: {\"city\": \"Bern\", \"n\": 2}\n\n \t (and 1 other completions)\n\n\n\n\n";
const fixture_colored = "\n\n\n\n\x1b[34m[2026-12-04T21:00:00.123456]\x1b[0m\n\n\x1b[31mSystem message:\x1b[0m\n\nBe brief.\n\n\n\x1b[31mUser message:\x1b[0m\n\nWhat is 2+2?\n\x1b[34m<image_url>\x1b[0m\n\n\n\n\x1b[31mResponse:\x1b[0m\n\n\x1b[32m4\x1b[0m\n\n\n\n\n\n\x1b[34m[2026-12-04T21:00:01]\x1b[0m\n\n\x1b[31mUser message:\x1b[0m\n\nWeather?\n\n\n\x1b[31mTool calls:\x1b[0m\n\n\x1b[32mweather: {\"city\": \"Bern\", \"n\": 2}\x1b[0m\n\n\x1b[31m \t (and 1 other completions)\x1b[0m\n\n\n\n\n";

test "inspect matches DSPy pretty_print_history with and without colors" {
    var bytes: [4096]u8 = undefined;
    var spans: [4]Span = undefined;
    var log: HistoryLog = .init(testing.io, &bytes, &spans);
    for (fixture_entries) |entry| try testing.expect(log.restore(entry));
    var scratch: [32 * 1024]u8 = undefined;
    var out: [4096]u8 = undefined;
    var plain: Writer = .fixed(&out);
    try log.inspect(&plain, 2, false, &scratch);
    try testing.expectEqualStrings(fixture_plain, plain.buffered());
    var colored_out: [4096]u8 = undefined;
    var colored_writer: Writer = .fixed(&colored_out);
    try log.inspect(&colored_writer, 5, true, &scratch);
    try testing.expectEqualStrings(fixture_colored, colored_writer.buffered());
}

test "history evicts oldest first at the entry cap and the byte budget" {
    var bytes: [64]u8 = undefined;
    var spans: [3]Span = undefined;
    var log: HistoryLog = .init(testing.io, &bytes, &spans);
    for ([_][]const u8{ "\"a\"", "\"b\"", "\"c\"", "\"d\"" }) |entry| try testing.expect(log.restore(entry));
    try testing.expectEqual(@as(usize, 3), log.len());
    try testing.expectEqualStrings("\"b\"", log.entryJson(0).?);
    try testing.expectEqualStrings("\"d\"", log.entryJson(2).?);
    const wide = "\"" ++ "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" ++ "\"";
    try testing.expect(log.restore(wide));
    try testing.expectEqualStrings(wide, log.entryJson(log.len() - 1).?);
    var total: usize = 0;
    for (0..log.len()) |i| total += log.entryJson(i).?.len;
    try testing.expect(total <= bytes.len);
    try testing.expect(!log.restore("\"" ++ "yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy" ++ "\""));
    try testing.expectEqual(@as(u64, 1), log.dropped);
    try testing.expectEqualStrings(wide, log.entryJson(log.len() - 1).?);
    var dumped: [128]u8 = undefined;
    var writer: Writer = .fixed(&dumped);
    try log.dump(&writer);
    try testing.expect(std.mem.endsWith(u8, writer.buffered(), wide ++ "\n"));
}

test "history is capped at DSPy MAX_HISTORY_SIZE" {
    try testing.expectEqual(@as(usize, 10_000), max_entries);
}

test "Predict calls record into the configured history and inspect renders them" {
    const predict = @import("predict.zig");
    const Sig = @import("signature.zig").Signature(struct {
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { answer: []const u8 };
    });
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    var bytes: [16 * 1024]u8 = undefined;
    var spans: [2]Span = undefined;
    var log: HistoryLog = .init(testing.io, &bytes, &spans);
    var script: lm.ScriptedLM = .{ .responses = &.{ "{\"answer\":\"one\"}", "{\"answer\":\"two\"}", "{\"answer\":\"three\"}" } };
    const program: predict.Predict(Sig) = .{};
    for (0..3) |_| _ = try program.call(.{
        .workspace = @import("workspace.zig").forTests(),
        .arena = memory.allocator(),
        .lm = script.lm(),
        .adapter = .json,
        .history = &log,
    }, .{ .question = "q" });
    try testing.expectEqual(@as(usize, 2), log.count);
    try testing.expectEqual(@as(u64, 3), log.recorded);
    var scratch: [32 * 1024]u8 = undefined;
    var out: [8192]u8 = undefined;
    var writer: Writer = .fixed(&out);
    try log.inspect(&writer, 1, false, &scratch);
    try testing.expect(std.mem.indexOf(u8, writer.buffered(), "Response:") != null);
    try testing.expect(std.mem.indexOf(u8, writer.buffered(), "three") != null);
    try testing.expect(std.mem.indexOf(u8, writer.buffered(), "two") == null);
}
