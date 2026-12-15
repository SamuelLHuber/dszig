//! Server-sent-event serialization for native streaming programs.
//!
//! This is the typed Zig mapping of `dspy.streaming.streaming_response`: raw
//! canonical stream deltas/end markers become DSPy's nested EngineChunk JSON
//! string form, final predictions become compact prediction objects, and the
//! caller writes `[DONE]` after exhaustion. Unsupported typed stream events
//! fail explicitly instead of being silently coerced.
const std = @import("std");
const async_stream = @import("async_stream.zig");
const openai = @import("openai_stream.zig");
const predict = @import("predict.zig");
const prediction_mod = @import("prediction.zig");
const runtime = @import("runtime_value.zig");
const value = @import("value.zig");

pub const Error = error{
    UnknownStreamEvent,
    StreamToolIndexTooLong,
    TooManyStreamTools,
    StreamIdTooLong,
    StreamModelTooLong,
    InvalidUtf8,
    UnsupportedPrediction,
};

fn ResultOf(comptime Program: type) type {
    const Input = Program.Input;
    return @typeInfo(@TypeOf(predict.callProgram(
        @as(*const Program, undefined),
        @as(predict.Context, undefined),
        @as(Input, undefined),
    ))).error_union.payload;
}

/// Stateful serializer for one `AsyncProgram(Program)` stream. The state is
/// small and inline: DSPy's bridge assigns dense indices to tool-call part
/// indices, so at most `max_tools` distinct indices are retained.
pub fn Serializer(
    comptime Program: type,
    comptime max_tools: usize,
    comptime max_tool_index_bytes: usize,
    comptime max_response_id_bytes: usize,
    comptime max_model_bytes: usize,
) type {
    const Result = ResultOf(Program);
    if (!prediction_mod.isPrediction(Result)) {
        @compileError("dszig: streaming_response requires a program whose call result is a Prediction");
    }
    return struct {
        const Self = @This();
        pub const Event = async_stream.AsyncProgram(Program).Event;

        id_len: ?usize = null,
        id_bytes: [max_response_id_bytes]u8 = undefined,
        model_len: ?usize = null,
        model_bytes: [max_model_bytes]u8 = undefined,
        predictor_id: ?usize = null,
        tools: [max_tools]ToolIndex = undefined,
        tool_count: usize = 0,

        const ToolIndex = struct {
            len: usize = 0,
            bytes: [max_tool_index_bytes]u8 = undefined,

            fn key(self: *const ToolIndex) []const u8 {
                return self.bytes[0..self.len];
            }
        };

        /// Write one SSE frame for a raw chunk or final prediction. Returns
        /// false for events DSPy's bridge does not emit (stream start and
        /// opaque continuation state).
        pub fn writeEvent(self: *Self, scratch: std.mem.Allocator, writer: *std.Io.Writer, event: Event) (Error || std.mem.Allocator.Error || std.Io.Writer.Error)!bool {
            return switch (event) {
                .raw => |raw| self.writeRaw(scratch, writer, raw),
                .prediction => |prediction| blk: {
                    try writePrediction(scratch, writer, Result, prediction);
                    break :blk true;
                },
                .field, .status_message => error.UnknownStreamEvent,
            };
        }

        pub fn writeDone(writer: *std.Io.Writer) std.Io.Writer.Error!void {
            try writer.writeAll("data: [DONE]\n\n");
        }

        fn writeRaw(self: *Self, scratch: std.mem.Allocator, writer: *std.Io.Writer, event: openai.Event) (Error || std.mem.Allocator.Error || std.Io.Writer.Error)!bool {
            switch (event) {
                .start => |start| {
                    try self.setMetadata(start.id, start.model);
                    self.predictor_id = start.predictor_id;
                    self.tool_count = 0;
                    return false;
                },
                .delta => |delta| {
                    if (delta.data == .continuation) return false;
                    try self.validateDelta(delta);
                    if (delta.predictor_id) |id| self.predictor_id = id;
                    try writer.writeAll("data: {\"chunk\":\"");
                    var escaped: JsonEscapedWriter = .{ .sink = writer };
                    try self.writeDeltaChunk(scratch, &escaped.writer, delta);
                    try writer.writeAll("\"}\n\n");
                    return true;
                },
                .end => |end| {
                    if (end.predictor_id) |id| self.predictor_id = id;
                    try writer.writeAll("data: {\"chunk\":\"");
                    var escaped: JsonEscapedWriter = .{ .sink = writer };
                    try self.writeEndChunk(scratch, &escaped.writer, end);
                    try writer.writeAll("\"}\n\n");
                    return true;
                },
                .provider_error => return error.UnknownStreamEvent,
            }
        }

        fn setMetadata(self: *Self, id: ?[]const u8, model: []const u8) Error!void {
            if (id) |bytes| {
                try validatePythonStringBytes(bytes);
                if (bytes.len > self.id_bytes.len) return error.StreamIdTooLong;
                @memcpy(self.id_bytes[0..bytes.len], bytes);
                self.id_len = bytes.len;
            } else self.id_len = null;
            try validatePythonStringBytes(model);
            if (model.len > self.model_bytes.len) return error.StreamModelTooLong;
            @memcpy(self.model_bytes[0..model.len], model);
            self.model_len = model.len;
        }

        fn storedId(self: *const Self) ?[]const u8 {
            return if (self.id_len) |len| self.id_bytes[0..len] else null;
        }

        fn storedModel(self: *const Self) ?[]const u8 {
            return if (self.model_len) |len| self.model_bytes[0..len] else null;
        }

        fn writeChunkPrefix(self: *const Self, scratch: std.mem.Allocator, writer: *std.Io.Writer) !void {
            try writer.writeAll("{\"id\": ");
            try writeOptionalPythonString(scratch, writer, self.storedId());
            try writer.writeAll(", \"model\": ");
            try writeOptionalPythonString(scratch, writer, self.storedModel());
            try writer.writeAll(", \"predict_id\": ");
            if (self.predictor_id) |id| try writer.print("{d}", .{id}) else try writer.writeAll("null");
            try writer.writeAll(", \"choices\": [{\"index\": 0, \"delta\": {");
        }

        fn writeChunkSuffix(self: *const Self, writer: *std.Io.Writer, finish_reason: ?@import("lm.zig").FinishReason) !void {
            _ = self;
            try writer.writeAll("}, \"finish_reason\": ");
            if (finish_reason) |reason| {
                const text = switch (reason) {
                    .tool_call => "tool_calls",
                    .stop => "stop",
                    .length => "length",
                    .content_filter => "content_filter",
                    .@"error" => "error",
                };
                try writePythonString(writer, text);
            } else try writer.writeAll("null");
            try writer.writeAll("}]}");
        }

        fn writeDeltaChunk(self: *Self, scratch: std.mem.Allocator, writer: *std.Io.Writer, delta: anytype) !void {
            try self.writeChunkPrefix(scratch, writer);
            switch (delta.data) {
                .text => |part| {
                    try writer.writeAll("\"content\": ");
                    try writePythonString(writer, part.text);
                },
                .thinking => |text| {
                    try writer.writeAll("\"reasoning_content\": ");
                    try writePythonString(writer, text);
                    try writer.writeAll(", \"content\": null");
                },
                .tool_call => |tool| {
                    const index = try self.toolIndex(delta.part_index);
                    try writer.print("\"tool_calls\": [{{\"index\": {d}, \"type\": \"function\", \"function\": {{\"arguments\": ", .{index});
                    try writePythonString(writer, tool.input);
                    if (tool.name) |name| {
                        try writer.writeAll(", \"name\": ");
                        try writePythonString(writer, name);
                    }
                    try writer.writeAll("}");
                    if (tool.id) |id| {
                        try writer.writeAll(", \"id\": ");
                        try writePythonString(writer, id);
                    }
                    try writer.writeAll("}], \"content\": null");
                },
                .citation => |part| {
                    try writer.writeAll("\"provider_specific_fields\": {\"citation\": {");
                    var first = true;
                    if (part.text) |text| {
                        try writer.writeAll("\"text\": ");
                        try writePythonString(writer, text);
                        first = false;
                    }
                    if (part.title) |title| {
                        if (!first) try writer.writeAll(", ");
                        try writer.writeAll("\"title\": ");
                        try writePythonString(writer, title);
                        first = false;
                    }
                    if (part.url) |url| {
                        if (!first) try writer.writeAll(", ");
                        try writer.writeAll("\"url\": ");
                        try writePythonString(writer, url);
                    }
                    try writer.writeAll("}}, \"content\": null");
                },
                .image, .audio => {
                    const media = switch (delta.data) {
                        .image => |part| part,
                        .audio => |part| part,
                        else => unreachable,
                    };
                    const name = if (delta.data == .image) "image" else "audio";
                    try writer.print("\"{s}\": {{\"data\": ", .{name});
                    try writeOptionalPythonString(scratch, writer, media.data);
                    try writer.writeAll(", \"url\": ");
                    try writeOptionalPythonString(scratch, writer, media.url);
                    try writer.writeAll(", \"file_id\": ");
                    try writeOptionalPythonString(scratch, writer, media.file_id);
                    try writer.writeAll(", \"media_type\": ");
                    try writeOptionalPythonString(scratch, writer, media.media_type);
                    try writer.writeAll("}, \"content\": null");
                },
                .continuation => unreachable,
            }
            try self.writeChunkSuffix(writer, null);
        }

        fn writeEndChunk(self: *const Self, scratch: std.mem.Allocator, writer: *std.Io.Writer, end: anytype) !void {
            try self.writeChunkPrefix(scratch, writer);
            try writer.writeAll("\"content\": null");
            try self.writeChunkSuffix(writer, end.finish_reason);
        }

        fn validateDelta(self: *const Self, delta: anytype) Error!void {
            switch (delta.data) {
                .text => |part| try validatePythonStringBytes(part.text),
                .thinking => |text| try validatePythonStringBytes(text),
                .tool_call => |tool| {
                    try self.checkToolIndex(delta.part_index);
                    try validatePythonStringBytes(tool.input);
                    if (tool.name) |name| try validatePythonStringBytes(name);
                    if (tool.id) |id| try validatePythonStringBytes(id);
                },
                .citation => |part| {
                    if (part.text) |text| try validatePythonStringBytes(text);
                    if (part.title) |title| try validatePythonStringBytes(title);
                    if (part.url) |url| try validatePythonStringBytes(url);
                },
                .image, .audio => {
                    const media = switch (delta.data) {
                        .image => |part| part,
                        .audio => |part| part,
                        else => unreachable,
                    };
                    if (media.data) |data| try validatePythonStringBytes(data);
                    if (media.url) |url| try validatePythonStringBytes(url);
                    if (media.file_id) |file_id| try validatePythonStringBytes(file_id);
                    if (media.media_type) |media_type| try validatePythonStringBytes(media_type);
                },
                .continuation => unreachable,
            }
        }

        fn checkToolIndex(self: *const Self, part_index: ?[]const u8) Error!void {
            const key = part_index orelse "";
            for (self.tools[0..self.tool_count]) |*entry| {
                if (std.mem.eql(u8, entry.key(), key)) return;
            }
            if (key.len > max_tool_index_bytes) return error.StreamToolIndexTooLong;
            if (self.tool_count == max_tools) return error.TooManyStreamTools;
        }

        fn toolIndex(self: *Self, part_index: ?[]const u8) !usize {
            const key = part_index orelse "";
            for (self.tools[0..self.tool_count], 0..) |*entry, index| {
                if (std.mem.eql(u8, entry.key(), key)) return index;
            }
            if (key.len > max_tool_index_bytes) return error.StreamToolIndexTooLong;
            if (self.tool_count == max_tools) return error.TooManyStreamTools;
            const index = self.tool_count;
            self.tools[index].len = key.len;
            @memcpy(self.tools[index].bytes[0..key.len], key);
            self.tool_count += 1;
            return index;
        }
    };
}

fn writePrediction(scratch: std.mem.Allocator, writer: *std.Io.Writer, comptime Result: type, prediction: *const Result) (std.mem.Allocator.Error || std.Io.Writer.Error)!void {
    const Fields = Result.Fields;
    const record = if (Fields == runtime.ObjectMap)
        prediction.fields().*
    else
        try value.toRecord(scratch, Fields, prediction.fields().*);
    try writer.writeAll("data: {\"prediction\":");
    try std.json.Stringify.value(runtime.Value{ .object = record }, .{}, writer);
    try writer.writeAll("}\n\n");
}

const JsonEscapedWriter = struct {
    sink: *std.Io.Writer,
    writer: std.Io.Writer = .{ .vtable = &.{ .drain = drain }, .buffer = &.{} },

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *JsonEscapedWriter = @fieldParentPtr("writer", w);
        std.debug.assert(w.end == 0);
        std.debug.assert(data.len > 0);
        var written: usize = 0;
        for (data[0 .. data.len - 1]) |bytes| {
            try writeJsonEscaped(self.sink, bytes);
            written += bytes.len;
        }
        const last = data[data.len - 1];
        for (0..splat) |_| try writeJsonEscaped(self.sink, last);
        written += last.len * splat;
        return written;
    }
};

fn writeJsonEscaped(writer: *std.Io.Writer, text: []const u8) std.Io.Writer.Error!void {
    for (text) |byte| {
        switch (byte) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0x08 => try writer.writeAll("\\b"),
            0x0c => try writer.writeAll("\\f"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try writer.print("\\u{x:0>4}", .{byte}),
            else => try writer.writeByte(byte),
        }
    }
}

fn writeOptionalPythonString(scratch: std.mem.Allocator, writer: *std.Io.Writer, text: ?[]const u8) !void {
    _ = scratch;
    if (text) |bytes| try writePythonString(writer, bytes) else try writer.writeAll("null");
}

fn validatePythonStringBytes(text: []const u8) Error!void {
    var index: usize = 0;
    while (index < text.len) {
        const byte = text[index];
        if (byte < 0x80) {
            index += 1;
            continue;
        }
        if (byte == 0xed and index + 2 < text.len) {
            const high = text[index + 1];
            const low = text[index + 2];
            if (high >= 0xa0 and high <= 0xbf and low >= 0x80 and low <= 0xbf) {
                index += 3;
                continue;
            }
        }
        const len = std.unicode.utf8ByteSequenceLength(byte) catch return error.InvalidUtf8;
        if (index + len > text.len) return error.InvalidUtf8;
        _ = std.unicode.utf8Decode(text[index .. index + len]) catch return error.InvalidUtf8;
        index += len;
    }
}

fn writePythonString(writer: *std.Io.Writer, text: []const u8) !void {
    try writer.writeByte('"');
    var index: usize = 0;
    while (index < text.len) {
        const byte = text[index];
        switch (byte) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0x08 => try writer.writeAll("\\b"),
            0x0c => try writer.writeAll("\\f"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try writer.print("\\u{x:0>4}", .{byte}),
            0x20...0x21, 0x23...0x5b, 0x5d...0x7e => try writer.writeByte(byte),
            else => {
                // Python strings may contain a lone surrogate after JSON
                // decoding. The byte form that reaches this serializer is
                // WTF-8/CESU-8 (`ED A0..BF 80..BF`), so preserve Python's
                // ensure_ascii output instead of rejecting the stream.
                if (byte == 0xed and index + 2 < text.len) {
                    const high = text[index + 1];
                    const low = text[index + 2];
                    if (high >= 0xa0 and high <= 0xbf and low >= 0x80 and low <= 0xbf) {
                        const point: u21 = 0xd000 + (@as(u21, high & 0x3f) << 6) + (low & 0x3f);
                        try writer.print("\\u{x:0>4}", .{point});
                        index += 2;
                        index += 1;
                        continue;
                    }
                }
                const len = std.unicode.utf8ByteSequenceLength(byte) catch return error.InvalidUtf8;
                if (index + len > text.len) return error.InvalidUtf8;
                const point = std.unicode.utf8Decode(text[index .. index + len]) catch return error.InvalidUtf8;
                if (point <= 0xffff) {
                    try writer.print("\\u{x:0>4}", .{point});
                } else {
                    const adjusted = point - 0x10000;
                    try writer.print("\\u{x:0>4}\\u{x:0>4}", .{ 0xd800 + (adjusted >> 10), 0xdc00 + (adjusted & 0x3ff) });
                }
                index += len - 1;
            },
        }
        index += 1;
    }
    try writer.writeByte('"');
}

test "streaming response matches DSPy nested chunk and prediction SSE bytes" {
    const Probe = struct {
        pub const Input = void;
        pub const Output = struct { answer: []const u8 };
        pub fn forward(_: *const @This(), _: predict.Context, _: Input) !Output {
            return .{ .answer = "yes" };
        }
    };
    var memory: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var serializer: Serializer(Probe, 32, 64, 256, 256) = .{};
    var out: std.Io.Writer.Allocating = .init(arena);
    const writer = &out.writer;

    try std.testing.expectEqual(false, try serializer.writeEvent(arena, writer, .{ .raw = .{ .start = .{
        .id = "id1",
        .model = "mock/x",
        .adaptations = &.{},
        .predictor_id = 123,
    } } }));
    try std.testing.expectEqual(true, try serializer.writeEvent(arena, writer, .{ .raw = .{ .delta = .{
        .part_index = "0",
        .data = .{ .text = .{ .text = "he\n雪" } },
        .predictor_id = 123,
    } } }));
    try std.testing.expectEqual(true, try serializer.writeEvent(arena, writer, .{ .raw = .{ .end = .{
        .finish_reason = .stop,
        .usage = null,
        .provider_data = null,
        .predictor_id = 123,
    } } }));
    const final = try prediction_mod.Prediction(Probe.Output).init(arena, .{ .answer = "yes" });
    try std.testing.expectEqual(true, try serializer.writeEvent(arena, writer, .{ .prediction = &final }));
    try Serializer(Probe, 32, 64, 256, 256).writeDone(writer);

    try std.testing.expectEqualStrings(
        "data: {\"chunk\":\"{\\\"id\\\": \\\"id1\\\", \\\"model\\\": \\\"mock/x\\\", \\\"predict_id\\\": 123, \\\"choices\\\": [{\\\"index\\\": 0, \\\"delta\\\": {\\\"content\\\": \\\"he\\\\n\\\\u96ea\\\"}, \\\"finish_reason\\\": null}]}\"}\n\n" ++
            "data: {\"chunk\":\"{\\\"id\\\": \\\"id1\\\", \\\"model\\\": \\\"mock/x\\\", \\\"predict_id\\\": 123, \\\"choices\\\": [{\\\"index\\\": 0, \\\"delta\\\": {\\\"content\\\": null}, \\\"finish_reason\\\": \\\"stop\\\"}]}\"}\n\n" ++
            "data: {\"prediction\":{\"answer\":\"yes\"}}\n\n" ++
            "data: [DONE]\n\n",
        out.written(),
    );
}

test "rejected chunks do not leave partial SSE frames" {
    const Probe = struct {
        pub const Input = void;
        pub const Output = struct { answer: []const u8 };
        pub fn forward(_: *const @This(), _: predict.Context, _: Input) !Output {
            return .{ .answer = "yes" };
        }
    };
    var memory: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var serializer: Serializer(Probe, 1, 64, 256, 256) = .{};
    var out: std.Io.Writer.Allocating = .init(arena);
    const writer = &out.writer;

    try std.testing.expectEqual(false, try serializer.writeEvent(arena, writer, .{ .raw = .{ .start = .{
        .id = "id1",
        .model = "mock/x",
        .adaptations = &.{},
    } } }));
    try std.testing.expectEqual(true, try serializer.writeEvent(arena, writer, .{ .raw = .{ .delta = .{
        .part_index = "first-tool",
        .data = .{ .tool_call = .{ .input = "{}", .id = "call1", .name = "lookup" } },
    } } }));
    const complete_len = out.written().len;

    try std.testing.expectError(error.TooManyStreamTools, serializer.writeEvent(arena, writer, .{ .raw = .{ .delta = .{
        .part_index = "second-tool",
        .data = .{ .tool_call = .{ .input = "{}", .id = "call2", .name = "lookup" } },
    } } }));
    try std.testing.expectEqual(complete_len, out.written().len);

    try std.testing.expectError(error.InvalidUtf8, serializer.writeEvent(arena, writer, .{ .raw = .{ .delta = .{
        .part_index = null,
        .data = .{ .text = .{ .text = "\xff" } },
    } } }));
    try std.testing.expectEqual(complete_len, out.written().len);
}

test "serializer owns stream metadata, resets tool indices, and does not retain scratch" {
    const Probe = struct {
        pub const Input = void;
        pub const Output = struct { answer: []const u8 };
        pub fn forward(_: *const @This(), _: predict.Context, _: Input) !Output {
            return .{ .answer = "yes" };
        }
    };
    var memory: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var serializer: Serializer(Probe, 32, 64, 256, 256) = .{};
    var out: std.Io.Writer.Allocating = .init(arena);
    const writer = &out.writer;

    var id_bytes = "id-live".*;
    var model_bytes = "model-live".*;
    try std.testing.expectEqual(false, try serializer.writeEvent(arena, writer, .{ .raw = .{ .start = .{
        .id = &id_bytes,
        .model = &model_bytes,
        .adaptations = &.{},
    } } }));
    @memset(&id_bytes, 'x');
    @memset(&model_bytes, 'x');
    try std.testing.expectEqual(true, try serializer.writeEvent(arena, writer, .{ .raw = .{ .delta = .{
        .part_index = "first-tool",
        .data = .{ .tool_call = .{ .input = "{}", .id = "call1", .name = "lookup" } },
    } } }));
    const tool_index_zero = [_]u8{ 't', 'o', 'o', 'l', '_', 'c', 'a', 'l', 'l', 's', '\\', '"', ':', ' ', '[', '{', '\\', '"', 'i', 'n', 'd', 'e', 'x', '\\', '"', ':', ' ', '0' };
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "id-live") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "model-live") != null);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, out.written(), &tool_index_zero));

    try std.testing.expectEqual(false, try serializer.writeEvent(arena, writer, .{ .raw = .{ .start = .{
        .id = null,
        .model = "second-model",
        .adaptations = &.{},
    } } }));
    try std.testing.expectEqual(true, try serializer.writeEvent(arena, writer, .{ .raw = .{ .delta = .{
        .part_index = "second-tool",
        .data = .{ .tool_call = .{ .input = "{}", .id = "call2", .name = "lookup" } },
    } } }));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, out.written(), &tool_index_zero));

    var tiny_backing: [1]u8 = undefined;
    var tiny_fixed: std.heap.FixedBufferAllocator = .init(&tiny_backing);
    var discard_buffer: [0]u8 = .{};
    var discarding: std.Io.Writer.Discarding = .init(&discard_buffer);
    for (0..100) |_| {
        try std.testing.expectEqual(true, try serializer.writeEvent(tiny_fixed.allocator(), &discarding.writer, .{ .raw = .{ .delta = .{
            .part_index = null,
            .data = .{ .text = .{ .text = "streamed without scratch retention" } },
        } } }));
    }
}

test "python string escaping covers DEL and lone surrogate bytes" {
    var memory: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer memory.deinit();
    var out: std.Io.Writer.Allocating = .init(memory.allocator());
    try writePythonString(&out.writer, "\x7f\xed\xa0\x80");
    try std.testing.expectEqualStrings("\"\\u007f\\ud800\"", out.written());
}
