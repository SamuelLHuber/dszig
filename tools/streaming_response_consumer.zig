const std = @import("std");
const dszig = @import("dszig");
const lm = dszig.lm;
const Value = dszig.Value;

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

fn optionalString(obj: Value, key: []const u8) !?[]const u8 {
    const item = obj.object.get(key) orelse return null;
    return switch (item) {
        .null => null,
        .string => |text| text,
        else => error.InvalidOracle,
    };
}

const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const Program = struct {
    qa: dszig.Predict(QA) = .{},
    compiled: bool = false,

    pub const Input = QA.Input;
    pub const Output = QA.Output;

    pub fn forward(self: *const Program, ctx: dszig.Context, input: Input) anyerror!Output {
        return self.qa.forward(ctx, input);
    }
};

const StreamModel = struct {
    events: []const Value,

    fn complete(ptr: *anyopaque, arena: std.mem.Allocator, request: lm.Request) lm.Error![]const lm.Completion {
        _ = request;
        const self: *StreamModel = @ptrCast(@alignCast(ptr));
        const completions = try arena.alloc(lm.Completion, 1);
        completions[0] = .{ .text = fullText(self.events) };
        return completions;
    }

    fn completeStream(ptr: *anyopaque, arena: std.mem.Allocator, request: lm.Request, sink: lm.OpenAI.StreamSink) lm.Error!lm.Completion {
        _ = arena;
        _ = request;
        const self: *StreamModel = @ptrCast(@alignCast(ptr));
        if (sink.on_event(sink.context, .{ .start = .{
            .id = "id1",
            .model = "mock/streaming-response",
            .adaptations = &.{},
        } }) == .stop) return error.LMFailure;
        for (self.events) |event| {
            const kind = (event.object.get("type") orelse return error.LMFailure).string;
            if (std.mem.eql(u8, kind, "full_text")) continue;
            const data: lm.OpenAI.StreamDeltaData = blk: {
                if (std.mem.eql(u8, kind, "text")) break :blk .{ .text = .{ .text = event.object.get("text").?.string } };
                if (std.mem.eql(u8, kind, "thinking")) break :blk .{ .thinking = event.object.get("text").?.string };
                if (std.mem.eql(u8, kind, "tool_call")) break :blk .{ .tool_call = .{
                    .input = event.object.get("input").?.string,
                    .id = optionalString(event, "id") catch return error.LMFailure,
                    .name = optionalString(event, "name") catch return error.LMFailure,
                } };
                if (std.mem.eql(u8, kind, "citation")) break :blk .{ .citation = .{
                    .text = optionalString(event, "text") catch return error.LMFailure,
                    .title = optionalString(event, "title") catch return error.LMFailure,
                    .url = optionalString(event, "url") catch return error.LMFailure,
                } };
                if (std.mem.eql(u8, kind, "image") or std.mem.eql(u8, kind, "audio")) {
                    const media: lm.OpenAI.StreamMedia = .{
                        .data = optionalString(event, "data") catch return error.LMFailure,
                        .url = optionalString(event, "url") catch return error.LMFailure,
                        .file_id = optionalString(event, "file_id") catch return error.LMFailure,
                        .media_type = optionalString(event, "media_type") catch return error.LMFailure,
                    };
                    break :blk if (std.mem.eql(u8, kind, "image")) .{ .image = media } else .{ .audio = media };
                }
                return error.LMFailure;
            };
            if (sink.on_event(sink.context, .{ .delta = .{
                .part_index = event.object.get("part_index").?.string,
                .data = data,
            } }) == .stop) return error.LMFailure;
        }
        if (sink.on_event(sink.context, .{ .end = .{
            .finish_reason = .stop,
            .usage = null,
            .provider_data = null,
        } }) == .stop) return error.LMFailure;
        return .{ .text = fullText(self.events) };
    }

    fn fullText(events: []const Value) []const u8 {
        for (events) |event| {
            const kind = event.object.get("type").?.string;
            if (std.mem.eql(u8, kind, "full_text")) return event.object.get("text").?.string;
        }
        return "";
    }

    fn handle(self: *StreamModel) lm.LM {
        return .{
            .ptr = self,
            .vtable = &.{
                .complete = complete,
                .complete_stream = completeStream,
            },
        };
    }
};

fn writeJsonString(writer: *std.Io.Writer, text: []const u8) !void {
    try std.json.Stringify.value(text, .{}, writer);
}

pub fn main(init: std.process.Init) !void {
    var consumer_arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer consumer_arena_state.deinit();
    const consumer_arena = consumer_arena_state.allocator();

    const args = try init.minimal.args.toSlice(consumer_arena);
    if (args.len != 2 and args.len != 3) return error.InvalidArguments;
    const negative = args.len == 3 and std.mem.eql(u8, args[2], "--negative");

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], consumer_arena, .limited(4 * 1024 * 1024));
    const root = try std.json.parseFromSliceLeaky(Value, consumer_arena, bytes, .{});
    const cases = (try reqField(root, "cases")).array.items;

    var json: std.Io.Writer.Allocating = .init(consumer_arena);
    const out = &json.writer;
    try out.writeAll("{\"cases\":[");
    for (cases, 0..) |row, case_index| {
        const name = (try reqField(row, "name")).string;
        const event_values = (try reqField(row, "events")).array.items;
        var model: StreamModel = .{ .events = event_values };
        var program: Program = .{};

        var producer_arena_state: std.heap.ArenaAllocator = .init(init.gpa);
        defer producer_arena_state.deinit();
        const producer_arena = producer_arena_state.allocator();

        var source: dszig.AsyncProgram(Program) = .{};
        try source.start(init.io, &program, .{
            .arena = producer_arena,
            .lm = model.handle(),
            .adapter = .chat,
        }, .{ .question = "q" }, .{});

        var serializer: dszig.streaming_response.Serializer(Program, 32, 64, 256, 256) = .{};
        var sse: std.Io.Writer.Allocating = .init(consumer_arena);
        var final_answer: ?[]const u8 = null;
        while (true) {
            const maybe_event = source.next() catch |err| {
                std.debug.print("streaming-response case {s}: native stream failed {s}\n", .{ name, @errorName(err) });
                return err;
            };
            const event = maybe_event orelse break;
            const wrote = serializer.writeEvent(consumer_arena, &sse.writer, event) catch |err| {
                std.debug.print("streaming-response case {s}: serialization failed {s}\n", .{ name, @errorName(err) });
                return err;
            };
            if (wrote and event == .prediction) final_answer = event.prediction.fields().answer;
        }
        try dszig.streaming_response.Serializer(Program, 32, 64, 256, 256).writeDone(&sse.writer);
        var emitted = sse.written();
        if (negative and emitted.len > 16) emitted[14] = if (emitted[14] == 'x') 'y' else 'x';

        if (case_index != 0) try out.writeAll(",");
        try out.writeAll("{\"name\":");
        try writeJsonString(out, name);
        try out.writeAll(",\"sse\":");
        try writeJsonString(out, emitted);
        try out.writeAll(",\"final_answer\":");
        if (final_answer) |answer| try writeJsonString(out, answer) else try out.writeAll("null");
        try out.writeAll("}");
    }
    try out.writeAll("]}\n");

    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    try stdout.interface.writeAll(json.written());
    try stdout.interface.flush();
}
