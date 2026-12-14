const std = @import("std");
const dszig = @import("dszig");
const lm = dszig.lm;
const Value = dszig.Value;

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { reasoning: []const u8, answer: []const u8 };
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
    chunks: []const []const u8,
    full: []const u8,

    fn complete(ptr: *anyopaque, arena: std.mem.Allocator, request: lm.Request) lm.Error![]const lm.Completion {
        _ = request;
        const self: *StreamModel = @ptrCast(@alignCast(ptr));
        const completions = try arena.alloc(lm.Completion, 1);
        completions[0] = .{ .text = self.full };
        return completions;
    }

    fn completeStream(ptr: *anyopaque, arena: std.mem.Allocator, request: lm.Request, sink: lm.OpenAI.StreamSink) lm.Error!lm.Completion {
        _ = arena;
        _ = request;
        const self: *StreamModel = @ptrCast(@alignCast(ptr));
        if (sink.on_event(sink.context, .{ .start = .{
            .id = null,
            .model = "mock/streamify",
            .adaptations = &.{},
        } }) == .stop) return error.LMFailure;
        for (self.chunks) |chunk| {
            if (sink.on_event(sink.context, .{ .delta = .{
                .part_index = "0",
                .data = .{ .text = .{ .text = chunk } },
            } }) == .stop) return error.LMFailure;
        }
        if (sink.on_event(sink.context, .{ .end = .{
            .finish_reason = .stop,
            .usage = null,
            .provider_data = null,
        } }) == .stop) return error.LMFailure;
        return .{ .text = self.full };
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

const Event = struct {
    predictor_name: ?[]const u8,
    field_name: []const u8,
    text: []const u8,
    is_last_chunk: bool,
};

const Collector = struct {
    arena: std.mem.Allocator,
    events: std.ArrayList(Event) = .empty,

    fn receive(ptr: *anyopaque, fragment: dszig.stream.Fragment) lm.OpenAI.StreamSink.Action {
        const self: *Collector = @ptrCast(@alignCast(ptr));
        const predictor_name = if (fragment.predictor_name) |name|
            self.arena.dupe(u8, name) catch return .stop
        else
            null;
        const field_name = self.arena.dupe(u8, fragment.field_name) catch return .stop;
        const text = self.arena.dupe(u8, fragment.text) catch return .stop;
        self.events.append(self.arena, .{
            .predictor_name = predictor_name,
            .field_name = field_name,
            .text = text,
            .is_last_chunk = fragment.is_last_chunk,
        }) catch return .stop;
        return .proceed;
    }
};

fn compareEvent(name: []const u8, index: usize, expected: Value, actual: Event) !void {
    const want_predictor = (try reqField(expected, "predict_name")).string;
    const want_field = (try reqField(expected, "field")).string;
    const want_text = (try reqField(expected, "text")).string;
    const want_last = (try reqField(expected, "is_last")).bool;
    const got_predictor = actual.predictor_name orelse {
        std.debug.print("streamify case {s} event {d}: missing predictor name\n", .{ name, index });
        return error.OracleMismatch;
    };
    if (!std.mem.eql(u8, want_predictor, got_predictor) or
        !std.mem.eql(u8, want_field, actual.field_name) or
        !std.mem.eql(u8, want_text, actual.text) or
        want_last != actual.is_last_chunk)
    {
        std.debug.print(
            "streamify case {s} event {d}: expected ({s},{s},'{s}',{}) got ({s},{s},'{s}',{})\n",
            .{ name, index, want_predictor, want_field, want_text, want_last, got_predictor, actual.field_name, actual.text, actual.is_last_chunk },
        );
        return error.OracleMismatch;
    }
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(4 * 1024 * 1024));
    const root = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    const cases = (try reqField(root, "cases")).array.items;

    for (cases) |row| {
        const name = (try reqField(row, "name")).string;
        const adapter_name = (try reqField(row, "adapter")).string;
        const field = (try reqField(row, "field")).string;
        const chunk_values = (try reqField(row, "chunks")).array.items;
        const allow_reuse = (try reqField(row, "allow_reuse")).bool;
        const expected_events = (try reqField(row, "events")).array.items;

        const chunks = try arena.alloc([]const u8, chunk_values.len);
        var joined: std.Io.Writer.Allocating = .init(arena);
        for (chunk_values, chunks) |chunk, *target| {
            target.* = chunk.string;
            joined.writer.writeAll(chunk.string) catch return error.OutOfMemory;
        }
        var model: StreamModel = .{ .chunks = chunks, .full = joined.written() };
        var program: Program = .{};
        var collector: Collector = .{ .arena = arena };
        var pending: [2048]u8 = undefined;
        var output: [2048]u8 = undefined;
        var marker: [128]u8 = undefined;
        var xml_fields: [QA.output_fields_list.len]lm.XmlStreamListener.Field = undefined;
        var bindings: [1]dszig.stream.Binding = undefined;
        var session = try dszig.stream.Session.init(arena, &program, &.{.{
            .field_name = field,
            .allow_reuse = allow_reuse,
            .marker_storage = &marker,
            .pending_storage = &pending,
            .output_storage = &output,
            .xml_fields = xml_fields[0..],
        }}, &bindings, .{ .context = &collector, .on_fragment = Collector.receive });

        const adapter: dszig.Adapter = if (std.mem.eql(u8, adapter_name, "chat"))
            .chat
        else if (std.mem.eql(u8, adapter_name, "json"))
            .json
        else if (std.mem.eql(u8, adapter_name, "xml"))
            .xml
        else
            return error.InvalidOracle;
        const result = dszig.callStream(&program, .{
            .arena = arena,
            .lm = model.handle(),
            .adapter = adapter,
        }, .{ .question = "q" }, &session, true) catch |err| {
            std.debug.print("streamify case {s}: native call failed {s}\n", .{ name, @errorName(err) });
            return err;
        };
        if (!result.emit_prediction) {
            std.debug.print("streamify case {s}: native suppressed final prediction\n", .{name});
            return error.OracleMismatch;
        }
        const expected_final = try reqField(row, "final");
        if (expected_final != .object) {
            std.debug.print("streamify case {s}: DSPy emitted no final prediction\n", .{name});
            return error.OracleMismatch;
        }
        const want_reasoning = (try reqField(expected_final, "reasoning")).string;
        const want_answer = (try reqField(expected_final, "answer")).string;
        const got_final = result.prediction.fields();
        if (!std.mem.eql(u8, want_reasoning, got_final.reasoning) or !std.mem.eql(u8, want_answer, got_final.answer)) {
            std.debug.print("streamify case {s}: expected final ({s},{s}) got ({s},{s})\n", .{ name, want_reasoning, want_answer, got_final.reasoning, got_final.answer });
            return error.OracleMismatch;
        }

        if (collector.events.items.len != expected_events.len) {
            std.debug.print("streamify case {s}: expected {d} events got {d}\n", .{ name, expected_events.len, collector.events.items.len });
            for (collector.events.items) |event| std.debug.print("native event ({?s},{s},'{s}',{})\n", .{ event.predictor_name, event.field_name, event.text, event.is_last_chunk });
            return error.OracleMismatch;
        }
        for (expected_events, collector.events.items, 0..) |expected, actual, index| {
            try compareEvent(name, index, expected, actual);
        }
    }
}
