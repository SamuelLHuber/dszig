//! Shared scaffolding for the docs parity examples: workspace, stdout, and
//! small dataset helpers. Each example is its own binary, so the globals here
//! are per-process.

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;
pub var workspace: dszig.Workspace = .init(&workspace_buffer);

var stdout_buffer: [8192]u8 = undefined;
var stdout_writer: std.Io.File.Writer = undefined;
pub var out: *std.Io.Writer = undefined;

pub fn setupOut(io: std.Io) void {
    stdout_writer = std.Io.File.stdout().writer(io, &stdout_buffer);
    out = &stdout_writer.interface;
}

/// Plain question/answer signature shared by examples where the signature
/// itself is scaffolding rather than the documented content.
pub const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

pub fn example2(comptime key1: []const u8, comptime key2: []const u8, arena: Allocator, value1: []const u8, value2: []const u8) !dszig.Example {
    var record: dszig.value.Record = .empty;
    try record.put(arena, key1, .{ .string = value1 });
    try record.put(arena, key2, .{ .string = value2 });
    return .{ .record = record, .input_keys = &.{key1} };
}

pub fn skyExample(arena: Allocator) !dszig.Example {
    return example2("question", "answer", arena, "What is the color of the sky?", "Blue");
}

pub fn skyTrainset(arena: Allocator) ![]dszig.Example {
    const trainset = try arena.alloc(dszig.Example, 1);
    trainset[0] = try skyExample(arena);
    return trainset;
}

/// Substring exactish match on the `answer` field, the shared scaffolding
/// metric for examples whose focus is not the metric itself.
pub fn answerMetric(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = (pred.get("answer") orelse return 0).string;
    return if (std.mem.indexOf(u8, got, example.record.get("answer").?.string) != null) 1 else 0;
}

pub const ChunkedResponse = struct { chunks: []const []const u8, full: []const u8 };

/// Scripted streaming LM for docs examples: emits fixed chunks as
/// start/delta/end stream events. `pick` selects the response per call;
/// when null the `fixed` response is always used.
pub fn ChunkedStreamModel(comptime id: []const u8) type {
    return struct {
        context: ?*anyopaque = null,
        pick: ?*const fn (context: ?*anyopaque, index: usize, request: dszig.lm.Request) ChunkedResponse = null,
        fixed: ChunkedResponse = .{ .chunks = &.{}, .full = "" },
        index: usize = 0,

        const Self = @This();

        fn response(self: *Self, request: dszig.lm.Request) ChunkedResponse {
            const current = if (self.pick) |pick| pick(self.context, self.index, request) else self.fixed;
            self.index += 1;
            return current;
        }

        fn complete(ptr: *anyopaque, arena: Allocator, request: dszig.lm.Request) dszig.lm.Error![]const dszig.lm.Completion {
            const self: *Self = @ptrCast(@alignCast(ptr));
            const current = self.response(request);
            const completions = try arena.alloc(dszig.lm.Completion, 1);
            completions[0] = .{ .text = current.full };
            return completions;
        }

        fn completeStream(ptr: *anyopaque, _: Allocator, request: dszig.lm.Request, sink: dszig.lm.OpenAI.StreamSink) dszig.lm.Error!dszig.lm.Completion {
            const self: *Self = @ptrCast(@alignCast(ptr));
            const current = self.response(request);
            if (sink.on_event(sink.context, .{ .start = .{ .id = id, .model = "mock/" ++ id, .adaptations = &.{} } }) == .stop) return error.LMFailure;
            for (current.chunks) |chunk| {
                if (sink.on_event(sink.context, .{ .delta = .{ .part_index = "0", .data = .{ .text = .{ .text = chunk } } } }) == .stop) return error.LMFailure;
            }
            if (sink.on_event(sink.context, .{ .end = .{ .finish_reason = .stop, .usage = null, .provider_data = null } }) == .stop) return error.LMFailure;
            return .{ .text = current.full };
        }

        pub fn handle(self: *Self) dszig.lm.LM {
            return .{ .ptr = self, .vtable = &.{ .complete = complete, .complete_stream = completeStream } };
        }
    };
}
