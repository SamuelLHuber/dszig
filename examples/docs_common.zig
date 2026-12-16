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
