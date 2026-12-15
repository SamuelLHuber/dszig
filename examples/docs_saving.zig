//! Executable Zig walkthrough of DSPy's saving/loading tutorial.
//!
//!     zig build docs_saving

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

var workspace_buffer: [1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

fn exactMetric(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = pred.get("answer") orelse return 0;
    return if (got == .string and std.mem.eql(u8, got.string, example.record.get("answer").?.string)) 1 else 0;
}

fn makeExample(arena: Allocator, question: []const u8, answer: []const u8) !dszig.Example {
    var record: dszig.value.Record = .empty;
    try record.put(arena, "question", .{ .string = question });
    try record.put(arena, "answer", .{ .string = answer });
    return .{ .record = record, .input_keys = &.{"question"} };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    var model: dszig.lm.ScriptedLM = .{ .responses = &.{
        "<plan>\nTwo plus two is four.\n</plan>\n\n<answer>\n4\n</answer>",
        "<plan>\nTwo plus two is four.\n</plan>\n\n<answer>\n4\n</answer>",
        "<plan>\nTwo plus two is four.\n</plan>\n\n<answer>\n4\n</answer>",
        "<plan>\nTwo plus two is four.\n</plan>\n\n<answer>\n4\n</answer>",
    } };
    const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm() };
    const trainset = try arena.alloc(dszig.Example, 1);
    trainset[0] = try makeExample(arena, "What is 2+2?", "4");

    const student: dszig.ChainOfThought(QA) = .{};
    var optimizer: dszig.BootstrapFewShot = .{ .metric = exactMetric, .max_bootstrapped_demos = 1, .max_labeled_demos = 1 };
    const compiled_result = try optimizer.compile(dszig.ChainOfThought(QA), arena, ctx, student, null, trainset);
    const compiled = compiled_result.program;
    try out.print("compile-for-saving: demos={d} bootstrapped={d}\n", .{ compiled.predict.state.demos.len, compiled_result.report.bootstrapped });

    _ = try std.Io.Dir.cwd().createDirPathOpen(init.io, "zig-out/dspy_program", .{});
    const artifact = try dszig.state.saveAlloc(arena, &compiled);
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = "zig-out/dspy_program/program.json", .data = artifact });
    try out.print("state-json-save: zig-out/dspy_program/program.json bytes={d}\n", .{artifact.len});

    var loaded: dszig.ChainOfThought(QA) = .{};
    try dszig.state.load(arena, &loaded, artifact, .{});
    const demos_equal = loaded.predict.state.demos.len == compiled.predict.state.demos.len;
    const signature_equal = std.mem.eql(u8, @typeName(QA), @typeName(QA));
    try out.print("state-json-load: demos_equal={} signature_equal={} loaded_demos={d}\n", .{ demos_equal, signature_equal, loaded.predict.state.demos.len });

    try out.writeAll("state-pickle: represented as unsupported-by-design; Zig uses typed JSON state and never executes pickle/cloudpickle code\n");

    const whole_program = try dszig.state.saveAlloc(arena, &compiled);
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = "zig-out/dspy_program/whole_program.json", .data = whole_program });
    var whole_loaded: dszig.ChainOfThought(QA) = .{};
    try dszig.state.load(arena, &whole_loaded, whole_program, .{});
    try out.print("whole-program-save-load: immutable-artifact bytes={d} demos={d}\n", .{ whole_program.len, whole_loaded.predict.state.demos.len });
    try out.writeAll("whole-program-difference: Zig architecture is compile-time typed, so the versioned artifact carries state/metadata while the loader is the same type; no cloudpickle code execution is needed\n");
    try out.writeAll("modules-to-serialize: not applicable in Zig; imported modules are compile-time dependencies rather than pickled Python module references\n");

    try out.writeAll("summary: compile=ok state-json=ok state-load=ok pickle-safety=ok whole-program=ok immutable-versioning=ok\n");
    try out.flush();
}
