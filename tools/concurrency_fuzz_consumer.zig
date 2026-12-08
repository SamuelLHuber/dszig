//! Native consumer for tools/dspy_reference/concurrency_fuzz.py. It executes
//! deterministic arithmetic evaluation through the real bounded concurrent
//! evaluator and writes input-order rows for the Python comparator.
const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;
const Value = dszig.Value;
const Record = dszig.value.Record;

const max_attempts = 12;
const input_keys = [_][]const u8{ "value", "program_fail", "correct" };

var workspace_buffer: [1024 * 1024]u8 = undefined;
var scratch_buffers: [max_attempts][16 * 1024]u8 = undefined;
var thread_lock: std.atomic.Value(bool) = .init(false);
var thread_ids: [max_attempts]usize = undefined;
var thread_count: usize = 0;

fn noteThread() void {
    const id = std.Thread.getCurrentId();
    while (thread_lock.swap(true, .acquire)) std.atomic.spinLoopHint();
    defer thread_lock.store(false, .release);
    for (thread_ids[0..thread_count]) |seen| if (seen == id) return;
    if (thread_count < thread_ids.len) {
        thread_ids[thread_count] = id;
        thread_count += 1;
    }
}

fn field(row: Value, name: []const u8) !Value {
    if (row != .object) return error.InvalidReceipt;
    return row.object.get(name) orelse error.InvalidReceipt;
}

fn text(row: Value, name: []const u8) ![]const u8 {
    const item = try field(row, name);
    if (item != .string) return error.InvalidReceipt;
    return item.string;
}

fn boolField(row: Value, name: []const u8) !bool {
    const item = try field(row, name);
    if (item != .bool) return error.InvalidReceipt;
    return item.bool;
}

fn signedField(row: Value, name: []const u8) !i128 {
    const item = try field(row, name);
    if (item != .integer) return error.InvalidReceipt;
    return item.integer;
}

fn floatField(row: Value, name: []const u8) !f64 {
    const item = try field(row, name);
    return switch (item) {
        .integer => |value| @floatFromInt(value),
        .float => |value| value,
        else => error.InvalidReceipt,
    };
}

fn outcomeRow(arena: Allocator, id: []const u8, worker_count: usize, outcome: union(enum) { value: Value, failure: []const u8 }) !Value {
    var result: Record = .empty;
    try result.ensureTotalCapacity(arena, 2);
    switch (outcome) {
        .value => |value| {
            result.putAssumeCapacity("ok", .{ .bool = true });
            result.putAssumeCapacity("value", value);
        },
        .failure => |name| {
            result.putAssumeCapacity("ok", .{ .bool = false });
            result.putAssumeCapacity("error", .{ .string = name });
        },
    }
    var row: Record = .empty;
    try row.ensureTotalCapacity(arena, 3);
    row.putAssumeCapacity("id", .{ .string = id });
    row.putAssumeCapacity("outcome", .{ .object = result });
    row.putAssumeCapacity("worker_count", .{ .integer = @intCast(worker_count) });
    return .{ .object = row };
}

const Program = struct {
    pub const Input = struct { value: i64, program_fail: bool, correct: bool };
    pub const Output = struct { answer: i64 };

    pub fn forward(_: *const Program, _: dszig.Context, input: Input) !Output {
        noteThread();
        for (0..200) |_| std.Thread.yield() catch break;
        if (input.program_fail) return error.LMFailure;
        return .{ .answer = 2 * input.value + @as(i64, @intFromBool(!input.correct)) };
    }

    fn metric(
        _: Allocator,
        example: *const dszig.Example,
        prediction: ?*const dszig.optimize.RecordPrediction,
        trace: ?*const dszig.Trace,
    ) dszig.value.ParseError!f64 {
        std.debug.assert(trace == null);
        if (example.record.get("metric_fail").?.bool) return error.ParseValue;
        const output = prediction orelse return error.ParseValue;
        const answer = output.get("answer") orelse return error.ParseValue;
        if (answer != .integer) return error.ParseValue;
        const expected = 2 * example.record.get("value").?.integer;
        return @floatFromInt(@intFromBool(answer.integer == expected));
    }
};

fn examples(arena: Allocator, case: Value) ![]dszig.Example {
    const rows = try field(case, "rows");
    if (rows != .array) return error.InvalidReceipt;
    const out = try arena.alloc(dszig.Example, rows.array.items.len);
    for (out, rows.array.items) |*example, row| {
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 4);
        record.putAssumeCapacity("value", .{ .integer = @intCast(try signedField(row, "value")) });
        record.putAssumeCapacity("program_fail", .{ .bool = try boolField(row, "program_fail") });
        record.putAssumeCapacity("metric_fail", .{ .bool = try boolField(row, "metric_fail") });
        record.putAssumeCapacity("correct", .{ .bool = try boolField(row, "correct") });
        example.* = .{ .record = record, .input_keys = &input_keys };
    }
    return out;
}

fn runWorkers(comptime workers: u16, init: std.process.Init, workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    const limits: dszig.parallel.Limits = .{ .workers = workers, .tasks = max_attempts, .attempts = max_attempts, .failures = max_attempts };
    const devset = try examples(arena, case);
    const Evaluator = dszig.parallel.Evaluator(Program, limits);
    const evaluator = try arena.create(Evaluator);
    var backing: [limits.attempts][]u8 = undefined;
    for (&backing, &scratch_buffers) |*slot, *buffer| slot.* = buffer;
    try evaluator.init(init.io, .{}, &backing);
    defer evaluator.deinit();
    evaluator.failure_score = try floatField(case, "failure_score");
    var models: [limits.attempts]dszig.lm.ScriptedLM = @splat(.{ .responses = &.{} });
    var contexts: [limits.attempts]dszig.Context = undefined;
    for (&contexts, &models) |*context, *model| {
        context.* = .{ .workspace = workspace, .arena = undefined, .lm = model.lm() };
    }
    const program: Program = .{};
    thread_count = 0;
    if (evaluator.evaluateDetailed(arena, &contexts, &program, devset, Program.metric, .{
        .max_errors = @intCast(try signedField(case, "max_errors")),
        .straggler_timeout_ns = 0,
    })) |result| {
        var rows: dszig.Array = .init(arena);
        try rows.ensureTotalCapacity(result.rows.len);
        for (result.rows) |evaluated| {
            var row: Record = .empty;
            try row.ensureTotalCapacity(arena, 2);
            if (evaluated.prediction) |prediction| {
                row.putAssumeCapacity("answer", prediction.get("answer") orelse .null);
            } else {
                row.putAssumeCapacity("answer", .null);
            }
            row.putAssumeCapacity("score", .{ .float = evaluated.score });
            rows.appendAssumeCapacity(.{ .object = row });
        }
        var value_record: Record = .empty;
        try value_record.ensureTotalCapacity(arena, 2);
        value_record.putAssumeCapacity("score", .{ .float = result.summary.score });
        value_record.putAssumeCapacity("rows", .{ .array = rows });
        return outcomeRow(arena, id, thread_count, .{ .value = .{ .object = value_record } });
    } else |err| {
        return outcomeRow(arena, id, thread_count, .{ .failure = @errorName(err) });
    }
}

fn runCase(init: std.process.Init, workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    return switch (try signedField(case, "num_threads")) {
        1 => runWorkers(1, init, workspace, arena, case, id),
        2 => runWorkers(2, init, workspace, arena, case, id),
        4 => runWorkers(4, init, workspace, arena, case, id),
        else => error.InvalidReceipt,
    };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 3) {
        std.log.err("usage: concurrency_fuzz_consumer <concurrency-fuzz.json> <native-out.json>", .{});
        return error.InvalidArguments;
    }
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(32 * 1024 * 1024));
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
    output.putAssumeCapacity("format", .{ .string = "dszig-concurrency-fuzz-native-v1" });
    output.putAssumeCapacity("count", .{ .integer = @intCast(rows.items.len) });
    output.putAssumeCapacity("rows", .{ .array = rows });
    var rendered: std.Io.Writer.Allocating = .init(arena);
    try dszig.pyjson.writeJson(&rendered.writer, .{ .object = output }, .compact);
    try rendered.writer.writeByte('\n');
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[2], .data = rendered.written() });
}
