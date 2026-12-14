//! Native consumer for auto_evaluation_oracle.py. Executes DSPy-generated
//! scripted judge completions through the public metric modules and compares
//! exact outcome, consumption and prompt fingerprints.
const std = @import("std");
const dszig = @import("dszig");
const auto = dszig.auto_evaluation;
const Allocator = std.mem.Allocator;
const Value = dszig.Value;
const Record = dszig.value.Record;

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

fn textField(obj: Value, key: []const u8) ![]const u8 {
    const item = try reqField(obj, key);
    if (item != .string) return error.InvalidOracle;
    return item.string;
}

fn boolField(obj: Value, key: []const u8) !bool {
    const item = try reqField(obj, key);
    if (item != .bool) return error.InvalidOracle;
    return item.bool;
}

fn floatField(obj: Value, key: []const u8) !f64 {
    const item = try reqField(obj, key);
    return switch (item) {
        .integer => |x| @floatFromInt(x),
        .float => |x| x,
        else => error.InvalidOracle,
    };
}

fn hashPart(hasher: *std.crypto.hash.sha2.Sha256, part: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, part.len, .big);
    hasher.update(&len);
    hasher.update(part);
}

fn requestFingerprint(arena: Allocator, messages: []const dszig.adapter.Message) ![]const u8 {
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    for (messages) |message| {
        hashPart(&hasher, "role");
        hashPart(&hasher, message.role.name());
        hashPart(&hasher, "content");
        switch (message.content) {
            .text => |content| hashPart(&hasher, content),
            .parts => return error.InvalidOracle,
        }
        if (message.tool_call_id) |id| {
            hashPart(&hasher, "tool_call_id");
            hashPart(&hasher, id);
        }
        if (message.tool_calls.len != 0) return error.InvalidOracle;
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.allocPrint(arena, "{s}", .{std.fmt.bytesToHex(digest, .lower)});
}

fn completions(arena: Allocator, case: Value) ![]const []const u8 {
    const item = try reqField(case, "completions");
    if (item != .array) return error.InvalidOracle;
    const rows = try arena.alloc([]const u8, item.array.items.len);
    for (rows, item.array.items) |*out, completion| {
        if (completion != .string) return error.InvalidOracle;
        out.* = completion.string;
    }
    return rows;
}

fn makeExample(arena: Allocator, case: Value) !dszig.Example {
    var record: Record = .empty;
    try record.ensureTotalCapacity(arena, 2);
    record.putAssumeCapacity("question", .{ .string = try textField(case, "question") });
    record.putAssumeCapacity("response", .{ .string = try textField(case, "truth") });
    return .{ .record = record, .input_keys = &.{"question"} };
}

fn makePrediction(arena: Allocator, case: Value) !Record {
    var record: Record = .empty;
    const context_value = try reqField(case, "context");
    try record.ensureTotalCapacity(arena, if (context_value == .null) 1 else 2);
    record.putAssumeCapacity("response", .{ .string = try textField(case, "response") });
    if (context_value != .null) record.putAssumeCapacity("context", context_value);
    return record;
}

fn equalFloat(a: f64, b: f64) bool {
    return a == b or (std.math.isNan(a) and std.math.isNan(b));
}

const Result = union(enum) { score: auto.Score, failure: anyerror };

fn errorName(err: anyerror) []const u8 {
    return switch (err) {
        error.AdapterParse => "adapter_parse",
        else => "other_native_error",
    };
}

fn compareScore(expected: Value, actual: Result) !void {
    const kind = try textField(expected, "type");
    if (std.mem.eql(u8, kind, "error")) {
        if (actual != .failure or !std.mem.eql(u8, try textField(expected, "value"), errorName(actual.failure))) return error.OracleMismatch;
        return;
    }
    if (actual != .score) return error.OracleMismatch;
    const score = actual.score;
    if (std.mem.eql(u8, kind, "score")) {
        if (score != .score or !equalFloat(try floatField(expected, "value"), score.score)) return error.OracleMismatch;
    } else if (std.mem.eql(u8, kind, "pass")) {
        if (score != .pass or (try boolField(expected, "value")) != score.pass) return error.OracleMismatch;
    } else return error.InvalidOracle;
}

fn compareRequests(arena: Allocator, case: Value, history: *const dszig.lm.History) !void {
    const expected = try reqField(case, "request_hashes");
    if (expected != .array or expected.array.items.len != history.requests.items.len) return error.OracleMismatch;
    for (expected.array.items, history.requests.items) |want, request| {
        if (want != .string) return error.InvalidOracle;
        const got = try requestFingerprint(arena, request.messages);
        if (!std.mem.eql(u8, want.string, got)) {
            std.debug.print("prompt hash mismatch: want {s} got {s}\n", .{ want.string, got });
            for (request.messages) |message| {
                switch (message.content) {
                    .text => |content| std.debug.print("--- {s} ---\n{s}\n--- end ---\n", .{ message.role.name(), content }),
                    .parts => {},
                }
            }
            return error.OracleMismatch;
        }
    }
}

fn runSemantic(comptime decompositional: bool, workspace: *dszig.Workspace, arena: Allocator, case: Value, scripted: *dszig.lm.ScriptedLM, trace: ?*const dszig.Trace) !auto.Score {
    const example = try makeExample(arena, case);
    var prediction = try makePrediction(arena, case);
    const Metric = if (decompositional) auto.DecompositionalSemanticF1 else auto.SemanticF1;
    const metric: Metric = .{ .threshold = try floatField(case, "threshold") };
    return metric.forward(.{
        .workspace = workspace,
        .arena = arena,
        .lm = scripted.lm(),
    }, &example, &prediction, trace);
}

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;

fn runCase(arena: Allocator, case: Value) !void {
    var workspace: dszig.Workspace = .init(&workspace_buffer);
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    var trace_storage: dszig.Trace = .{ .arena = arena };
    const trace: ?*dszig.Trace = if (try boolField(case, "trace")) &trace_storage else null;
    const metric_name = try textField(case, "metric");
    const result: Result = if (std.mem.eql(u8, metric_name, "semantic")) blk: {
        const score = if (try boolField(case, "decompositional"))
            runSemantic(true, &workspace, arena, case, &scripted, trace) catch |err| break :blk .{ .failure = err }
        else
            runSemantic(false, &workspace, arena, case, &scripted, trace) catch |err| break :blk .{ .failure = err };
        break :blk .{ .score = score };
    } else if (std.mem.eql(u8, metric_name, "complete")) blk: {
        const example = try makeExample(arena, case);
        var prediction = try makePrediction(arena, case);
        const metric: auto.CompleteAndGrounded = .{ .threshold = try floatField(case, "threshold") };
        const score = metric.forward(.{
            .workspace = &workspace,
            .arena = arena,
            .lm = scripted.lm(),
        }, &example, &prediction, trace) catch |err| break :blk .{ .failure = err };
        break :blk .{ .score = score };
    } else return error.InvalidOracle;

    try compareScore(try reqField(case, "output"), result);
    if (scripted.index != scripted.responses.len) return error.OracleMismatch;
    try compareRequests(arena, case, &history);
    if (workspace.used() != 0) return error.WorkspaceNotReset;
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(4 * 1024 * 1024));
    const root = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    for ((try reqField(root, "cases")).array.items) |case| {
        runCase(arena, case) catch |err| {
            std.debug.print("auto-evaluation case {s} failed: {s}\n", .{ textField(case, "name") catch "unknown", @errorName(err) });
            return err;
        };
    }
}
