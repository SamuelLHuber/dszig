const std = @import("std");
const dszig = @import("dszig");
const Value = dszig.Value;
const Allocator = std.mem.Allocator;
const optimizers = dszig.better_together.optimizers;

const SigQA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

fn metricFn(
    arena: Allocator,
    example: *const dszig.Example,
    prediction: ?*const dszig.optimize.RecordPrediction,
    trace: ?*const dszig.Trace,
) dszig.value.ParseError!f64 {
    _ = arena;
    _ = trace;
    const pred = prediction orelse return error.ParseValue;
    const expected_value = example.record.get("answer") orelse return error.ParseValue;
    const actual = pred.get("answer") orelse return error.ParseValue;
    if (expected_value != .string or actual != .string) return error.ParseValue;
    return if (std.mem.eql(u8, expected_value.string, actual.string)) 1.0 else 0.0;
}

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

fn fail(comptime fmt: []const u8, args: anytype) error{OracleMismatch} {
    std.debug.print(fmt ++ "\n", args);
    return error.OracleMismatch;
}

fn expectStr(name: []const u8, what: []const u8, expected: []const u8, actual: []const u8) !void {
    if (!std.mem.eql(u8, expected, actual))
        return fail("{s}: {s} expected '{s}' got '{s}'", .{ name, what, expected, actual });
}

fn compareDemos(name: []const u8, label: []const u8, expected: Value, program: anytype) !void {
    const expected_demos = (try reqField(expected, "demos")).array.items;
    const demos = program.state.demos;
    if (demos.len != expected_demos.len)
        return fail("{s}: {s} demo count expected {d} got {d}", .{ name, label, expected_demos.len, demos.len });
    for (expected_demos, demos) |exp, demo| {
        const pair = exp.array.items;
        if (pair.len != 2) return error.InvalidOracle;
        const q = demo.get("question") orelse return fail("{s}: {s} demo missing question", .{ name, label });
        const a = demo.get("answer") orelse return fail("{s}: {s} demo missing answer", .{ name, label });
        if (q != .string or a != .string) return fail("{s}: {s} demo types wrong", .{ name, label });
        try expectStr(name, label, pair[0].string, q.string);
        try expectStr(name, label, pair[1].string, a.string);
    }
}

fn compareScore(name: []const u8, expected: Value, actual: ?f64) !void {
    if (expected == .null) {
        if (actual != null)
            return fail("{s}: score expected null got {d}", .{ name, actual.? });
        return;
    }
    const ef: f64 = switch (expected) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return error.InvalidOracle,
    };
    if (actual == null)
        return fail("{s}: score expected {d} got null", .{ name, ef });
    if (actual.? != ef)
        return fail("{s}: score expected {d} got {d}", .{ name, ef, actual.? });
}

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;

fn runScenario(
    init: std.process.Init,
    arena: Allocator,
    scenario: Value,
) !void {
    const name = (try reqField(scenario, "name")).string;
    var workspace: dszig.Workspace = .init(&workspace_buffer);
    const compile_spec = try reqField(scenario, "compile");
    const use_valset = if (compile_spec.object.get("valset")) |v| v == .bool and v.bool else false;
    const strategy = (try reqField(compile_spec, "strategy")).string;

    var completions_list: std.ArrayList([]const u8) = .empty;
    for ((try reqField(scenario, "completions")).array.items) |c|
        try completions_list.append(arena, c.string);

    var lm: dszig.lm.ScriptedLM = .{ .responses = completions_list.items };
    const ctx: dszig.Context = .{
        .workspace = &workspace,
        .arena = arena,
        .lm = lm.lm(),
    };

    var trainset: [6]dszig.Example = undefined;
    for (&trainset, 0..) |*ex, i| {
        const json = try std.fmt.allocPrint(arena, "{{\"question\":\"q{d}\",\"answer\":\"4\"}}", .{i});
        ex.* = try dszig.Example.fromJson(arena, json, &.{"question"});
    }
    var valset: [2]dszig.Example = undefined;
    for (&valset, 0..) |*ex, i| {
        const json = try std.fmt.allocPrint(arena, "{{\"question\":\"vq{d}\",\"answer\":\"4\"}}", .{i});
        ex.* = try dszig.Example.fromJson(arena, json, &.{"question"});
    }

    const P = dszig.Predict(SigQA);
    var student: P = .{};
    try dszig.predict.setLM(arena, &student, lm.lm());

    const meta: dszig.BetterTogether = .{
        .metric = metricFn,
        .limits = .{ .max_steps = 4, .max_examples = 8, .max_predictors = 2, .max_teachers = 2, .max_strategy_bytes = 64 },
    };
    var labeled: optimizers.LabeledFewShot = .{ .optimizer = .{} };
    const options: dszig.better_together.Options = .{
        .seed = 0,
        .valset = if (use_valset) &valset else null,
        .valset_ratio = if (use_valset) 0.1 else 0,
        .strategy = strategy,
    };

    var out_state: std.heap.ArenaAllocator = .init(arena);
    const out = out_state.allocator();

    const result = meta.compileWith(P, out, init.gpa, init.io, ctx, &student, &trainset, options, .{
        .w = &labeled,
    }) catch |err| {
        return fail("{s}: compile raised {}", .{ name, err });
    };

    const projection = try reqField(scenario, "projection");
    const expected_candidates = (try reqField(projection, "candidates")).array.items;
    const candidates = result.candidate_programs;
    if (candidates.len != expected_candidates.len)
        return fail("{s}: candidate count expected {d} got {d}", .{ name, expected_candidates.len, candidates.len });

    for (expected_candidates, candidates) |exp, cand| {
        try expectStr(name, "candidate strategy", (try reqField(exp, "strategy")).string, cand.strategy);
        try compareScore(name, try reqField(exp, "score"), cand.score);
        try compareDemos(name, "candidate demos", try reqField(exp, "program"), &cand.program);
    }
    try compareDemos(name, "final demos", try reqField(projection, "final"), &result.program);
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(16 * 1024 * 1024));
    const root = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    const scenarios = (try reqField(root, "scenarios")).array.items;

    for (scenarios) |scenario| {
        runScenario(init, arena, scenario) catch |err| switch (err) {
            error.OracleMismatch => return err,
            else => {
                std.debug.print("{s}: unexpected error {}\n", .{ (try reqField(scenario, "name")).string, err });
                return error.OracleMismatch;
            },
        };
    }
}
