const std = @import("std");
const dszig = @import("dszig");
const Value = dszig.Value;
const Allocator = std.mem.Allocator;

const SigQA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const SigQA2 = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8, confidence: []const u8 };
});

const Chain = struct {
    first: dszig.Predict(SigQA) = .{},
    second: dszig.Predict(SigQA) = .{},
    pub const Input = struct { question: []const u8 };
    pub const Output = SigQA.Output;

    pub fn forward(self: *const @This(), ctx: dszig.Context, input: Input) !Output {
        const intermediate = try self.first.forward(ctx, .{ .question = input.question });
        return self.second.forward(ctx, .{ .question = intermediate.answer });
    }
};

var metric_mode: enum { equality, quarter } = .equality;

fn metricFn(
    arena: Allocator,
    example: *const dszig.Example,
    prediction: ?*const dszig.optimize.RecordPrediction,
    trace: ?*const dszig.Trace,
) dszig.value.ParseError!f64 {
    _ = arena;
    _ = trace;
    if (metric_mode == .quarter) return 0.25;
    const pred = prediction orelse return error.ParseValue;
    const expected_value = example.record.get("answer") orelse return error.ParseValue;
    if (expected_value != .string) return error.ParseValue;
    const actual = pred.get("answer") orelse return error.ParseValue;
    if (actual != .string) return error.ParseValue;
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

fn jsonScalarAsF64(v: Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .bool => |b| if (b) 1.0 else 0.0,
        else => null,
    };
}

fn compareProjection(name: []const u8, expected: Value, prediction: anytype) !void {
    const kind = (try reqField(expected, "kind")).string;
    if (std.mem.eql(u8, kind, "success")) {
        const fields = switch (prediction) {
            .success => |f| f,
            .failed => return fail("{s}: expected success, got failed", .{name}),
        };
        const expected_fields = (try reqField(expected, "fields")).object;
        var it = expected_fields.iterator();
        while (it.next()) |entry| {
            const actual = fields.get(entry.key_ptr.*) orelse
                return fail("{s}: missing field '{s}'", .{ name, entry.key_ptr.* });
            if (entry.value_ptr.* == .string) {
                if (actual != .string) return fail("{s}: field '{s}' type mismatch", .{ name, entry.key_ptr.* });
                try expectStr(name, entry.key_ptr.*, entry.value_ptr.string, actual.string);
            }
        }
    } else {
        const failed = switch (prediction) {
            .failed => |f| f,
            .success => return fail("{s}: expected failed, got success", .{name}),
        };
        try expectStr(name, "completion_text", (try reqField(expected, "completion_text")).string, failed.completion_text);
        const expected_fr = jsonScalarAsF64(try reqField(expected, "format_reward"));
        const actual_fr: ?f64 = failed.format_reward;
        if ((expected_fr == null) != (actual_fr == null))
            return fail("{s}: format_reward presence mismatch", .{name});
        if (expected_fr) |ef| {
            if (actual_fr.? != ef)
                return fail("{s}: format_reward expected {d} got {d}", .{ name, ef, actual_fr.? });
        }
    }
}

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;

fn runScenario(arena: Allocator, scenario: Value, examples: []dszig.Example, completions: [][]const u8) !void {
    var workspace: dszig.Workspace = .init(&workspace_buffer);
    const name = (try reqField(scenario, "name")).string;
    metric_mode = if (std.mem.eql(u8, (try reqField(scenario, "metric")).string, "quarter")) .quarter else .equality;

    const raise = if (scenario.object.get("raise_on_error")) |v| v == .bool and v.bool else false;
    // capture_failed_parses is a legacy DSPy flag: parse failures are always captured
    // as FailedPrediction rows in both implementations, so the oracle ignores it.

    var lm: dszig.lm.ScriptedLM = .{ .responses = completions };
    const ctx: dszig.Context = .{
        .workspace = &workspace,
        .arena = arena,
        .lm = lm.lm(),
        .adapter = .xml,
        .json_fallback = true,
    };

    var retained_state: std.heap.ArenaAllocator = .init(arena);
    const out = retained_state.allocator();

    const kind = (try reqField(scenario, "kind")).string;
    const rows_result = blk: {
        if (std.mem.eql(u8, kind, "qa")) {
            const program: dszig.Predict(SigQA) = .{};
            break :blk dszig.bootstrap_trace.bootstrapTraceData(@TypeOf(program), out, ctx, &program, examples, .{
                .metric = if (std.mem.eql(u8, (try reqField(scenario, "metric")).string, "none")) null else metricFn,
                .raise_on_error = raise,
            });
        } else if (std.mem.eql(u8, kind, "qa2")) {
            const program: dszig.Predict(SigQA2) = .{};
            break :blk dszig.bootstrap_trace.bootstrapTraceData(@TypeOf(program), out, ctx, &program, examples, .{
                .metric = if (std.mem.eql(u8, (try reqField(scenario, "metric")).string, "none")) null else metricFn,
                .raise_on_error = raise,
            });
        } else {
            const program: Chain = .{};
            break :blk dszig.bootstrap_trace.bootstrapTraceData(@TypeOf(program), out, ctx, &program, examples, .{
                .metric = if (std.mem.eql(u8, (try reqField(scenario, "metric")).string, "none")) null else metricFn,
                .raise_on_error = raise,
            });
        }
    };

    const expected_rows = (try reqField(scenario, "rows")).array.items;
    const rows = rows_result catch |err| {
        return fail("{s}: bootstrapTraceData raised {} unexpectedly", .{ name, err });
    };
    if (rows.len != expected_rows.len)
        return fail("{s}: row count expected {d} got {d}", .{ name, expected_rows.len, rows.len });

    for (expected_rows, rows) |exp_row, row| {
        const exp_inputs = (try reqField(exp_row, "inputs")).object;
        var init_it = exp_inputs.iterator();
        while (init_it.next()) |entry| {
            const actual = row.example.record.get(entry.key_ptr.*) orelse
                return fail("{s}: example missing '{s}'", .{ name, entry.key_ptr.* });
            if (actual == .string and entry.value_ptr.* == .string)
                try expectStr(name, "example input", entry.value_ptr.string, actual.string);
        }
        try compareProjection(name, try reqField(exp_row, "prediction"), row.prediction);

        const exp_trace = (try reqField(exp_row, "trace")).array.items;
        if (exp_trace.len != row.trace.len)
            return fail("{s}: trace len expected {d} got {d}", .{ name, exp_trace.len, row.trace.len });
        for (exp_trace, row.trace) |exp_step, step| {
            const exp_step_inputs = (try reqField(exp_step, "inputs")).object;
            var in_it = exp_step_inputs.iterator();
            while (in_it.next()) |entry| {
                const actual = step.inputs.get(entry.key_ptr.*) orelse
                    return fail("{s}: trace inputs missing '{s}'", .{ name, entry.key_ptr.* });
                if (actual == .string and entry.value_ptr.* == .string)
                    try expectStr(name, "trace input", entry.value_ptr.string, actual.string);
            }
            try compareProjection(name, try reqField(exp_step, "outputs"), step.prediction);
        }

        const exp_score = exp_row.object.get("score");
        const actual_score: ?f64 = row.score;
        if ((exp_score == null) != (actual_score == null))
            return fail("{s}: score presence mismatch (expected {}, got {})", .{ name, exp_score != null, actual_score != null });
        if (exp_score) |sv| {
            const ef = jsonScalarAsF64(sv) orelse return fail("{s}: score not numeric in oracle", .{name});
            if (actual_score.? != ef)
                return fail("{s}: score expected {d} got {d}", .{ name, ef, actual_score.? });
        }
    }

    // Verify completion consumption matches exactly.
    if (lm.index != completions.len)
        return fail("{s}: consumed {d} completions, oracle produced {d}", .{ name, lm.index, completions.len });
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
        const name = (try reqField(scenario, "name")).string;
        var examples_list: std.ArrayList(dszig.Example) = .empty;
        for ((try reqField(scenario, "examples")).array.items) |ex| {
            const json_text = try std.json.Stringify.valueAlloc(arena, ex, .{});
            try examples_list.append(arena, try dszig.Example.fromJson(arena, json_text, &.{"question"}));
        }
        var completions: std.ArrayList([]const u8) = .empty;
        for ((try reqField(scenario, "completions")).array.items) |c| {
            try completions.append(arena, c.string);
        }
        runScenario(arena, scenario, examples_list.items, completions.items) catch |err| switch (err) {
            error.OracleMismatch => return err,
            else => {
                std.debug.print("{s}: unexpected error {}\n", .{ name, err });
                return error.OracleMismatch;
            },
        };
    }
}
