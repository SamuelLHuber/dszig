const std = @import("std");
const dszig = @import("dszig");
const Value = dszig.Value;
const Allocator = std.mem.Allocator;

const decision = dszig.decision;
const signature = dszig.Signature;
const lm_mod = dszig.lm;
const optimize = dszig.optimize;
const predict = dszig.predict;
const reanchor = dszig.reanchor;
const cache_mod = dszig.cache;
const json_repair = dszig.json_repair;
const pyjson = dszig.pyjson;

const NoulSig = signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: decision.Noul };
    pub const descriptions = .{ .answer = "Is it yes?" };
});

const Category = decision.ChoiceWithOptions(&.{
    .{ .value = .{ .string = "billing" }, .description_json = "\"Payment issue\"" },
    .{ .value = .{ .string = "technical" }, .description_json = "\"Product bug\"" },
});

const ChoiceSig = signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: Category };
    pub const descriptions = .{ .answer = "Category." };
});

const Rating = decision.ScoreWithLevels("[\"poor\", \"fair\", \"good\"]");

const ScoreSig = signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: Rating };
    pub const descriptions = .{ .answer = "Rating." };
});

fn noulMetric(_: Allocator, example: *const dszig.Example, prediction: ?*const optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const answer = prediction.?.get("answer").?.custom.get(decision.Noul).?;
    return @floatFromInt(@intFromBool(answer.value == example.record.get("label").?.bool));
}

fn choiceMetric(_: Allocator, example: *const dszig.Example, prediction: ?*const optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const answer = prediction.?.get("answer").?.custom.get(Category).?;
    return @floatFromInt(@intFromBool(std.mem.eql(u8, answer.value.string, example.record.get("label").?.string)));
}

fn scoreMetric(_: Allocator, example: *const dszig.Example, prediction: ?*const optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const answer = prediction.?.get("answer").?.custom.get(Rating).?;
    return @floatFromInt(@intFromBool(answer.level.?.value.integer == example.record.get("label").?.integer));
}

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

fn fail(comptime fmt: []const u8, args: anytype) error{OracleMismatch} {
    std.debug.print(fmt ++ "\n", args);
    return error.OracleMismatch;
}

fn jsonText(arena: Allocator, v: Value) ![]const u8 {
    var text: std.Io.Writer.Allocating = .init(arena);
    try pyjson.writeJsonAscii(&text.writer, v);
    return text.written();
}

fn examplesFrom(arena: Allocator, rows: []const Value) ![]dszig.Example {
    const result = try arena.alloc(dszig.Example, rows.len);
    for (result, rows) |*example, row| {
        const json_text_row = try std.json.Stringify.valueAlloc(arena, row, .{});
        example.* = try dszig.Example.fromJson(arena, json_text_row, &.{"question"});
    }
    return result;
}

var workspace_buffer: [16 * 1024 * 1024]u8 = undefined;

fn runScenario(comptime Sig: type, arena: Allocator, io: std.Io, metric: optimize.Metric, sc: Value) !void {
    const name = (try reqField(sc, "name")).string;

    var rules: std.ArrayList(lm_mod.KeywordLM.Rule) = .empty;
    for ((try reqField(sc, "rules")).array.items) |rule| {
        const pair = rule.array.items;
        try rules.append(arena, .{ .needle = pair[0].string, .response = pair[1].string });
    }

    const trainset = try examplesFrom(arena, (try reqField(sc, "trainset")).array.items);
    var valset: ?[]dszig.Example = null;
    if (sc.object.get("valset")) |rows| {
        if (rows == .array) valset = try examplesFrom(arena, rows.array.items);
    }

    var keyword: lm_mod.KeywordLM = .{ .rules = rules.items, .default = "<answer>{}</answer>" };
    var cache: cache_mod.CachedLM = .{ .gpa = arena, .inner = keyword.lm() };
    var workspace: dszig.Workspace = .init(&workspace_buffer);

    var student: predict.Predict(Sig) = .{};
    if (sc.object.get("initial_fields")) |fields| {
        if (fields == .object and fields.object.count() != 0) {
            student.state.decision_fields = try json_repair.parseJson(arena, try std.json.Stringify.valueAlloc(arena, fields, .{}));
        }
    }

    const ctx: dszig.Context = .{ .workspace = &workspace, .arena = arena, .lm = cache.lm() };
    var optimizer: reanchor.ReAnchor = .{ .metric = metric, .io = io };

    var retained: std.heap.ArenaAllocator = .init(arena);
    const out = retained.allocator();

    const python = try reqField(sc, "python");
    const program = optimizer.compile(predict.Predict(Sig), out, arena, ctx, &student, trainset, valset) catch |err| {
        return fail("{s}: compile raised {} unexpectedly", .{ name, err });
    };

    // Compare the report as canonical JSON both ways.
    var report_text: std.Io.Writer.Allocating = .init(arena);
    try optimizer.report.?.writeJson(arena, &report_text.writer);
    const actual_report = try std.json.parseFromSliceLeaky(Value, arena, report_text.written(), .{});
    const expected_report = try reqField(python, "report");
    if (!(dszig.value.pyEqual(expected_report, actual_report) catch false)) {
        std.debug.print("{s}: report mismatch\n  oracle: {s}\n  native: {s}\n", .{
            name, try jsonText(arena, expected_report), report_text.written(),
        });
        return error.OracleMismatch;
    }

    // Compare the fitted fields of the compiled program.
    const expected_fields = try reqField(python, "fields");
    const actual_fields = program.state.decision_fields;
    if (!(dszig.value.pyEqual(expected_fields, actual_fields) catch false)) {
        std.debug.print("{s}: fields mismatch\n  oracle: {s}\n  native: {s}\n", .{
            name, try jsonText(arena, expected_fields), try jsonText(arena, actual_fields),
        });
        return error.OracleMismatch;
    }

    // The student is unchanged.
    if (sc.object.get("initial_fields")) |fields| {
        if (fields == .object and fields.object.count() != 0) {
            if (!(dszig.value.pyEqual(fields, student.state.decision_fields) catch false))
                return fail("{s}: student fields mutated", .{name});
        }
    }

    // Cache misses are the engine calls both runtimes actually made.
    const expected_calls = (try reqField(python, "engine_calls")).integer;
    if (@as(i64, @intCast(cache.misses)) != expected_calls)
        return fail("{s}: engine calls expected {d} got {d}", .{ name, expected_calls, cache.misses });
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

    for (scenarios) |sc| {
        const name = (try reqField(sc, "name")).string;
        const kind = (try reqField(sc, "kind")).string;
        const result = if (std.mem.eql(u8, kind, "noul"))
            runScenario(NoulSig, arena, init.io, noulMetric, sc)
        else if (std.mem.eql(u8, kind, "choice"))
            runScenario(ChoiceSig, arena, init.io, choiceMetric, sc)
        else if (std.mem.eql(u8, kind, "score"))
            runScenario(ScoreSig, arena, init.io, scoreMetric, sc)
        else
            fail("{s}: unknown kind '{s}'", .{ name, kind });
        result catch |err| switch (err) {
            error.OracleMismatch => return err,
            else => {
                std.debug.print("{s}: unexpected error {}\n", .{ name, err });
                return error.OracleMismatch;
            },
        };
    }
}
