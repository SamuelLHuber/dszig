//! Native consumer for tools/dspy_reference/module_fuzz.py. It executes the
//! same scripted completion streams through public DSZig module and optimizer
//! APIs and writes a JSON receipt for the Python comparator. Expectations are
//! never hard-coded here; the generated receipt carries the actual DSPy outcome.
const std = @import("std");
const dszig = @import("dszig");

const Allocator = std.mem.Allocator;
const Value = dszig.Value;
const Record = dszig.value.Record;

const Typed = dszig.Signature(struct {
    pub const Input = struct { text: []const u8, tags: []const []const u8 };
    pub const Output = struct {
        flag: bool,
        count: i64,
        ratio: f64,
        label: enum { pos, neg },
        items: []const []const u8,
    };
    pub const descriptions = .{ .tags = "free-form labels", .ratio = "between 0 and 1" };
});

const QA = dszig.Signature(struct {
    pub const instructions = "Answer questions with short factoid answers.";
    pub const Input = struct { context: []const []const u8, question: []const u8 };
    pub const Output = struct { answer: []const u8 };
    pub const descriptions = .{ .context = "may contain relevant facts", .answer = "often between 1 and 5 words" };
});

const QAProgram = dszig.Predict(QA);

const AgentQA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const typed_tags = [_][]const u8{ "alpha", "multi\nline" };
const qa_context = [_][]const u8{ "Paris is the capital of France.", "Apollo 11 landed in 1969." };

var workspace_buffer: [16 * 1024 * 1024]u8 = undefined;

fn field(row: Value, name: []const u8) !Value {
    if (row != .object) return error.InvalidReceipt;
    return row.object.get(name) orelse error.InvalidReceipt;
}

fn text(row: Value, name: []const u8) ![]const u8 {
    const item = try field(row, name);
    if (item != .string) return error.InvalidReceipt;
    return item.string;
}

fn unsignedField(row: Value, name: []const u8) !usize {
    const item = try field(row, name);
    if (item != .integer or item.integer < 0) return error.InvalidReceipt;
    return @intCast(item.integer);
}

fn signedField(row: Value, name: []const u8) !i128 {
    const item = try field(row, name);
    if (item != .integer) return error.InvalidReceipt;
    return item.integer;
}

fn optionalSignedField(row: Value, name: []const u8) !?i128 {
    const item = try field(row, name);
    if (item == .null) return null;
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

fn adapterFor(name: []const u8) !dszig.Adapter {
    if (std.mem.eql(u8, name, "chat")) return .chat;
    if (std.mem.eql(u8, name, "json")) return .json;
    if (std.mem.eql(u8, name, "xml")) return .xml;
    return error.InvalidReceipt;
}

fn completions(arena: Allocator, case: Value) ![]const []const u8 {
    const item = try field(case, "completions");
    if (item != .array) return error.InvalidReceipt;
    const rows = try arena.alloc([]const u8, item.array.items.len);
    for (rows, item.array.items) |*out, completion| {
        if (completion != .string) return error.InvalidReceipt;
        out.* = completion.string;
    }
    return rows;
}

fn errorName(err: anyerror) []const u8 {
    return switch (err) {
        error.AdapterParse => "adapter_parse",
        error.ParseValue => "parse_value",
        error.ReActNoSubmit => "react_no_submit",
        error.ReActSubmitFailed => "react_submit_failed",
        error.ScriptExhausted => "script_exhausted",
        error.OutOfMemory => "out_of_memory",
        else => "other_native_error",
    };
}

const Outcome = union(enum) { value: Value, failure: []const u8 };

fn outcomeRow(arena: Allocator, id: []const u8, consumed: usize, outcome: Outcome) !Value {
    var row: Record = .empty;
    try row.ensureTotalCapacity(arena, 2);
    row.putAssumeCapacity("id", .{ .string = id });
    var outcome_record: Record = .empty;
    try outcome_record.ensureTotalCapacity(arena, 3);
    switch (outcome) {
        .value => |value| {
            outcome_record.putAssumeCapacity("ok", .{ .bool = true });
            outcome_record.putAssumeCapacity("value", value);
        },
        .failure => |name| {
            outcome_record.putAssumeCapacity("ok", .{ .bool = false });
            outcome_record.putAssumeCapacity("error", .{ .string = name });
        },
    }
    outcome_record.putAssumeCapacity("consumed", .{ .integer = @intCast(consumed) });
    row.putAssumeCapacity("outcome", .{ .object = outcome_record });
    return .{ .object = row };
}

fn contextFor(workspace: *dszig.Workspace, arena: Allocator, scripted: *dszig.lm.ScriptedLM, adapter: dszig.Adapter) dszig.Context {
    return .{ .workspace = workspace, .arena = arena, .lm = scripted.lm(), .adapter = adapter };
}

fn runPredict(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case) };
    const ctx = contextFor(workspace, arena, &scripted, try adapterFor(try text(case, "adapter")));
    const program: dszig.Predict(Typed) = .{};
    const input: Typed.Input = .{ .text = "classify 雪😀", .tags = &typed_tags };
    if (program.forward(ctx, input)) |output| {
        const record = try dszig.value.toRecord(arena, Typed.Output, output);
        return outcomeRow(arena, id, scripted.index, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, scripted.index, .{ .failure = errorName(err) });
    }
}

fn runCot(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case) };
    const ctx = contextFor(workspace, arena, &scripted, try adapterFor(try text(case, "adapter")));
    const program: dszig.ChainOfThought(QA) = .{};
    const input: QA.Input = .{ .context = &qa_context, .question = "What is the capital of France?" };
    if (program.forward(ctx, input)) |output| {
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 2);
        record.putAssumeCapacity("reasoning", if (output.reasoning) |reasoning| .{ .string = reasoning.content } else .null);
        record.putAssumeCapacity("answer", .{ .string = output.answer });
        return outcomeRow(arena, id, scripted.index, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, scripted.index, .{ .failure = errorName(err) });
    }
}

fn reactSearch(ctx: dszig.Context, _: *const Record) dszig.react.ToolError!Value {
    var list: dszig.Array = .init(ctx.arena);
    try list.append(.{ .string = "Apollo 11 landed on the Moon in 1969." });
    try list.append(.{ .string = "multi\nline «x»" });
    return .{ .array = list };
}

fn reactAdd(_: dszig.Context, args: *const Record) dszig.react.ToolError!Value {
    const a = args.get("a") orelse return error.InvalidArguments;
    if (a != .integer) return error.InvalidArguments;
    const b: i64 = if (args.get("b")) |item| blk: {
        if (item != .integer) return error.InvalidArguments;
        break :blk item.integer;
    } else 2;
    return .{ .integer = a.integer + b };
}

const search_tool: dszig.Tool = .{
    .name = "search",
    .desc = "Search the corpus.\n    Returns passages.",
    .args = &.{.{ .name = "query", .schema_type = "string" }},
    .func = reactSearch,
};

const add_tool: dszig.Tool = .{
    .name = "add",
    .args = &.{ .{ .name = "a", .schema_type = "integer" }, .{ .name = "b", .schema_type = "integer", .default = "2" } },
    .func = reactAdd,
};

fn runReact(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case) };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    const agent = try dszig.ReAct(AgentQA, &.{ search_tool, add_tool }).init(arena);
    var inputs: Record = .empty;
    try inputs.ensureTotalCapacity(arena, 2);
    inputs.putAssumeCapacity("question", .{ .string = "When did Apollo 11 land?" });
    inputs.putAssumeCapacity("max_iters", try field(case, "max_iters"));
    if (agent.run(ctx, &inputs)) |prediction| {
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 2);
        record.putAssumeCapacity("outputs", .{ .object = prediction.outputs });
        record.putAssumeCapacity("termination_reason", .{ .string = @tagName(prediction.termination_reason) });
        return outcomeRow(arena, id, scripted.index, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, scripted.index, .{ .failure = errorName(err) });
    }
}

fn qaInput() QAProgram.Input {
    return .{ .context = &qa_context, .question = "What is the capital of France?" };
}

fn wrapperReward(_: dszig.Context, _: *const QAProgram.Input, output: *const QAProgram.Output) anyerror!f64 {
    if (std.mem.eql(u8, output.answer, "Paris")) return 1.0;
    if (std.mem.indexOf(u8, output.answer, "Paris") != null) return 0.8;
    if (output.answer.len != 0) return 0.2;
    return 0.0;
}

fn optionalAnswerValue(arena: Allocator, output: ?QAProgram.Output) !Value {
    const value = output orelse return .null;
    const record = try dszig.value.toRecord(arena, QAProgram.Output, value);
    return .{ .object = record };
}

fn runBestOfN(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case) };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    var wrapper = dszig.BestOfN(QAProgram).init(.{}, .{
        .n = @intCast(try signedField(case, "n")),
        .reward_fn = wrapperReward,
        .threshold = .{ .float = try floatField(case, "threshold") },
        .fail_count = try optionalSignedField(case, "fail_count"),
    });
    if (wrapper.forward(ctx, qaInput())) |output| {
        return outcomeRow(arena, id, scripted.index, .{ .value = try optionalAnswerValue(arena, output) });
    } else |err| {
        return outcomeRow(arena, id, scripted.index, .{ .failure = errorName(err) });
    }
}

fn runRefine(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case) };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    var wrapper = dszig.Refine(QAProgram).init(.{}, .{
        .n = @intCast(try signedField(case, "n")),
        .reward_fn = wrapperReward,
        .threshold = .{ .float = try floatField(case, "threshold") },
        .fail_count = try optionalSignedField(case, "fail_count"),
        .module_code = "Predict(QA)",
        .reward_code = "wrapper_reward",
    });
    if (wrapper.forward(ctx, qaInput())) |output| {
        return outcomeRow(arena, id, scripted.index, .{ .value = try optionalAnswerValue(arena, output) });
    } else |err| {
        return outcomeRow(arena, id, scripted.index, .{ .failure = errorName(err) });
    }
}

fn runMultichain(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case) };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    const rows_value = try field(case, "attempt_rows");
    if (rows_value != .array) return error.InvalidReceipt;
    const rows = try arena.alloc(Record, rows_value.array.items.len);
    for (rows, rows_value.array.items) |*row, item| {
        if (item != .object) return error.InvalidReceipt;
        row.* = item.object;
    }
    const compare: dszig.MultiChainComparison(QA, 2) = .{};
    if (compare.forward(ctx, rows, qaInput())) |output| {
        const record = try dszig.value.toRecord(arena, @TypeOf(output), output);
        return outcomeRow(arena, id, scripted.index, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, scripted.index, .{ .failure = errorName(err) });
    }
}

fn bootstrapMetric(arena: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const want = example.record.get("answer") orelse return error.ParseValue;
    const row = prediction orelse return error.ParseValue;
    const got = row.get("answer") orelse return 0;
    if (want != .string or got != .string) return error.ParseValue;
    const lower_want = std.ascii.allocLowerString(arena, want.string) catch return error.OutOfMemory;
    const lower_got = std.ascii.allocLowerString(arena, got.string) catch return error.OutOfMemory;
    return if (std.mem.indexOf(u8, lower_got, lower_want) != null) 1 else 0;
}

fn bootstrapTrainset(arena: Allocator) ![]const dszig.Example {
    const rows = [_]struct { context: []const u8, question: []const u8, answer: []const u8 }{
        .{ .context = "Paris is the capital of France.", .question = "What is the capital of France?", .answer = "Paris" },
        .{ .context = "Everest is the highest mountain.", .question = "What is the highest mountain?", .answer = "Everest" },
        .{ .context = "The Pacific is the largest ocean.", .question = "What is the largest ocean?", .answer = "Pacific" },
    };
    const trainset = try arena.alloc(dszig.Example, rows.len);
    for (rows, trainset) |row, *example| {
        var context_list: dszig.Array = .init(arena);
        try context_list.append(.{ .string = row.context });
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 3);
        record.putAssumeCapacity("context", .{ .array = context_list });
        record.putAssumeCapacity("question", .{ .string = row.question });
        record.putAssumeCapacity("answer", .{ .string = row.answer });
        example.* = .{ .record = record, .input_keys = &.{ "context", "question" } };
    }
    return trainset;
}

fn runBootstrap(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case) };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    var optimizer: dszig.BootstrapFewShot = .{
        .metric = bootstrapMetric,
        .max_bootstrapped_demos = 2,
        .max_labeled_demos = 0,
        .max_rounds = 1,
        .max_errors = try unsignedField(case, "max_errors"),
    };
    const trainset = try bootstrapTrainset(arena);
    if (optimizer.compile(dszig.Predict(QA), arena, ctx, .{}, null, trainset)) |result| {
        const artifact = try dszig.state.dumpState(arena, &result.program);
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 2);
        record.putAssumeCapacity("artifact", artifact);
        record.putAssumeCapacity("error_count", .{ .integer = @intCast(result.report.errors) });
        return outcomeRow(arena, id, scripted.index, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, scripted.index, .{ .failure = errorName(err) });
    }
}

fn runRandomSearch(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case) };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    const trainset = try bootstrapTrainset(arena);
    const search: dszig.BootstrapFewShotWithRandomSearch = .{
        .metric = bootstrapMetric,
        .max_bootstrapped_demos = 2,
        .max_labeled_demos = 0,
        .max_rounds = 1,
        .num_candidate_programs = 1,
        .max_errors = try unsignedField(case, "max_errors"),
    };
    const restrict = [_]i64{0};
    if (search.compile(dszig.Predict(QA), arena, arena, ctx, .{}, null, trainset, trainset[0..2], .{ .restrict = &restrict, .labeled_sample = true })) |result| {
        const artifact = try dszig.state.dumpState(arena, &result.program);
        var candidates: dszig.Array = .init(arena);
        try candidates.ensureTotalCapacity(result.candidates.len);
        for (result.candidates) |candidate| {
            var subscores: dszig.Array = .init(arena);
            try subscores.ensureTotalCapacity(candidate.subscores.len);
            for (candidate.subscores) |score| subscores.appendAssumeCapacity(.{ .float = score });
            var row: Record = .empty;
            try row.ensureTotalCapacity(arena, 3);
            row.putAssumeCapacity("seed", .{ .integer = candidate.seed });
            row.putAssumeCapacity("score", .{ .float = candidate.score });
            row.putAssumeCapacity("subscores", .{ .array = subscores });
            candidates.appendAssumeCapacity(.{ .object = row });
        }
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 2);
        record.putAssumeCapacity("artifact", artifact);
        record.putAssumeCapacity("candidates", .{ .array = candidates });
        return outcomeRow(arena, id, scripted.index, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, scripted.index, .{ .failure = errorName(err) });
    }
}

fn runCase(workspace: *dszig.Workspace, arena: Allocator, case: Value) !Value {
    const id = try text(case, "id");
    const kind = try text(case, "kind");
    if (std.mem.eql(u8, kind, "predict")) return runPredict(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "cot")) return runCot(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "react")) return runReact(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "best_of_n")) return runBestOfN(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "refine")) return runRefine(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "multichain")) return runMultichain(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "bootstrap")) return runBootstrap(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "random_search")) return runRandomSearch(workspace, arena, case, id);
    return error.InvalidReceipt;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 3) {
        std.log.err("usage: module_fuzz_consumer <module-fuzz.json> <native-out.json>", .{});
        return error.InvalidArguments;
    }
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(256 * 1024 * 1024));
    const receipt = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    if (!std.mem.eql(u8, try text(receipt, "format"), "dszig-module-fuzz-v1")) return error.InvalidReceipt;
    const cases = try field(receipt, "cases");
    if (cases != .array) return error.InvalidReceipt;

    var workspace: dszig.Workspace = .init(&workspace_buffer);
    var rows: dszig.Array = .init(arena);
    try rows.ensureTotalCapacity(cases.array.items.len);
    for (cases.array.items) |case| {
        rows.appendAssumeCapacity(try runCase(&workspace, arena, case));
        if (workspace.used() != 0) return error.WorkspaceNotReset;
    }

    var root: Record = .empty;
    try root.ensureTotalCapacity(arena, 3);
    root.putAssumeCapacity("format", .{ .string = "dszig-module-fuzz-native-v1" });
    root.putAssumeCapacity("rows", .{ .array = rows });
    root.putAssumeCapacity("count", .{ .integer = @intCast(rows.items.len) });

    var rendered: std.Io.Writer.Allocating = .init(arena);
    try dszig.pyjson.writeJson(&rendered.writer, .{ .object = root }, .compact);
    try rendered.writer.writeByte('\n');
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[2], .data = rendered.written() });
}
