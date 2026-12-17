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

fn boolField(row: Value, name: []const u8) !bool {
    const item = try field(row, name);
    if (item != .bool) return error.InvalidReceipt;
    return item.bool;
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
        error.AttemptCountMismatch => "attempt_count_mismatch",
        error.MissingField => "missing_field",
        error.ExecutionCanceled => "execution_canceled",
        error.NoCandidates => "no_candidates",
        error.OutOfMemory => "out_of_memory",
        else => "other_native_error",
    };
}

const Outcome = union(enum) { value: Value, failure: []const u8, failure_count: struct { name: []const u8, count: usize } };

fn hashPart(hasher: *std.crypto.hash.sha2.Sha256, part: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, part.len, .big);
    hasher.update(&len);
    hasher.update(part);
}

fn hashJoinedParts(hasher: *std.crypto.hash.sha2.Sha256, first: []const u8, second: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, first.len + second.len, .big);
    hasher.update(&len);
    hasher.update(first);
    hasher.update(second);
}

fn hashObservedContent(hasher: *std.crypto.hash.sha2.Sha256, content: []const u8) void {
    const prefix = "[error] Execution error in ";
    if (std.mem.startsWith(u8, content, prefix)) {
        if (std.mem.indexOfScalarPos(u8, content, prefix.len, ':')) |colon| {
            // ReAct's submit validation category is cross-language semantic
            // evidence. Other Python tool failures carry traceback frames, so
            // only their broad execution-error category is comparable.
            if (std.mem.eql(u8, content[colon + 1 ..], " InvalidArguments")) {
                hashPart(hasher, content);
            } else {
                hashJoinedParts(hasher, content[0 .. colon + 1], " <execution-error>");
            }
            return;
        }
    }
    hashPart(hasher, content);
}

fn hashCount(hasher: *std.crypto.hash.sha2.Sha256, count: usize) void {
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, count, .big);
    hasher.update(&bytes);
}

fn requestFingerprint(arena: Allocator, messages: []const dszig.adapter.Message) ![]const u8 {
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    for (messages) |message| {
        hashPart(&hasher, "role");
        hashPart(&hasher, message.role.name());
        hashPart(&hasher, "content");
        switch (message.content) {
            .text => |content| hashObservedContent(&hasher, content),
            // This harness's module/optimizer prompts are text-only. Structured
            // media is covered by dedicated provider and multimodal tests.
            .parts => return error.InvalidReceipt,
        }
        if (message.tool_call_id) |id| {
            hashPart(&hasher, "tool_call_id");
            hashPart(&hasher, id);
        }
        if (message.tool_calls.len != 0) {
            hashPart(&hasher, "tool_calls");
            hashCount(&hasher, message.tool_calls.len);
            for (message.tool_calls) |call| {
                hashPart(&hasher, call.id);
                hashPart(&hasher, "function");
                hashPart(&hasher, call.name);
                hashPart(&hasher, call.arguments);
            }
        }
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    return std.fmt.allocPrint(arena, "{s}", .{hex});
}

fn requestHashes(arena: Allocator, history: *const dszig.lm.History) !Value {
    var rows: dszig.Array = .init(arena);
    try rows.ensureTotalCapacity(history.requests.items.len);
    for (history.requests.items) |request| rows.appendAssumeCapacity(.{ .string = try requestFingerprint(arena, request.messages) });
    return .{ .array = rows };
}

fn outcomeRow(arena: Allocator, id: []const u8, scripted: *const dszig.lm.ScriptedLM, outcome: Outcome) !Value {
    var row: Record = .empty;
    try row.ensureTotalCapacity(arena, 2);
    row.putAssumeCapacity("id", .{ .string = id });
    var outcome_record: Record = .empty;
    try outcome_record.ensureTotalCapacity(arena, 5);
    switch (outcome) {
        .value => |value| {
            outcome_record.putAssumeCapacity("ok", .{ .bool = true });
            outcome_record.putAssumeCapacity("value", value);
        },
        .failure => |name| {
            outcome_record.putAssumeCapacity("ok", .{ .bool = false });
            outcome_record.putAssumeCapacity("error", .{ .string = name });
        },
        .failure_count => |failure| {
            outcome_record.putAssumeCapacity("ok", .{ .bool = false });
            outcome_record.putAssumeCapacity("error", .{ .string = failure.name });
            outcome_record.putAssumeCapacity("error_count", .{ .integer = @intCast(failure.count) });
        },
    }
    outcome_record.putAssumeCapacity("consumed", .{ .integer = @intCast(scripted.index) });
    outcome_record.putAssumeCapacity("request_hashes", try requestHashes(arena, scripted.history.?));
    row.putAssumeCapacity("outcome", .{ .object = outcome_record });
    return .{ .object = row };
}

fn contextFor(workspace: *dszig.Workspace, arena: Allocator, scripted: *dszig.lm.ScriptedLM, adapter: dszig.Adapter) dszig.Context {
    return .{ .workspace = workspace, .arena = arena, .lm = scripted.lm(), .adapter = adapter };
}

fn explicitAdapterContext(workspace: *dszig.Workspace, arena: Allocator, scripted: *dszig.lm.ScriptedLM, adapter: dszig.Adapter) dszig.Context {
    var ctx = contextFor(workspace, arena, scripted, adapter);
    // The Python oracle instantiates XMLAdapter() explicitly; unlike DSPy's
    // implicit XML default, that constructor disables native function calling.
    if (adapter == .xml) ctx.use_native_function_calling = false;
    return ctx;
}

fn runPredict(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    const ctx = explicitAdapterContext(workspace, arena, &scripted, try adapterFor(try text(case, "adapter")));
    var program: dszig.Predict(Typed) = .{};
    if (case.object.get("instructions")) |instructions| {
        if (instructions != .string) return error.InvalidReceipt;
        program.state.instructions = instructions.string;
    }
    if (case.object.get("state_roundtrip")) |roundtrip| {
        if (roundtrip != .bool) return error.InvalidReceipt;
        if (roundtrip.bool) {
            const saved = try dszig.state.dumpState(arena, &program);
            try dszig.state.loadState(arena, &program, saved, .{});
        }
    }
    const input: Typed.Input = .{ .text = "classify 雪😀", .tags = &typed_tags };
    if (program.forward(ctx, input)) |output| {
        const record = try dszig.value.toRecord(arena, Typed.Output, output);
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
    }
}

fn runCot(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    const ctx = explicitAdapterContext(workspace, arena, &scripted, try adapterFor(try text(case, "adapter")));
    const program: dszig.ChainOfThought(QA) = .{};
    const input: QA.Input = .{ .context = &qa_context, .question = "What is the capital of France?" };
    if (program.forward(ctx, input)) |output| {
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 2);
        record.putAssumeCapacity("reasoning", if (output.reasoning) |reasoning| .{ .string = reasoning.content } else .null);
        record.putAssumeCapacity("answer", .{ .string = output.answer });
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
    }
}

fn reactSearch(_: ?*anyopaque, ctx: dszig.Context, _: *const Record) dszig.react.ToolError!Value {
    var list: dszig.Array = .init(ctx.arena);
    try list.append(.{ .string = "Apollo 11 landed on the Moon in 1969." });
    try list.append(.{ .string = "multi\nline «x»" });
    return .{ .array = list };
}

fn reactExplode(_: ?*anyopaque, _: dszig.Context, _: *const Record) dszig.react.ToolError!Value {
    return error.ToolFailed;
}

fn reactAdd(_: ?*anyopaque, _: dszig.Context, args: *const Record) dszig.react.ToolError!Value {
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

const explode_tool: dszig.Tool = .{
    .name = "explode",
    .args = &.{.{ .name = "value", .schema_type = "string" }},
    .func = reactExplode,
};

fn runReact(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    const agent = try dszig.ReAct(AgentQA, &.{ search_tool, add_tool, explode_tool }).init(arena);
    var inputs: Record = .empty;
    try inputs.ensureTotalCapacity(arena, 2);
    inputs.putAssumeCapacity("question", .{ .string = "When did Apollo 11 land?" });
    inputs.putAssumeCapacity("max_iters", try field(case, "max_iters"));
    if (agent.run(ctx, &inputs)) |prediction| {
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 3);
        record.putAssumeCapacity("outputs", .{ .object = prediction.outputs });
        record.putAssumeCapacity("history", try prediction.history.toValue(arena));
        record.putAssumeCapacity("termination_reason", .{ .string = @tagName(prediction.termination_reason) });
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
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
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    var wrapper = dszig.BestOfN(QAProgram).init(.{}, .{
        .n = @intCast(try signedField(case, "n")),
        .reward_fn = wrapperReward,
        .threshold = .{ .float = try floatField(case, "threshold") },
        .fail_count = try optionalSignedField(case, "fail_count"),
    });
    if (wrapper.forward(ctx, qaInput())) |output| {
        return outcomeRow(arena, id, &scripted, .{ .value = try optionalAnswerValue(arena, output) });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
    }
}

fn runRefine(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    var wrapper = dszig.Refine(QAProgram).init(.{}, .{
        .n = @intCast(try signedField(case, "n")),
        .reward_fn = wrapperReward,
        .threshold = .{ .float = try floatField(case, "threshold") },
        .fail_count = try optionalSignedField(case, "fail_count"),
        .module_code = try text(case, "module_code"),
        .reward_code = try text(case, "reward_code"),
    });
    if (wrapper.forward(ctx, qaInput())) |output| {
        return outcomeRow(arena, id, &scripted, .{ .value = try optionalAnswerValue(arena, output) });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
    }
}

fn runMultichain(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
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
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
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

fn gepaMetric(
    arena: Allocator,
    example: *const dszig.Example,
    prediction: *const dszig.optimize.RecordPrediction,
    trace: ?*const dszig.Trace,
    pred_name: ?[]const u8,
    _: ?*const dszig.Trace.Step,
) dszig.value.ParseError!dszig.gepa.Feedback {
    const score = try bootstrapMetric(arena, example, prediction, trace);
    if (pred_name == null or score != 0) return .{ .score = score };
    const gold = example.record.get("answer").?.string;
    return .{ .score = score, .feedback = std.fmt.allocPrint(arena, "Expected {s}.", .{gold}) catch "" };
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
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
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
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure_count = .{ .name = errorName(err), .count = optimizer.error_count } });
    }
}

fn runCopro(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    const trainset = try bootstrapTrainset(arena);
    const optimizer: dszig.COPRO = .{
        .metric = bootstrapMetric,
        .breadth = @intCast(try signedField(case, "breadth")),
        .depth = try unsignedField(case, "depth"),
        .init_temperature = 1.4,
        .max_errors = try unsignedField(case, "max_errors"),
    };
    if (optimizer.compile(QAProgram, arena, ctx, null, .{}, trainset)) |result| {
        const artifact = try dszig.state.dumpState(arena, &result.program);
        var candidates: dszig.Array = .init(arena);
        try candidates.ensureTotalCapacity(result.candidates.len);
        for (result.candidates) |candidate| {
            var row: Record = .empty;
            try row.ensureTotalCapacity(arena, 5);
            row.putAssumeCapacity("predictor", .{ .integer = @intCast(candidate.predictor) });
            row.putAssumeCapacity("instruction", .{ .string = candidate.instruction });
            row.putAssumeCapacity("prefix", .{ .string = candidate.prefix });
            row.putAssumeCapacity("score", .{ .float = candidate.score });
            row.putAssumeCapacity("depth", .{ .integer = @intCast(candidate.depth) });
            candidates.appendAssumeCapacity(.{ .object = row });
        }
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 2);
        record.putAssumeCapacity("artifact", artifact);
        record.putAssumeCapacity("candidates", .{ .array = candidates });
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
    }
}

fn stringMatrix(arena: Allocator, matrix: []const []const []const u8) !dszig.Array {
    var outer: dszig.Array = .init(arena);
    try outer.ensureTotalCapacity(matrix.len);
    for (matrix) |rows| {
        var inner: dszig.Array = .init(arena);
        try inner.ensureTotalCapacity(rows.len);
        for (rows) |text_value| inner.appendAssumeCapacity(.{ .string = text_value });
        outer.appendAssumeCapacity(.{ .array = inner });
    }
    return outer;
}

fn runMipro(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    const trainset = try bootstrapTrainset(arena);
    const optimizer: dszig.MIPROv2 = .{
        .metric = bootstrapMetric,
        .auto = null,
        .num_candidates = try unsignedField(case, "num_candidates"),
        .max_bootstrapped_demos = 0,
        .max_labeled_demos = 0,
        .max_errors = try unsignedField(case, "max_errors"),
        .seed = @intCast(try signedField(case, "optimizer_seed")),
    };
    const options: dszig.MIPROv2.Options = .{
        .valset = trainset,
        .num_trials = try unsignedField(case, "num_trials"),
        .minibatch = false,
        .program_aware_proposer = false,
        .data_aware_proposer = false,
        .tip_aware_proposer = false,
        .fewshot_aware_proposer = false,
    };
    if (optimizer.compile(QAProgram, arena, ctx, null, .{}, null, trainset, options)) |result| {
        const artifact = try dszig.state.dumpState(arena, &result.program);
        var trials: dszig.Array = .init(arena);
        try trials.ensureTotalCapacity(result.trials.len);
        for (result.trials) |trial| {
            var params: Value = .null;
            if (trial.params) |items| {
                var list: dszig.Array = .init(arena);
                try list.ensureTotalCapacity(items.len);
                for (items) |item| list.appendAssumeCapacity(.{ .integer = @intCast(item) });
                params = .{ .array = list };
            }
            var row: Record = .empty;
            try row.ensureTotalCapacity(arena, 5);
            row.putAssumeCapacity("number", .{ .integer = @intCast(trial.number) });
            row.putAssumeCapacity("params", params);
            row.putAssumeCapacity("score", .{ .float = trial.score });
            row.putAssumeCapacity("full_eval", .{ .bool = trial.full_eval });
            row.putAssumeCapacity("total_eval_calls_so_far", .{ .integer = @intCast(trial.total_eval_calls_so_far) });
            trials.appendAssumeCapacity(.{ .object = row });
        }
        var candidates: dszig.Array = .init(arena);
        try candidates.ensureTotalCapacity(result.candidates.len);
        for (result.candidates) |score| candidates.appendAssumeCapacity(.{ .float = score });
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 4);
        record.putAssumeCapacity("artifact", artifact);
        record.putAssumeCapacity("instructions", .{ .array = try stringMatrix(arena, result.instruction_candidates) });
        record.putAssumeCapacity("trials", .{ .array = trials });
        record.putAssumeCapacity("candidates", .{ .array = candidates });
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
    }
}

fn runSimba(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    const trainset = try bootstrapTrainset(arena);
    const optimizer: dszig.SIMBA = .{
        .metric = bootstrapMetric,
        .bsize = try unsignedField(case, "bsize"),
        .num_candidates = try unsignedField(case, "num_candidates"),
        .max_steps = try unsignedField(case, "max_steps"),
        .max_demos = try unsignedField(case, "max_demos"),
    };
    const options: dszig.SIMBA.Options = .{
        .seed = @intCast(try signedField(case, "optimizer_seed")),
        .program_code = try text(case, "module_code"),
    };
    if (optimizer.compile(QAProgram, arena, ctx, .{}, trainset, options)) |result| {
        const artifact = try dszig.state.dumpState(arena, &result.program);
        var scores: dszig.Array = .init(arena);
        try scores.ensureTotalCapacity(result.scores.len);
        for (result.scores) |score| scores.appendAssumeCapacity(.{ .float = score });
        var train_scores: dszig.Array = .init(arena);
        try train_scores.ensureTotalCapacity(result.train_scores.len);
        for (result.train_scores) |score| train_scores.appendAssumeCapacity(if (score) |value_score| .{ .float = value_score } else .null);
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 3);
        record.putAssumeCapacity("artifact", artifact);
        record.putAssumeCapacity("scores", .{ .array = scores });
        record.putAssumeCapacity("train_scores", .{ .array = train_scores });
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
    }
}

fn runGepa(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
    const ctx = contextFor(workspace, arena, &scripted, .xml);
    const trainset = try bootstrapTrainset(arena);
    const optimizer: dszig.GEPA = .{
        .metric = gepaMetric,
        .max_metric_calls = try unsignedField(case, "max_metric_calls"),
        .reflection_minibatch_size = 2,
        .use_merge = try boolField(case, "use_merge"),
        .seed = @intCast(try signedField(case, "optimizer_seed")),
    };
    if (optimizer.compile(QAProgram, arena, ctx, .{}, trainset, .{ .valset = trainset })) |result| {
        const artifact = try dszig.state.dumpState(arena, &result.program);
        var scores: dszig.Array = .init(arena);
        try scores.ensureTotalCapacity(result.val_aggregate_scores.len);
        for (result.val_aggregate_scores) |score| scores.appendAssumeCapacity(.{ .float = score });
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 6);
        record.putAssumeCapacity("artifact", artifact);
        record.putAssumeCapacity("instructions", .{ .array = try stringMatrix(arena, result.candidates) });
        record.putAssumeCapacity("scores", .{ .array = scores });
        record.putAssumeCapacity("best_idx", .{ .integer = @intCast(result.best_idx) });
        record.putAssumeCapacity("total_metric_calls", .{ .integer = @intCast(result.total_metric_calls) });
        record.putAssumeCapacity("num_full_val_evals", .{ .integer = @intCast(result.num_full_val_evals) });
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
    }
}

fn runRandomSearch(workspace: *dszig.Workspace, arena: Allocator, case: Value, id: []const u8) !Value {
    var history: dszig.lm.History = .{ .arena = arena };
    var scripted: dszig.lm.ScriptedLM = .{ .responses = try completions(arena, case), .history = &history };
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
        return outcomeRow(arena, id, &scripted, .{ .value = .{ .object = record } });
    } else |err| {
        return outcomeRow(arena, id, &scripted, .{ .failure = errorName(err) });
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
    if (std.mem.eql(u8, kind, "copro")) return runCopro(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "mipro")) return runMipro(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "simba")) return runSimba(workspace, arena, case, id);
    if (std.mem.eql(u8, kind, "gepa")) return runGepa(workspace, arena, case, id);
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
    const module_code = receipt.object.get("module_code") orelse return error.InvalidReceipt;
    const reward_code = receipt.object.get("reward_code") orelse return error.InvalidReceipt;
    for (cases.array.items) |original_case| {
        var case = original_case;
        if (case == .object) {
            try case.object.put(arena, "module_code", module_code);
            try case.object.put(arena, "reward_code", reward_code);
        }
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
