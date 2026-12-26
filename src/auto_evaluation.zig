//! DSPy 3.5 `evaluate/auto_evaluation.py`: LLM-judged SemanticF1 and
//! CompleteAndGrounded metrics. The judges are ordinary ChainOfThought
//! modules, so their prompts and parsing reuse the proven adapter path.
//!
//! Upstream (DSPy 3.5.1): dspy/evaluate/auto_evaluation.py

const std = @import("std");
const Allocator = std.mem.Allocator;
const optimize = @import("optimize.zig");
const predict = @import("predict.zig");
const lm = @import("lm.zig");
const signature = @import("signature.zig");
const Record = @import("value.zig").Record;
const Value = @import("runtime_value.zig").Value;
const Array = @import("runtime_value.zig").Array;
const Example = optimize.Example;
const Trace = predict.Trace;

pub const Error = Allocator.Error || predict.Error || error{ MissingField, InvalidField };

pub const Score = union(enum) {
    score: f64,
    pass: bool,
};

const SemanticRecallPrecision = signature.Signature(struct {
    pub const instructions =
        "Compare a system's response to the ground truth to compute its recall and precision.\n" ++
        "If asked to reason, enumerate key ideas in each response, and whether they are present in the other response.";
    pub const Input = struct {
        question: []const u8,
        ground_truth: []const u8,
        system_response: []const u8,
    };
    pub const Output = struct {
        recall: f64,
        precision: f64,
    };
    pub const descriptions = .{
        .recall = "fraction (out of 1.0) of ground truth covered by the system response",
        .precision = "fraction (out of 1.0) of system response covered by the ground truth",
    };
});

const DecompositionalSemanticRecallPrecision = signature.Signature(struct {
    pub const instructions =
        "Compare a system's response to the ground truth to compute recall and precision of key ideas.\n" ++
        "You will first enumerate key ideas in each response, discuss their overlap, and then report recall and precision.";
    pub const Input = struct {
        question: []const u8,
        ground_truth: []const u8,
        system_response: []const u8,
    };
    pub const Output = struct {
        ground_truth_key_ideas: []const u8,
        system_response_key_ideas: []const u8,
        discussion: []const u8,
        recall: f64,
        precision: f64,
    };
    pub const descriptions = .{
        .ground_truth_key_ideas = "enumeration of key ideas in the ground truth",
        .system_response_key_ideas = "enumeration of key ideas in the system response",
        .discussion = "discussion of the overlap between ground truth and system response",
        .recall = "fraction (out of 1.0) of ground truth covered by the system response",
        .precision = "fraction (out of 1.0) of system response covered by the ground truth",
    };
});

const AnswerCompleteness = signature.Signature(struct {
    pub const instructions =
        "Estimate the completeness of a system's responses, against the ground truth.\n" ++
        "You will first enumerate key ideas in each response, discuss their overlap, and then report completeness.";
    pub const Input = struct {
        question: []const u8,
        ground_truth: []const u8,
        system_response: []const u8,
    };
    pub const Output = struct {
        ground_truth_key_ideas: []const u8,
        system_response_key_ideas: []const u8,
        discussion: []const u8,
        completeness: f64,
    };
    pub const descriptions = .{
        .ground_truth_key_ideas = "enumeration of key ideas in the ground truth",
        .system_response_key_ideas = "enumeration of key ideas in the system response",
        .discussion = "discussion of the overlap between ground truth and system response",
        .completeness = "fraction (out of 1.0) of ground truth covered by the system response",
    };
});

const AnswerGroundedness = signature.Signature(struct {
    pub const instructions =
        "Estimate the groundedness of a system's responses, against real retrieved documents written by people.\n" ++
        "You will first enumerate whatever non-trivial or check-worthy claims are made in the system response, and then\n" ++
        "discuss the extent to which some or all of them can be deduced from the retrieved context and basic commonsense.";
    pub const Input = struct {
        question: []const u8,
        retrieved_context: []const u8,
        system_response: []const u8,
    };
    pub const Output = struct {
        system_response_claims: []const u8,
        discussion: []const u8,
        groundedness: f64,
    };
    pub const descriptions = .{
        .system_response_claims = "enumeration of non-trivial or check-worthy claims in the system response",
        .discussion = "discussion of how supported the claims are by the retrieved context",
        .groundedness = "fraction (out of 1.0) of system response supported by the retrieved context",
    };
});

fn pythonClamp01(x: f64) f64 {
    // Python f1_score uses max(0.0, min(1.0, x)); NaN comparisons are false,
    // so NaN first clamps to 1.0.
    const low = if (x < 1.0) x else 1.0;
    return if (low > 0.0) low else 0.0;
}

pub fn f1Score(precision_input: f64, recall_input: f64) f64 {
    const precision = pythonClamp01(precision_input);
    const recall = pythonClamp01(recall_input);
    return if (precision + recall == 0) 0 else 2 * (precision * recall) / (precision + recall);
}

fn required(record: *const Record, name: []const u8) Error!Value {
    return record.get(name) orelse error.MissingField;
}

fn stringField(record: *const Record, name: []const u8) Error![]const u8 {
    const item = try required(record, name);
    if (item != .string) return error.InvalidField;
    return item.string;
}

/// DSPy's adapter formats a list of retrieved passages as numbered
/// corner-bracket lines even when the declared input annotation is str.
fn writeBlob(out: *std.Io.Writer.Allocating, blob: []const u8) error{OutOfMemory}!void {
    const simple = std.mem.indexOfScalar(u8, blob, '\n') == null and
        std.mem.indexOfScalar(u8, blob, '«') == null and
        std.mem.indexOfScalar(u8, blob, '»') == null;
    if (simple) {
        out.writer.print("«{s}»", .{blob}) catch return error.OutOfMemory;
        return;
    }
    out.writer.writeAll("«««\n    ") catch return error.OutOfMemory;
    for (blob) |byte| {
        out.writer.writeByte(byte) catch return error.OutOfMemory;
        if (byte == '\n') out.writer.writeAll("    ") catch return error.OutOfMemory;
    }
    out.writer.writeAll("\n»»»") catch return error.OutOfMemory;
}

fn retrievedContext(arena: Allocator, record: *const Record) Error![]const u8 {
    const item = try required(record, "context");
    if (item == .string) return item.string;
    if (item != .array) return error.InvalidField;
    if (item.array.items.len == 0) return "N/A";
    var out: std.Io.Writer.Allocating = .init(arena);
    errdefer out.deinit();
    for (item.array.items, 0..) |part, index| {
        if (part != .string) return error.InvalidField;
        if (index != 0) out.writer.writeByte('\n') catch return error.OutOfMemory;
        if (item.array.items.len != 1) {
            out.writer.print("[{d}] ", .{index + 1}) catch return error.OutOfMemory;
        }
        try writeBlob(&out, part.string);
    }
    return out.written();
}

fn questionTruthResponse(example: *const Example, prediction: *const Record) Error!struct { question: []const u8, truth: []const u8, response: []const u8 } {
    return .{
        .question = try stringField(&example.record, "question"),
        .truth = try stringField(&example.record, "response"),
        .response = try stringField(prediction, "response"),
    };
}

fn finish(score: f64, threshold: f64, trace: ?*const Trace) Score {
    return if (trace == null) .{ .score = score } else .{ .pass = score >= threshold };
}

fn SemanticF1Type(comptime decompositional: bool) type {
    const JudgeSignature = if (decompositional) DecompositionalSemanticRecallPrecision else SemanticRecallPrecision;
    return struct {
        const Self = @This();
        threshold: f64 = 0.66,
        module: predict.ChainOfThought(JudgeSignature) = .{},

        /// `SemanticF1.forward(example, pred, trace=None)`. The record form is
        /// the native evaluator boundary: `question`/`response` are required on
        /// example and `response` on prediction.
        pub fn forward(self: *const Self, ctx: predict.Context, example: *const Example, prediction: *const Record, trace: ?*const Trace) Error!Score {
            const inputs = try questionTruthResponse(example, prediction);
            const judged = try self.module.forward(ctx, .{
                .question = inputs.question,
                .ground_truth = inputs.truth,
                .system_response = inputs.response,
            });
            return finish(f1Score(judged.precision, judged.recall), self.threshold, trace);
        }
    };
}

/// Default non-decompositional metric, matching `SemanticF1()`.
pub const SemanticF1 = SemanticF1Type(false);
/// Statically typed form of `SemanticF1(decompositional=True)`.
pub const DecompositionalSemanticF1 = SemanticF1Type(true);

pub const CompleteAndGrounded = struct {
    threshold: f64 = 0.66,
    completeness_module: predict.ChainOfThought(AnswerCompleteness) = .{},
    groundedness_module: predict.ChainOfThought(AnswerGroundedness) = .{},

    /// `CompleteAndGrounded.forward(example, pred, trace=None)`. Prediction
    /// `context` may be a string or a list of strings; lists use DSPy's
    /// numbered retrieved-passage wire form.
    pub fn forward(self: *const CompleteAndGrounded, ctx: predict.Context, example: *const Example, prediction: *const Record, trace: ?*const Trace) Error!Score {
        const inputs = try questionTruthResponse(example, prediction);
        const completeness = try self.completeness_module.forward(ctx, .{
            .question = inputs.question,
            .ground_truth = inputs.truth,
            .system_response = inputs.response,
        });
        const groundedness = try self.groundedness_module.forward(ctx, .{
            .question = inputs.question,
            .retrieved_context = try retrievedContext(ctx.arena, prediction),
            .system_response = inputs.response,
        });
        return finish(f1Score(groundedness.groundedness, completeness.completeness), self.threshold, trace);
    }
};

test "auto-evaluation F1 clamping and score/pass behavior" {
    try std.testing.expectEqual(@as(f64, 0.0), f1Score(0, 0));
    try std.testing.expectEqual(@as(f64, 0.6666666666666666), f1Score(1.0, 0.5));
    try std.testing.expectEqual(@as(f64, 1.0), f1Score(std.math.nan(f64), std.math.nan(f64)));
    try std.testing.expectEqual(@as(f64, 0.0), f1Score(-std.math.inf(f64), -std.math.inf(f64)));

    var trace: Trace = .{ .arena = std.testing.allocator };
    try std.testing.expectEqual(Score{ .score = 0.25 }, finish(0.25, 0.66, null));
    try std.testing.expectEqual(Score{ .pass = true }, finish(0.66, 0.66, &trace));
    try std.testing.expectEqual(Score{ .pass = false }, finish(0.65, 0.66, &trace));
}

test "retrieved context list uses DSPy numbered passage form" {
    var memory: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var rows: Array = .init(arena);
    try rows.append(.{ .string = "alpha" });
    try rows.append(.{ .string = "beta" });
    var record: Record = .empty;
    try record.put(arena, "context", .{ .array = rows });
    try std.testing.expectEqualStrings("[1] «alpha»\n[2] «beta»", try retrievedContext(arena, &record));
}

fn testExample(arena: Allocator, question: []const u8, response: []const u8) !Example {
    var record: Record = .empty;
    try record.ensureTotalCapacity(arena, 2);
    record.putAssumeCapacity("question", .{ .string = question });
    record.putAssumeCapacity("response", .{ .string = response });
    return .{ .record = record, .input_keys = &.{"question"} };
}

fn testPrediction(arena: Allocator, response: []const u8, context: ?Value) !Record {
    var record: Record = .empty;
    try record.ensureTotalCapacity(arena, if (context == null) 1 else 2);
    record.putAssumeCapacity("response", .{ .string = response });
    if (context) |item| record.putAssumeCapacity("context", item);
    return record;
}

fn testContext(arena: Allocator, scripted: *lm.ScriptedLM) predict.Context {
    return .{
        .workspace = @import("workspace.zig").forTests(),
        .arena = arena,
        .lm = scripted.lm(),
    };
}

test "SemanticF1 invokes its ChainOfThought judge and combines precision recall" {
    var memory: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const responses = [_][]const u8{"<plan>r</plan><recall>0.5</recall><precision>1</precision>"};
    var history: lm.History = .{ .arena = arena };
    var scripted: lm.ScriptedLM = .{ .responses = &responses, .history = &history };
    const example = try testExample(arena, "q", "truth");
    var prediction = try testPrediction(arena, "resp", null);
    const metric: SemanticF1 = .{};
    const result = try metric.forward(testContext(arena, &scripted), &example, &prediction, null);
    try std.testing.expectEqual(Score{ .score = 0.6666666666666666 }, result);
    try std.testing.expectEqual(@as(usize, 1), history.requests.items.len);
    const request = history.requests.items[0];
    var saw_instructions = false;
    var saw_inputs = false;
    for (request.messages) |message| {
        const content = switch (message.content) {
            .text => |text| text,
            .parts => continue,
        };
        saw_instructions = saw_instructions or std.mem.indexOf(u8, content, "Compare a system's response to the ground truth") != null;
        saw_inputs = saw_inputs or (std.mem.indexOf(u8, content, "<question>\nq\n</question>") != null and
            std.mem.indexOf(u8, content, "<ground_truth>\ntruth\n</ground_truth>") != null and
            std.mem.indexOf(u8, content, "<system_response>\nresp\n</system_response>") != null);
    }
    try std.testing.expect(saw_instructions);
    try std.testing.expect(saw_inputs);
}

test "CompleteAndGrounded invokes completeness then groundedness judges" {
    var memory: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const responses = [_][]const u8{
        "<plan>c</plan><ground_truth_key_ideas>g</ground_truth_key_ideas><system_response_key_ideas>s</system_response_key_ideas><discussion>d</discussion><completeness>0.5</completeness>",
        "<plan>g</plan><system_response_claims>c</system_response_claims><discussion>d</discussion><groundedness>1</groundedness>",
    };
    var history: lm.History = .{ .arena = arena };
    var scripted: lm.ScriptedLM = .{ .responses = &responses, .history = &history };
    const example = try testExample(arena, "q", "truth");
    var rows: Array = .init(arena);
    try rows.append(.{ .string = "alpha" });
    try rows.append(.{ .string = "beta" });
    var prediction = try testPrediction(arena, "resp", .{ .array = rows });
    const metric: CompleteAndGrounded = .{};
    var trace: Trace = .{ .arena = arena };
    const result = try metric.forward(testContext(arena, &scripted), &example, &prediction, &trace);
    try std.testing.expectEqual(Score{ .pass = true }, result);
    try std.testing.expectEqual(@as(usize, 2), history.requests.items.len);
    const grounded = history.requests.items[1];
    var saw_context = false;
    for (grounded.messages) |message| {
        const content = switch (message.content) {
            .text => |text| text,
            .parts => continue,
        };
        saw_context = saw_context or std.mem.indexOf(u8, content, "<retrieved_context>\n[1] «alpha»\n[2] «beta»\n</retrieved_context>") != null;
    }
    try std.testing.expect(saw_context);
}
