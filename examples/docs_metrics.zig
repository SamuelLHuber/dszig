//! Executable Zig walkthrough of the DSPy evaluation metrics documentation.
//!
//!     zig build docs_metrics

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

var workspace_buffer: [2 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const AssessSig = dszig.Signature(struct {
    pub const Input = struct { assessed_text: []const u8, assessment_question: []const u8 };
    pub const Output = struct { assessment_answer: []const u8 };
});

fn validateAnswer(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = (pred.get("answer") orelse return 0).string;
    const want = example.record.get("answer").?.string;
    var lower_buf: [256]u8 = undefined;
    if (got.len > lower_buf.len) return 0;
    const lower = std.ascii.lowerString(&lower_buf, got);
    return if (std.ascii.eqlIgnoreCase(lower, want)) 1 else 0;
}

fn makeExample(arena: Allocator, question: []const u8, answer: []const u8) !dszig.Example {
    var record: dszig.value.Record = .empty;
    try record.put(arena, "question", .{ .string = question });
    try record.put(arena, "answer", .{ .string = answer });
    return .{ .record = record, .input_keys = &.{"question"} };
}

// LLM-judged metric: the judge LM rides in file scope because DSPy metric
// signatures receive (example, pred, trace) and no program context — the same
// shape as Python, where the judge is captured by closure.
var judge_model: dszig.lm.ScriptedLM = .{ .responses = &.{} };

fn llmJudgedMetric(arena: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const tweet = (pred.get("answer") orelse return 0).string;
    const correct_question = try std.fmt.allocPrint(arena, "The text should answer `{s}` with `{s}`. Does it?", .{ example.record.get("question").?.string, example.record.get("answer").?.string });
    const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = judge_model.lm(), .adapter = .xml, .json_fallback = false };
    const judge: dszig.Predict(AssessSig) = .{};
    const assessment = judge.forward(ctx, .{ .assessed_text = tweet, .assessment_question = correct_question }) catch return 0;
    return if (std.ascii.eqlIgnoreCase(assessment.assessment_answer, "yes")) 1 else 0;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    // --- Simple custom metric + manual scoring loop --------------------------------
    // Docs: validate_answer(example, pred, trace=None); scores loop over devset
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nBlue\n</answer>",
            "<answer>\nBlue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const devset = try arena.alloc(dszig.Example, 2);
        devset[0] = try makeExample(arena, "What color is the sky?", "blue");
        devset[1] = try makeExample(arena, "What color is the sky at noon?", "blue");
        var program: dszig.Predict(QA) = .{};
        var correct: usize = 0;
        for (devset) |*ex| {
            const output = try dszig.call(&program, ctx, .{ .question = ex.record.get("question").?.string });
            var record: dszig.value.Record = .empty;
            try record.put(arena, "answer", .{ .string = output.fields().answer });
            const prediction: dszig.optimize.RecordPrediction = try dszig.optimize.RecordPrediction.init(arena, record);
            const score = try validateAnswer(arena, ex, &prediction, null);
            if (score == 1) correct += 1;
        }
        try out.print("custom-metric: correct={d}/{d}\n", .{ correct, devset.len });
    }

    // --- Evaluate with num_threads --------------------------------------------------
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nblue\n</answer>",
            "<answer>\nblue\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const devset = try arena.alloc(dszig.Example, 2);
        devset[0] = try makeExample(arena, "q1", "blue");
        devset[1] = try makeExample(arena, "q2", "blue");
        var program: dszig.Predict(QA) = .{};
        const result = try dszig.optimize.evaluate(dszig.Predict(QA), ctx, &program, devset, validateAnswer, 1);
        try out.print("evaluate: score={d:.1}%\n", .{result.score});
    }

    // --- LLM-judged metric -------------------------------------------------------------
    // Docs: class Assess(dspy.Signature) judge inside metric()
    {
        judge_model = .{ .responses = &.{
            "<answer>\nParis is the capital\n</answer>",
            "<assessment_answer>\nyes\n</assessment_answer>",
        } };
        const devset = try arena.alloc(dszig.Example, 1);
        devset[0] = try makeExample(arena, "What is the capital of France?", "Paris");
        const eval_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = judge_model.lm(), .adapter = .xml, .json_fallback = false };
        var program: dszig.Predict(QA) = .{};
        const result = try dszig.optimize.evaluate(dszig.Predict(QA), eval_ctx, &program, devset, llmJudgedMetric, 1);
        try out.print("llm-judged-metric: score={d:.1}%\n", .{result.score});
    }

    try out.writeAll("summary: custom-metric=ok evaluate=ok llm-judged-metric=ok\n");
    try out.flush();
}
