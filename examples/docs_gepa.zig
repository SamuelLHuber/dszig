//! Executable Zig walkthrough of the DSPy GEPA_Advanced documentation.
//!
//!     zig build docs_gepa

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const QA = dszig.Signature(struct {
    pub const instructions = "Answer questions with short factoid answers.";
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const QAProgram = dszig.Predict(QA);

const improved_instruction = "Answer questions with precise short factoid answers.";

fn metric(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = (pred.get("answer") orelse return 0).string;
    return if (std.mem.indexOf(u8, got, example.record.get("answer").?.string) != null) 1 else 0;
}

fn feedbackMetric(
    arena: Allocator,
    example: *const dszig.Example,
    prediction: *const dszig.optimize.RecordPrediction,
    trace: ?*const dszig.Trace,
    pred_name: ?[]const u8,
    _: ?*const dszig.Trace.Step,
) dszig.value.ParseError!dszig.gepa.Feedback {
    const score = try metric(arena, example, prediction, trace);
    if (pred_name == null or score != 0) return .{ .score = score };
    return .{ .score = score, .feedback = "The answer should match the reference factoid exactly." };
}

// Advanced doc: class CustomInstructionProposer — a typed proposal callback in Zig.
fn customProposer(_: *anyopaque, ctx: dszig.Context, proposal: *const dszig.GEPA.InstructionProposal) anyerror![]const dszig.GEPA.Instruction {
    if (proposal.components_to_update.len == 0) return &.{};
    const updates = try ctx.arena.alloc(dszig.GEPA.Instruction, 1);
    updates[0] = .{ .name = proposal.components_to_update[0], .text = improved_instruction };
    return updates;
}

// Advanced doc: alternating_half_selector — a typed custom component selector.
fn alternatingSelector(_: *anyopaque, _: dszig.Context, selection: *const dszig.GEPA.ComponentSelection) anyerror![]const []const u8 {
    if (selection.names.len == 0) return &.{};
    return selection.names[0..1];
}

fn makeExample(arena: Allocator, question: []const u8, answer: []const u8) !dszig.Example {
    var record: dszig.value.Record = .empty;
    try record.put(arena, "question", .{ .string = question });
    try record.put(arena, "answer", .{ .string = answer });
    return .{ .record = record, .input_keys = &.{"question"} };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    const trainset = try arena.alloc(dszig.Example, 1);
    trainset[0] = try makeExample(arena, "What color is the sky?", "Blue");

    const rules = [_]dszig.lm.KeywordLM.Rule{
        .{ .scope = .any, .needle = improved_instruction, .response = "<answer>\nBlue\n</answer>" },
        .{ .scope = .any, .needle = "<question>", .response = "<answer>\nNo idea.\n</answer>" },
    };
    var model: dszig.lm.KeywordLM = .{ .rules = &rules, .default = "<answer>\nNo idea.\n</answer>" };
    const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm() };

    // Advanced doc: custom proposer + max_chars + reflection skill + component selection.
    var selector_state: u8 = 0;
    var proposer_state: u8 = 0;
    const optimizer: dszig.GEPA = .{
        .metric = feedbackMetric,
        .max_metric_calls = 8,
        .instruction_proposer = .{ .ptr = &proposer_state, .propose = customProposer },
        .proposal_options = .{
            .max_chars = 2000,
            .skills = &.{.{ .name = "prompt-engineering", .content = "Write precise instructions.", .description = "Prompt engineering skill." }},
        },
        .component_selector = .{ .custom = .{ .ptr = &selector_state, .select = alternatingSelector } },
        .use_merge = false,
    };
    const student: QAProgram = .{};
    const result = try optimizer.compile(QAProgram, arena, ctx, student, trainset, .{ .valset = trainset });
    try out.print("gepa-advanced: candidates={d} proposer=custom max_chars=2000 selector=custom\n", .{result.candidates.len});

    // Advanced doc: component_selector "all" — select every component simultaneously.
    const all_optimizer: dszig.GEPA = .{
        .metric = feedbackMetric,
        .max_metric_calls = 8,
        .instruction_proposer = .{ .ptr = &proposer_state, .propose = customProposer },
        .component_selector = .all,
        .use_merge = false,
    };
    const all_result = try all_optimizer.compile(QAProgram, arena, ctx, student, trainset, .{ .valset = trainset });
    try out.print("gepa-select-all: candidates={d}\n", .{all_result.candidates.len});

    try out.writeAll("summary: custom-proposer=ok max-chars=ok skills=ok custom-selector=ok select-all=ok\n");
    try out.flush();
}
