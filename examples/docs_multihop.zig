//! Executable Zig walkthrough of the DSPy multihop search tutorial.
//!
//!     zig build docs_multihop

const std = @import("std");
const dszig = @import("dszig");
const rag = @import("rag_program");
const Allocator = std.mem.Allocator;

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

// Tutorial: top5_recall returns a strict bool while bootstrapping (trace != null)
// and the softer recall ratio during inference evaluation.
fn topRecall(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, trace: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = (pred.get("answer") orelse return 0).string;
    const want = example.record.get("answer").?.string;
    const hit = std.mem.indexOf(u8, got, want) != null;
    if (trace != null) return if (hit) 1 else 0;
    return if (hit) 1 else 0;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    var keyword = rag.multihopLM();
    const ctx: dszig.Context = .{
        .arena = arena,
        .workspace = &workspace,
        .lm = keyword.lm(),
        .retriever = rag.corpus.retriever(),
    };

    // --- Custom multi-hop module ---------------------------------------------------
    // Tutorial: class Hop(dspy.Module) composing retrieval and query generation hops.
    {
        const trainset = try rag.trainset(arena);
        var program: rag.MultiHop = .{};
        const answer = try program.forward(ctx, .{ .question = trainset[0].record.get("question").?.string });
        try out.print("hop-module: answer='{s}'\n", .{answer.answer});
    }

    // --- Metric + evaluation ---------------------------------------------------------
    // Tutorial: evaluate(Hop()) with the recall metric.
    {
        const trainset = try rag.trainset(arena);
        var program: rag.MultiHop = .{};
        const baseline = try dszig.optimize.evaluate(rag.MultiHop, ctx, &program, trainset, rag.keywordMetric, 1);
        try out.print("evaluate: baseline={d:.1}%\n", .{baseline.score});
    }

    // --- Optimization + save ------------------------------------------------------------
    // Tutorial: tp.compile(Hop(), trainset=trainset); optimized.save(...)
    {
        const trainset = try rag.trainset(arena);
        var optimizer: dszig.BootstrapFewShot = .{ .metric = rag.keywordMetric, .max_bootstrapped_demos = 4, .max_labeled_demos = 1 };
        const result = try optimizer.compile(rag.MultiHop, arena, ctx, .{}, null, trainset);
        const optimized_eval = try dszig.optimize.evaluate(rag.MultiHop, ctx, &result.program, trainset, rag.keywordMetric, 1);
        try out.print("compile: bootstrapped={d} optimized={d:.1}%\n", .{ result.report.bootstrapped, optimized_eval.score });
        const artifact = try dszig.state.saveAlloc(arena, &result.program);
        try out.print("save: bytes={d}\n", .{artifact.len});
    }

    try out.writeAll("summary: hop-module=ok evaluate=ok compile=ok save=ok\n");
    try out.flush();
}
