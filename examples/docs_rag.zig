//! Executable Zig walkthrough of the DSPy RAG tutorial.
//!
//!     zig build docs_rag

const std = @import("std");
const dszig = @import("dszig");
const rag = @import("rag_program");
const Allocator = std.mem.Allocator;

var workspace_buffer: [8 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    var keyword = rag.keywordLM();
    const ctx: dszig.Context = .{
        .arena = arena,
        .workspace = &workspace,
        .lm = keyword.lm(),
        .retriever = rag.corpus.retriever(),
    };

    // --- Zero-shot Predict and ChainOfThought ----------------------------------
    // Tutorial cells 2/4: qa = dspy.Predict('question -> response'); cot over retrieval.
    {
        var history: dszig.lm.History = .{ .arena = arena };
        var tracked: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nParis\n</answer>",
            "<plan>\nThe context states Paris is the capital.\n</plan>\n\n<answer>\nParis\n</answer>",
        }, .history = &history };
        const plain_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = tracked.lm(), .adapter = .xml, .json_fallback = false };
        const qa: dszig.Predict(rag.QA) = .{};
        const direct = try qa.forward(plain_ctx, .{ .context = &.{"Paris is the capital of France."}, .question = "What is the capital of France?" });
        try out.print("zeroshot-predict: response='{s}'\n", .{direct.answer});
        const cot: dszig.ChainOfThought(rag.QA) = .{};
        const reasoned = try cot.forward(plain_ctx, .{ .context = &.{"Paris is the capital of France."}, .question = "What is the capital of France?" });
        try out.flush();
        try out.print("zeroshot-cot: response='{s}'\n", .{reasoned.answer});
        // inspect_history: typed History inspection rather than a global print hook.
        try out.print("inspect-history: calls={d}\n", .{history.requests.items.len});
    }

    // --- Dataset rows ------------------------------------------------------------
    // Tutorial cells 5-8: load examples, split into train/dev.
    {
        const trainset = try rag.trainset(arena);
        const train_len = trainset.len - 2;
        const train = trainset[0..train_len];
        const dev = trainset[train_len..];
        try out.print("dataset: train={d} dev={d} first_question='{s}'\n", .{ train.len, dev.len, train[0].record.get("question").?.string });
    }

    // --- SemanticF1 ----------------------------------------------------------------
    // Tutorial cell 9: from dspy.evaluate import SemanticF1 as the judge metric.
    {
        var judge: dszig.lm.ScriptedLM = .{ .responses = &.{"<plan>x</plan><recall>1.0</recall><precision>1.0</precision>"} };
        const judge_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = judge.lm(), .adapter = .xml, .json_fallback = false };
        var record: dszig.value.Record = .empty;
        try record.put(arena, "question", .{ .string = "What is the capital of France?" });
        try record.put(arena, "response", .{ .string = "Paris" });
        const example: dszig.Example = .{ .record = record, .input_keys = &.{"question"} };
        var pred_record: dszig.value.Record = .empty;
        try pred_record.put(arena, "response", .{ .string = "Paris" });
        const metric: dszig.SemanticF1 = .{};
        const score = try metric.forward(judge_ctx, &example, &pred_record, null);
        try out.flush();
        try out.print("semantic-f1: score={d}\n", .{switch (score) {
            .score => |s| s,
            .pass => |p| if (p) @as(f64, 1) else 0,
        }});
    }

    // --- Document truncation ----------------------------------------------------------
    // Tutorial cell 14: max_characters truncation of retrieved documents.
    {
        const max_characters = 10;
        const document = "Paris is the capital of France.";
        const truncated = document[0..@min(max_characters, document.len)];
        try out.print("truncation: max_characters={d} result='{s}'\n", .{ max_characters, truncated });
    }

    // --- RAG module + evaluator ---------------------------------------------------------
    // Tutorial cells 11/15/16/18: class RAG(dspy.Module), evaluate(RAG()).
    {
        const trainset = try rag.trainset(arena);
        var program: rag.RAG = .{};
        const baseline = try dszig.optimize.evaluate(rag.RAG, ctx, &program, trainset, rag.keywordMetric, 1);
        try out.flush();
        try out.print("rag-module: baseline={d:.1}%\n", .{baseline.score});
    }

    // --- MIPROv2 optimization --------------------------------------------------------------
    // Tutorial cell 19: tp = dspy.MIPROv2(metric=metric, auto="medium"); optimized compile.
    {
        const proposal_rules = [_]dszig.lm.KeywordLM.Rule{
            .{ .needle = "proposed_instruction", .scope = .any, .response = "<proposed_instruction>\nAnswer questions with short factoid answers.\n</proposed_instruction>" },
        } ++ rag.rules;
        var mipro_model: dszig.lm.KeywordLM = .{ .rules = &proposal_rules, .default = "<plan>\nNo idea.\n</plan>\n\n<answer>\nunknown\n</answer>" };
        const mipro_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = mipro_model.lm(), .retriever = rag.corpus.retriever() };
        const trainset = try rag.trainset(arena);
        const optimizer: dszig.MIPROv2 = .{
            .metric = rag.keywordMetric,
            .auto = null,
            .num_candidates = 2,
            .max_bootstrapped_demos = 1,
            .max_labeled_demos = 1,
        };
        const student: rag.RAG = .{};
        const compiled = try optimizer.compile(rag.RAG, arena, mipro_ctx, null, student, null, trainset, .{
            .valset = trainset,
            .num_trials = 2,
            .minibatch_size = 2,
        });
        const optimized = try dszig.optimize.evaluate(rag.RAG, ctx, &compiled.program, trainset, rag.keywordMetric, 1);
        try out.flush();
        try out.print("mipro: candidates={d} optimized={d:.1}%\n", .{ compiled.instruction_candidates.len, optimized.score });

        // --- Saving the optimized program (cell 24) -----------------------------------------
        const artifact = try dszig.state.saveAlloc(arena, &compiled.program);
        try out.print("save: bytes={d}\n", .{artifact.len});
    }

    // --- Cost tracking --------------------------------------------------------------------------
    // Tutorial cell 23: sum([x['cost'] for x in lm.history]) — represented through typed usage.
    {
        try out.writeAll("cost-tracking: represented through typed usage tracking in the modules example\n");
    }

    try out.writeAll("summary: zeroshot=ok inspect-history=ok dataset=ok semantic-f1=ok truncation=ok rag-module=ok mipro=ok save=ok\n");
    try out.flush();
}
