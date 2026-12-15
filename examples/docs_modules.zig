//! Executable Zig walkthrough of the DSPy modules documentation.
//!
//!     zig build docs_modules

const std = @import("std");
const dszig = @import("dszig");

var workspace_buffer: [2 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const Sentiment = dszig.Signature(struct {
    pub const Input = struct { sentence: []const u8 };
    pub const Output = struct { sentiment: bool };
});
const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});
const MathQA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: f64 };
});
const RAG = dszig.Signature(struct {
    pub const Input = struct { context: []const []const u8, question: []const u8 };
    pub const Output = struct { response: []const u8 };
});
const ClassLabel = enum { positive, negative, neutral };
const Classify = dszig.Signature(struct {
    pub const instructions = "Classify sentiment of a given sentence.";
    pub const Input = struct { sentence: []const u8 };
    pub const Output = struct { sentiment: ClassLabel, confidence: f64 };
});
const Entity = struct { entity: []const u8, type: []const u8 };
const ExtractEntities = dszig.Signature(struct {
    pub const Input = struct { text: []const u8 };
    pub const Output = struct {
        title: []const u8,
        headings: []const []const u8,
        entities_and_metadata: []const Entity,
    };
});
const QuerySig = dszig.Signature(struct {
    pub const Input = struct { claim: []const u8, notes: []const []const u8 };
    pub const Output = struct { query: []const u8 };
});
const NotesSig = dszig.Signature(struct {
    pub const Input = struct { claim: []const u8, notes: []const []const u8, context: []const []const u8 };
    pub const Output = struct { new_notes: []const []const u8, titles: []const []const u8 };
});
const ScoreSig = dszig.Signature(struct {
    pub const Input = struct { question: []const u8, answer_text: []const u8 };
    pub const Output = struct { score: []const u8 };
});

fn searchStatic(arena: std.mem.Allocator, query: []const u8, k: usize) ![]const []const u8 {
    _ = query;
    const docs = try arena.alloc([]const u8, k);
    docs[0] = "David Gregory inherited Kinnairdy Castle in 1664.";
    if (k > 1) docs[1] = "David Gregory was a Scottish physician and inventor.";
    if (k > 2) docs[2] = "Kinnairdy Castle is associated with the Gregory family.";
    for (3..k) |index| docs[index] = docs[index % 3];
    return docs;
}

const HopOutput = struct { notes: []const []const u8, titles: []const []const u8 };
const Hop = struct {
    num_docs: usize = 10,
    num_hops: usize = 4,
    generate_query: dszig.ChainOfThought(QuerySig) = .{},
    append_notes: dszig.ChainOfThought(NotesSig) = .{},
    compiled: bool = false,

    pub const Input = struct { claim: []const u8 };
    pub const Output = HopOutput;

    pub fn forward(self: *const Hop, ctx: dszig.Context, input: Input) !Output {
        var notes: std.ArrayList([]const u8) = .empty;
        var titles: std.ArrayList([]const u8) = .empty;
        for (0..self.num_hops) |_| {
            const query = try dszig.call(&self.generate_query, ctx, .{ .claim = input.claim, .notes = notes.items });
            const context = try searchStatic(ctx.arena, query.fields().query, self.num_docs);
            const prediction = try dszig.call(&self.append_notes, ctx, .{ .claim = input.claim, .notes = notes.items, .context = context });
            for (prediction.fields().new_notes) |note| try notes.append(ctx.arena, note);
            for (prediction.fields().titles) |title| {
                var seen = false;
                for (titles.items) |old| seen = seen or std.mem.eql(u8, old, title);
                if (!seen) try titles.append(ctx.arena, title);
            }
        }
        return .{ .notes = notes.items, .titles = titles.items };
    }
};

const UsageProgram = struct {
    predict1: dszig.ChainOfThought(QA) = .{},
    predict2: dszig.ChainOfThought(ScoreSig) = .{},
    compiled: bool = false,

    pub const Input = struct { question: []const u8 };
    pub const Output = dszig.Prediction(dszig.ChainOfThought(ScoreSig).Output);

    pub fn forward(self: *const UsageProgram, ctx: dszig.Context, input: Input) !Output {
        const answer = try dszig.call(&self.predict1, ctx, .{ .question = input.question });
        const score = try dszig.call(&self.predict2, ctx, .{ .question = input.question, .answer_text = answer.fields().answer });
        return score;
    }
};

fn promptTokens(arena: std.mem.Allocator, usage_value: ?dszig.usage_tracker.Graph.Value) !i64 {
    const graph_usage = usage_value orelse return 0;
    const total = try dszig.usage_tracker.Graph.toValue(arena, graph_usage);
    const scripted = total.object.get("usage-script") orelse return 0;
    if (scripted != .object) return 0;
    const prompt = scripted.object.get("prompt_tokens") orelse return 0;
    return if (prompt == .integer) prompt.integer else 0;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [16384]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    var basic_model: dszig.lm.ScriptedLM = .{ .responses = &.{
        "<sentiment>\ntrue\n</sentiment>",
        "<plan>\nColBERT combines efficient retrieval with strong effectiveness.\n</plan>\n\n<answer>\nOne great thing about the ColBERT retrieval model is its superior efficiency and effectiveness compared to other models.\n</answer>",
    } };
    const basic_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = basic_model.lm() };
    var classify_predict: dszig.Predict(Sentiment) = .{};
    const basic = try dszig.call(&classify_predict, basic_ctx, .{ .sentence = "it's a charming and often affecting journey." });
    try out.print("predict-module: {}\n", .{basic.fields().sentiment});
    var cot_predict: dszig.ChainOfThought(QA) = .{};
    const cot = try dszig.call(&cot_predict, basic_ctx, .{ .question = "What's something great about the ColBERT retrieval model?" });
    try out.print("cot-module-answer: {s}\n", .{cot.fields().answer});
    try out.print("cot-module-reasoning: {s}\n", .{if (cot.fields().reasoning) |r| r.content else ""});

    var math_model: dszig.lm.ScriptedLM = .{ .responses = &.{"<plan>\nOnly (1, 1) among 36 outcomes sums to two.\n</plan>\n\n<answer>\n0.0277776\n</answer>"} };
    const math_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = math_model.lm() };
    var math: dszig.ChainOfThought(MathQA) = .{};
    const math_result = try dszig.call(&math, math_ctx, .{ .question = "Two dice are tossed. What is the probability that the sum equals two?" });
    try out.print("math-module: {d:.7}\n", .{math_result.fields().answer});

    var rag_model: dszig.lm.ScriptedLM = .{ .responses = &.{"<plan>\nThe context says David Gregory inherited Kinnairdy Castle.\n</plan>\n\n<response>\nKinnairdy Castle\n</response>"} };
    const rag_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = rag_model.lm() };
    var rag: dszig.ChainOfThought(RAG) = .{};
    const question = "What's the name of the castle that David Gregory inherited?";
    const rag_result = try dszig.call(&rag, rag_ctx, .{ .context = try searchStatic(arena, question, 3), .question = question });
    try out.print("rag-module: {s}\n", .{rag_result.fields().response});

    var class_model: dszig.lm.ScriptedLM = .{ .responses = &.{"<sentiment>\npositive\n</sentiment>\n\n<confidence>\n0.75\n</confidence>"} };
    const class_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = class_model.lm() };
    var classify_class: dszig.Predict(Classify) = .{};
    const class_result = try dszig.call(&classify_class, class_ctx, .{ .sentence = "This book was super fun to read, though not the last chapter." });
    try out.print("classification-module: {s} confidence={d:.2}\n", .{ @tagName(class_result.fields().sentiment), class_result.fields().confidence });

    var extract_model: dszig.lm.ScriptedLM = .{ .responses = &.{
        "<title>\nApple Unveils iPhone 14\n</title>\n\n<headings><item>Introduction</item><item>Key Features</item><item>CEO's Statement</item></headings>\n\n<entities_and_metadata><item><entity>Apple Inc.</entity><type>Organization</type></item><item><entity>iPhone 14</entity><type>Product</type></item><item><entity>Tim Cook</entity><type>Person</type></item></entities_and_metadata>",
    } };
    const extract_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = extract_model.lm() };
    var extractor: dszig.Predict(ExtractEntities) = .{};
    const extracted = try dszig.call(&extractor, extract_ctx, .{ .text = "Apple Inc. announced its latest iPhone 14 today. The CEO, Tim Cook, highlighted its new features in a press release." });
    try out.print("extraction-module: {s} headings={d} entities={d} first={s}/{s}\n", .{
        extracted.fields().title,
        extracted.fields().headings.len,
        extracted.fields().entities_and_metadata.len,
        extracted.fields().entities_and_metadata[0].entity,
        extracted.fields().entities_and_metadata[0].type,
    });

    var hop_model: dszig.lm.ScriptedLM = .{ .responses = &.{
        "<plan>\nSearch for Stephen Curry three-point records.\n</plan>\n\n<query>\nStephen Curry three point records\n</query>",
        "<plan>\nExtract the most relevant note and title.\n</plan>\n\n<new_notes><item>Stephen Curry holds the NBA career three-point record.</item></new_notes>\n\n<titles><item>Stephen Curry</item></titles>",
        "<plan>\nSearch for supporting context.\n</plan>\n\n<query>\nStephen Curry career threes\n</query>",
        "<plan>\nExtract the same canonical title once.\n</plan>\n\n<new_notes><item>He passed Ray Allen in 2021.</item></new_notes>\n\n<titles><item>Stephen Curry</item></titles>",
        "<plan>\nSearch for final confirmation.\n</plan>\n\n<query>\nStephen Curry Ray Allen 2021\n</query>",
        "<plan>\nNo additional title is needed.\n</plan>\n\n<new_notes><item>The record continued to grow afterward.</item></new_notes>\n\n<titles><item>Stephen Curry</item></titles>",
        "<plan>\nFinish the evidence loop.\n</plan>\n\n<query>\nStephen Curry three pointers total\n</query>",
        "<plan>\nFinish with the canonical title.\n</plan>\n\n<new_notes><item>The claim is supported by the record.</item></new_notes>\n\n<titles><item>Stephen Curry</item></titles>",
    } };
    const hop_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = hop_model.lm() };
    var hop: Hop = .{};
    const hop_result = try dszig.call(&hop, hop_ctx, .{ .claim = "Stephen Curry is the best 3 pointer shooter ever in the human history" });
    try out.print("custom-hop-module: notes={d} titles={d} first_title={s}\n", .{ hop_result.fields().notes.len, hop_result.fields().titles.len, hop_result.fields().titles[0] });

    const one_usage: dszig.lm.ResponseMetadata = .{ .usage = .{ .input_tokens = .{ .integer = 100 }, .output_tokens = .{ .integer = 20 } } };
    var usage_model: dszig.lm.ScriptedLM = .{
        .model = "usage-script",
        .responses = &.{
            "<plan>\nParis is the capital.\n</plan>\n\n<answer>\nParis\n</answer>",
            "<plan>\nThe answer is correct.\n</plan>\n\n<score>\ncorrect\n</score>",
        },
        .metadata = &.{ one_usage, one_usage },
    };
    var storage: dszig.usage_tracker.Storage = .{ .arena = arena, .io = init.io };
    var cached_usage_lm: dszig.CachedLM = .{ .gpa = init.gpa, .inner = usage_model.lm() };
    defer cached_usage_lm.deinit();
    var usage_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = cached_usage_lm.lm() };
    usage_ctx.track_usage = .{ .storage = &storage, .limits = .{ .models = 2, .entries = 8 } };
    var usage_program: UsageProgram = .{};
    const usage_output = try dszig.call(&usage_program, usage_ctx, .{ .question = "What is the capital of France?" });
    try out.print("usage-tracking: output={s} usage-attached={} prompt_tokens={d}\n", .{ usage_output.fields().score, usage_output.getLMUsage() != null, try promptTokens(arena, usage_output.getLMUsage()) });
    try out.writeAll("usage-tracking-note: represented with explicit typed UsageTracker totals; the docs' answer->answer signature is rejected by DSPy itself as duplicate input/output\n");
    const cached_output = try dszig.call(&usage_program, usage_ctx, .{ .question = "What is the capital of France?" });
    try out.print("cache-usage: first_prompt_tokens={d} second_prompt_tokens={d} cache_hits={d} output={s}\n", .{
        try promptTokens(arena, usage_output.getLMUsage()),
        try promptTokens(arena, cached_output.getLMUsage()),
        cached_usage_lm.hits,
        cached_output.fields().score,
    });

    try out.writeAll("summary: predict=ok cot=ok math=ok rag=ok classification=ok extraction=ok custom-module=ok usage-represented=ok\n");
    try out.flush();
}
