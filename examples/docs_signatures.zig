//! Executable Zig walkthrough of the DSPy signatures documentation.
//! Deterministic responses keep every example offline while preserving the
//! same inputs, outputs, types, defaults, and adapter behavior.
//!
//!     zig build docs_signatures

const std = @import("std");
const dszig = @import("dszig");

var workspace_buffer: [1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const Toxicity = dszig.Signature(struct {
    pub const instructions = "Mark as 'toxic' if the comment includes insults, harassment, or sarcastic derogatory remarks.";
    pub const Input = struct { comment: []const u8 };
    pub const Output = struct { toxic: bool };
});

const Sentiment = dszig.Signature(struct {
    pub const Input = struct { sentence: []const u8 };
    pub const Output = struct { sentiment: bool };
});

const Summarize = dszig.Signature(struct {
    pub const Input = struct { document: []const u8 };
    pub const Output = struct { summary: []const u8 };
});

const EmotionKind = enum { sadness, joy, love, anger, fear, surprise };
const Emotion = dszig.Signature(struct {
    pub const instructions = "Classify emotion.";
    pub const Input = struct { sentence: []const u8 };
    pub const Output = struct { sentiment: EmotionKind };
});

const CheckCitationFaithfulness = dszig.Signature(struct {
    pub const instructions = "Verify that the text is based on the provided context.";
    pub const Input = struct { context: []const u8, text: []const u8 };
    pub const Output = struct { faithfulness: bool, evidence: dszig.ObjectMap };
    pub const descriptions = .{
        .context = "facts here are assumed to be true",
        .evidence = "Supporting evidence for claims",
    };
});

const DogPicture = dszig.Signature(struct {
    pub const instructions = "Output the dog breed of the dog in the image.";
    pub const Input = struct { image_1: dszig.Image };
    pub const Output = struct { answer: []const u8 };
    pub const descriptions = .{
        .image_1 = "An image of a dog",
        .answer = "The dog breed of the dog in the image",
    };
});

const QueryResult = struct {
    text: []const u8,
    score: f64,
};
const CustomResult = dszig.Signature(struct {
    pub const Input = struct { query: []const u8 };
    pub const Output = struct { result: QueryResult };
});
const MyContainer = struct {
    pub const Query = struct { text: []const u8 };
    pub const Score = struct { score: f64 };
};
const NestedCustom = dszig.Signature(struct {
    pub const Input = struct { query: MyContainer.Query };
    pub const Output = struct { score: MyContainer.Score };
});

const MathSignature = dszig.Signature(struct {
    pub const instructions = "Perform a mathematical operation.";
    pub const Input = struct { number: i64 };
    pub const Output = struct { result: []const u8 };
});

const Extract = dszig.Signature(struct {
    pub const instructions = "Extract structured information from text.";
    pub const Input = struct { text: []const u8 };
    pub const Output = struct {
        title: []const u8,
        note: ?[]const u8 = "No note",
        tags: []const []const u8 = &.{},
        subtitle: ?[]const u8 = null,
    };
});

const xsum_document = "The 21-year-old made seven appearances for the Hammers and netted his only goal for them in a Europa League qualification round match against Andorran side FC Lustrains last season. Lee had two loan spells in League One last term, with Blackpool and then Colchester United. He scored twice for the U's but was unable to save them from relegation. The length of Lee's contract with the promoted Tykes has not been revealed. Find all the latest football transfers on our dedicated page.";

const responses = [_][]const u8{
    "<toxic>\nfalse\n</toxic>",
    "<sentiment>\ntrue\n</sentiment>",
    "<plan>\nWe need to highlight Lee's performance, loan spells, and undisclosed contract length.\n</plan>\n\n<summary>\nThe 21-year-old Lee made seven appearances and scored one goal for West Ham last season. He had loan spells in League One with Blackpool and Colchester United, scoring twice for the latter. He has now signed a contract with Barnsley, but the length of the contract has not been revealed.\n</summary>",
    "<sentiment>\nfear\n</sentiment>",
    "<plan>\nThe context says he scored twice, not three times.\n</plan>\n\n<faithfulness>\nfalse\n</faithfulness>\n\n<evidence>\n<goal_count><item>scored twice for the U's</item></goal_count>\n</evidence>",
    "<answer>\nLabrador Retriever\n</answer>",
    "<result><text>answer text</text><score>0.875</score></result>",
    "<score><score>0.875</score></score>",
    "<result>\n42\n</result>",
    "<title>\nExample Title\n</title>",
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    var model: dszig.lm.ScriptedLM = .{ .responses = &responses };
    const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm() };

    var toxicity_predict: dszig.Predict(Toxicity) = .{};
    const toxicity = try dszig.call(&toxicity_predict, ctx, .{ .comment = "you are beautiful." });
    try out.print("toxicity: {}\n", .{toxicity.fields().toxic});

    var sentiment_predict: dszig.Predict(Sentiment) = .{};
    const sentiment = try dszig.call(&sentiment_predict, ctx, .{ .sentence = "it's a charming and often affecting journey." });
    try out.print("sentiment: {}\n", .{sentiment.fields().sentiment});

    var summarize: dszig.ChainOfThought(Summarize) = .{};
    const summary = try dszig.call(&summarize, ctx, .{ .document = xsum_document });
    try out.print("summary: {s}\nreasoning: {s}\n", .{ summary.fields().summary, if (summary.fields().reasoning) |r| r.content else "" });

    var emotion_predict: dszig.Predict(Emotion) = .{};
    const emotion = try dszig.call(&emotion_predict, ctx, .{ .sentence = "i started feeling a little vulnerable when the giant spotlight started blinding me" });
    try out.print("emotion: {s}\n", .{@tagName(emotion.fields().sentiment)});

    var faithfulness_predict: dszig.ChainOfThought(CheckCitationFaithfulness) = .{};
    const faithfulness = try dszig.call(&faithfulness_predict, ctx, .{ .context = xsum_document, .text = "Lee scored 3 goals for Colchester United." });
    const evidence = faithfulness.fields().evidence.get("goal_count") orelse return error.MissingEvidence;
    const evidence_count = switch (evidence) {
        .object => |object| object.count(),
        .array => |array| array.items.len,
        else => 0,
    };
    try out.print("faithfulness: {} evidence={d}\n", .{ faithfulness.fields().faithfulness, evidence_count });

    var dog_predict: dszig.Predict(DogPicture) = .{};
    const image = try dszig.Image.fromString(arena, "https://picsum.photos/id/237/200/300");
    const dog = try dszig.call(&dog_predict, ctx, .{ .image_1 = image });
    try out.print("dog-image: {s}\n", .{dog.fields().answer});

    var custom_predict: dszig.Predict(CustomResult) = .{};
    const custom = try dszig.call(&custom_predict, ctx, .{ .query = "best answer" });
    try out.print("custom-type: {s} {d:.3}\n", .{ custom.fields().result.text, custom.fields().result.score });

    var nested_predict: dszig.Predict(NestedCustom) = .{};
    const nested = try dszig.call(&nested_predict, ctx, .{ .query = .{ .text = "best answer" } });
    try out.print("nested-custom-type: {d:.3}\n", .{nested.fields().score.score});

    var math_predict: dszig.Predict(MathSignature) = .{};
    const math = try dszig.call(&math_predict, ctx, .{ .number = 42 });
    try out.print("type-checking: comptime input number=42 result={s}\n", .{math.fields().result});
    try out.writeAll("type-mismatch-warning: represented by compile-time rejection; Zig cannot pass a string to number: i64\n");
    try out.writeAll("disable-type-warning: not applicable; compile-time type safety cannot be disabled accidentally\n");

    var extract_predict: dszig.Predict(Extract) = .{};
    const extract = try dszig.call(&extract_predict, ctx, .{ .text = "A document without optional metadata." });
    try out.print("optional-defaults: title='{s}' note='{s}' tags={d} subtitle={s}\n", .{
        extract.fields().title,
        extract.fields().note orelse "<null>",
        extract.fields().tags.len,
        extract.fields().subtitle orelse "<null>",
    });

    try out.writeAll("summary: inline=ok sentiment=ok summarization=ok reasoning=ok class=ok citation=ok image=ok custom-types=ok type-safety=ok optional-defaults=ok\n");
    try out.flush();
}
