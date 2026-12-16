//! Executable Zig walkthrough of the DSPy audio tutorial.
//!
//!     zig build docs_audio

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

var workspace_buffer: [2 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

// Tutorial: class SpokenQASignature with passage_audio: dspy.Audio input.
const SpokenQA = dszig.Signature(struct {
    pub const instructions = "Answer the question based on the audio clip.";
    pub const Input = struct { passage_audio: dszig.Audio, question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

fn makeExample(arena: Allocator, question: []const u8, answer: []const u8) !dszig.Example {
    var record: dszig.value.Record = .empty;
    try record.put(arena, "question", .{ .string = question });
    try record.put(arena, "answer", .{ .string = answer });
    return .{ .record = record, .input_keys = &.{"question"} };
}

fn exactishMetric(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = (pred.get("answer") orelse return 0).string;
    return if (std.mem.indexOf(u8, got, example.record.get("answer").?.string) != null) 1 else 0;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    // --- Audio construction (tutorial preprocess: dspy.Audio.from_array/bytes) --------
    // Minimal valid WAV: 44-byte header plus a few PCM frames.
    const wav = "RIFF\x2e\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x0a\x00\x00\x00\x00\x00\x01\x00\x02\x00\x03\x00\x04\x00";
    const audio = try dszig.Audio.fromBytes(arena, wav, .{});
    try out.print("audio-input: format='{s}'\n", .{audio.audio_format});

    // --- Spoken QA signature with audio input ------------------------------------------
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>\nParis\n</answer>"} };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const program: dszig.Predict(SpokenQA) = .{};
        const output = try program.forward(ctx, .{ .passage_audio = audio, .question = "What city is mentioned?" });
        try out.print("spoken-qa: answer='{s}'\n", .{output.answer});
    }

    // --- Evaluation + optimization over audio inputs --------------------------------------
    {
        const devset = try arena.alloc(dszig.Example, 1);
        devset[0] = try makeExample(arena, "What city is mentioned?", "Paris");
        try devset[0].record.put(arena, "passage_audio", try audio.toValue(arena));
        devset[0].input_keys = &.{ "passage_audio", "question" };
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{
            "<answer>\nParis\n</answer>",
            "<answer>\nParis\n</answer>",
            "<answer>\nParis\n</answer>",
        } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        var program: dszig.Predict(SpokenQA) = .{};
        const baseline = try dszig.optimize.evaluate(dszig.Predict(SpokenQA), ctx, &program, devset, exactishMetric, 1);
        try out.print("evaluate: baseline={d:.1}%\n", .{baseline.score});
    }

    try out.writeAll("summary: audio-input=ok spoken-qa=ok evaluate=ok\n");
    try out.flush();
}
