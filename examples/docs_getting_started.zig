//! One-to-one Zig walkthrough of DSPy's getting-started programming examples.
//!
//! The LM is deterministic so every docs behavior runs offline: Predict,
//! expanded typed signatures, class-style signatures/literals, ChainOfThought,
//! metrics/evaluation, and immutable save/load. Dynamic Python signatures and
//! provider calls map to comptime Zig types and an explicit context.
//!
//!     zig build docs_getting_started

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const SubjectHaiku = dszig.Signature(struct {
    pub const Input = struct { subject: []const u8 };
    pub const Output = struct { haiku: []const u8 };
});

const MoodHaiku = dszig.Signature(struct {
    pub const Input = struct { location: []const u8, mood: []const u8 };
    pub const Output = struct { haiku: []const u8 };
});

const TitledHaiku = dszig.Signature(struct {
    pub const Input = struct { location: []const u8, mood: []const u8 };
    pub const Output = struct { haiku: []const u8, haiku_title: []const u8 };
});

const PunHaiku = dszig.Signature(struct {
    pub const Input = struct { location: []const u8, mood: []const u8, contains_pun: bool };
    pub const Output = struct { haiku: []const u8 };
});

const HaikuList = dszig.Signature(struct {
    pub const Input = struct { location: []const u8, mood: []const u8 };
    pub const Output = struct { haikus: []const []const u8 };
});

const Season = enum { spring, summer, autumn, winter };
const SeasonalHaiku = dszig.Signature(struct {
    pub const instructions = "Write a classical haiku given the provided inputs.";
    pub const Input = struct { location: []const u8, mood: []const u8, season: Season };
    pub const Output = struct { haiku: []const u8 };
    pub const descriptions = .{
        .location = "The setting of the poem",
        .mood = "The mood of the poem",
        .season = "The season of the poem",
        .haiku = "A classical haiku",
    };
});

const DocsProgram = struct {
    predict: dszig.Predict(SubjectHaiku) = .{},
    compiled: bool = false,

    pub const Input = SubjectHaiku.Input;
    pub const Output = SubjectHaiku.Output;

    pub fn forward(self: *const DocsProgram, ctx: dszig.Context, input: Input) anyerror!Output {
        const prediction = try dszig.call(&self.predict, ctx, input);
        return prediction.fields().*;
    }
};

const SelectionSig = dszig.Signature(struct {
    pub const Input = struct { candidates: []const []const u8 };
    pub const Output = struct { selection: usize };
});

const EnsembleOutput = struct { haiku: []const u8, selection: usize, candidate_count: usize };
const HaikuEnsemble = struct {
    pub const Input = SeasonalHaiku.Input;
    pub const Output = EnsembleOutput;

    candidate: dszig.Predict(SeasonalHaiku) = .{},
    selector: dszig.Predict(SelectionSig) = .{},
    n: usize = 3,

    pub fn forward(self: *const HaikuEnsemble, ctx: dszig.Context, input: SeasonalHaiku.Input) anyerror!EnsembleOutput {
        const candidates = try ctx.arena.alloc([]const u8, self.n);
        for (candidates) |*candidate| {
            const prediction = try dszig.call(&self.candidate, ctx, input);
            candidate.* = prediction.fields().haiku;
        }
        const selected = try dszig.call(&self.selector, ctx, .{ .candidates = candidates });
        const index = selected.fields().selection;
        if (index >= candidates.len) return error.InvalidSelection;
        return .{ .haiku = candidates[index], .selection = index, .candidate_count = candidates.len };
    }
};

fn wikiSearch(_: dszig.Context, args: *const dszig.value.Record) dszig.react.ToolError!dszig.Value {
    const title = args.get("title") orelse return error.InvalidArguments;
    if (title != .string) return error.InvalidArguments;
    if (!std.mem.eql(u8, title.string, "Redwood National and State Parks")) return .{ .string = "No matching encyclopedia entry." };
    return .{ .string = "Redwood National and State Parks protect old-growth coast redwood forests in northern California." };
}

const wiki_tool: dszig.Tool = .{
    .name = "wikipedia_search",
    .desc = "Look up a concise encyclopedia entry.",
    .args = &.{.{ .name = "title", .schema_type = "string" }},
    .func = wikiSearch,
};

const rules = [_]dszig.lm.KeywordLM.Rule{
    .{ .scope = .any, .needle = "<selection>", .response = "<selection>\n1\n</selection>" },
    .{ .scope = .any, .needle = "<haikus>", .response = "<haikus>\n<item>Sun on sandy toes,</item>\n<item>waves breathe slow, worries drift away—</item>\n<item>salt writes clear blue thoughts.</item>\n</haikus>" },
    .{ .scope = .any, .needle = "<haiku_title>", .response = "<haiku_title>\nWhere the Pages Breathe\n</haiku_title>\n\n<haiku>\nBooks whisper in hush\nInk curls in soft dim corners\nNight reads in quiet\n</haiku>" },
    .{ .scope = .any, .needle = "<contains_pun>", .response = "<haiku>\nDusty hush of books\nSpine turns to hush of riddles\nNovel jokes echo\n</haiku>" },
    .{ .scope = .any, .needle = "<plan>", .response = "<plan>\nBodega Bay in autumn evokes fog, waves, gulls, and a quiet mysterious mood.\n</plan>\n\n<haiku>\nFog curls over waves\nLeaves whisper, gulls glide at night\nMoon pierces deep mist\n</haiku>" },
    .{ .scope = .any, .needle = "<season>", .response = "<haiku>\nFog drifts over waves,\nCrimson leaves swirl by the pier—\nNight whispers secrets.\n</haiku>" },
    .{ .scope = .any, .needle = "<location>", .response = "<haiku>\nBooks whisper in hush\nInk curls in soft dim corners\nNight reads in quiet\n</haiku>" },
    .{ .scope = .any, .needle = "<subject>", .response = "<haiku>\nSilent code unfolds\nLogic threads through hidden paths\nBugs bloom, then resolve\n</haiku>" },
};

const improved_instruction = "Write a classical haiku with precise imagery.";
const gepa_rules = [_]dszig.lm.KeywordLM.Rule{
    .{ .scope = .any, .needle = improved_instruction, .response = "<haiku>\nSilent code unfolds\nLogic threads through hidden paths\nBugs bloom, then resolve\n</haiku>" },
    .{ .scope = .any, .needle = "<subject>", .response = "<haiku>\nNo idea.\n</haiku>" },
};

fn proposeHaikuInstruction(_: *anyopaque, ctx: dszig.Context, proposal: *const dszig.GEPA.InstructionProposal) anyerror![]const dszig.GEPA.Instruction {
    if (proposal.components_to_update.len == 0) return &.{};
    const updates = try ctx.arena.alloc(dszig.GEPA.Instruction, 1);
    updates[0] = .{ .name = proposal.components_to_update[0], .text = improved_instruction };
    return updates;
}

fn gepaMetric(
    arena: Allocator,
    example: *const dszig.Example,
    prediction: *const dszig.optimize.RecordPrediction,
    trace: ?*const dszig.Trace,
    pred_name: ?[]const u8,
    _: ?*const dszig.Trace.Step,
) dszig.value.ParseError!dszig.gepa.Feedback {
    const score = try metric(arena, example, prediction, trace);
    if (pred_name == null or score != 0) return .{ .score = score };
    return .{ .score = score, .feedback = "The haiku should use precise imagery matching the reference." };
}

fn makeExample(arena: Allocator, subject: []const u8, haiku: []const u8) !dszig.Example {
    var record: dszig.value.Record = .empty;
    try record.put(arena, "subject", .{ .string = subject });
    try record.put(arena, "haiku", .{ .string = haiku });
    return .{ .record = record, .input_keys = &.{"subject"} };
}

fn metric(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = (pred.get("haiku") orelse return 0).string;
    return if (std.mem.indexOf(u8, got, example.record.get("haiku").?.string) != null) 1 else 0;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    const artifact_dir = try std.Io.Dir.cwd().createDirPathOpen(init.io, "zig-out", .{});
    artifact_dir.close(init.io);
    var model: dszig.lm.KeywordLM = .{ .rules = &rules, .default = "<haiku>\nNo idea.\n</haiku>" };
    const ctx: dszig.Context = .{
        .arena = arena,
        .workspace = &workspace,
        .lm = model.lm(),
    };

    var subject_predict: dszig.Predict(SubjectHaiku) = .{};
    const subject = try dszig.call(&subject_predict, ctx, .{ .subject = "computer science" });
    try out.print("first-program: {s}\n", .{subject.fields().haiku});

    var mood_predict: dszig.Predict(MoodHaiku) = .{};
    const mood = try dszig.call(&mood_predict, ctx, .{ .location = "a quiet library", .mood = "mysterious" });
    try out.print("expanded-signature: {s}\n", .{mood.fields().haiku});

    var titled_predict: dszig.Predict(TitledHaiku) = .{};
    const titled = try dszig.call(&titled_predict, ctx, .{ .location = "a quiet library", .mood = "mysterious" });
    try out.print("extra-output: {s} / {s}\n", .{ titled.fields().haiku_title, titled.fields().haiku });

    var pun_predict: dszig.Predict(PunHaiku) = .{};
    const pun = try dszig.call(&pun_predict, ctx, .{ .location = "a quiet library", .mood = "mysterious", .contains_pun = true });
    try out.print("typed-input: {s}\n", .{pun.fields().haiku});

    var list_predict: dszig.Predict(HaikuList) = .{};
    const list = try dszig.call(&list_predict, ctx, .{ .location = "a sunny beach", .mood = "relaxed" });
    try out.print("typed-list: {d} haikus / {s}\n", .{ list.fields().haikus.len, list.fields().haikus[0] });

    var seasonal_predict: dszig.Predict(SeasonalHaiku) = .{};
    const seasonal = try dszig.call(&seasonal_predict, ctx, .{ .location = "Bodega Bay", .mood = "mysterious", .season = .autumn });
    try out.print("class-signature: {s}\n", .{seasonal.fields().haiku});

    var cot_predict: dszig.ChainOfThought(SeasonalHaiku) = .{};
    const cot = try dszig.call(&cot_predict, ctx, .{ .location = "Bodega Bay", .mood = "mysterious", .season = .autumn });
    try out.print("chain-of-thought: {s}\nreasoning: {s}\n", .{ cot.fields().haiku, if (cot.fields().reasoning) |reasoning| reasoning.content else "" });

    var ensemble: HaikuEnsemble = .{};
    const ensemble_output = try dszig.call(&ensemble, ctx, .{ .location = "Bodega Bay", .mood = "mysterious", .season = .autumn });
    try out.print("composing-modules: {d} candidates, selected {d}: {s}\n", .{ ensemble_output.fields().candidate_count, ensemble_output.fields().selection, ensemble_output.fields().haiku });

    var react_lm: dszig.lm.ScriptedLM = .{ .responses = &.{
        \\<next_thought>
        \\I should verify the redwood setting before writing.
        \\</next_thought>
        \\<tool_calls>
        \\{"tool_calls":[{"name":"wikipedia_search","args":{"title":"Redwood National and State Parks"}}]}
        \\</tool_calls>
        ,
        \\<next_thought>
        \\The entry confirms old-growth coast redwoods; submit the poem.
        \\</next_thought>
        \\<tool_calls>
        \\{"tool_calls":[{"name":"submit","args":{"haiku":"Redwood shadows breathe\nfog braids through ancient green halls\nquiet roots hold time"}}]}
        \\</tool_calls>
    } };
    const react_ctx: dszig.Context = .{
        .arena = arena,
        .workspace = &workspace,
        .lm = react_lm.lm(),
    };
    var react_agent = try dszig.ReAct(MoodHaiku, &.{wiki_tool}).init(arena);
    react_agent.max_iters = 2;
    const react_output = try react_agent.forward(react_ctx, .{ .location = "a redwood forest", .mood = "peaceful" });
    try out.print("react-and-tools: {s}\n", .{react_output.haiku});

    const devset = try arena.alloc(dszig.Example, 2);
    devset[0] = try makeExample(arena, "computer science", "Silent code unfolds");
    devset[1] = try makeExample(arena, "library", "No idea.");
    var subject_program: DocsProgram = .{};
    const baseline = try dszig.optimize.evaluate(DocsProgram, ctx, &subject_program, devset, metric, 10);
    try out.print("metrics: baseline {d:.1}%\n", .{baseline.score});

    var gepa_model: dszig.lm.KeywordLM = .{ .rules = &gepa_rules, .default = "<haiku>\nNo idea.\n</haiku>" };
    const gepa_ctx: dszig.Context = .{
        .arena = arena,
        .workspace = &workspace,
        .lm = gepa_model.lm(),
    };
    const gepa_train = try arena.alloc(dszig.Example, 1);
    gepa_train[0] = devset[0];
    var proposer_state: u8 = 0;
    const optimizer: dszig.GEPA = .{
        .metric = gepaMetric,
        .max_metric_calls = 12,
        .instruction_proposer = .{ .ptr = &proposer_state, .propose = proposeHaikuInstruction },
        .use_merge = false,
    };
    var gepa_student: DocsProgram = .{};
    const gepa_baseline = try dszig.optimize.evaluate(DocsProgram, gepa_ctx, &gepa_student, gepa_train, metric, 10);
    const optimized = try optimizer.compile(DocsProgram, arena, gepa_ctx, gepa_student, gepa_train, .{ .valset = gepa_train });
    const optimized_eval = try dszig.optimize.evaluate(DocsProgram, gepa_ctx, &optimized.program, gepa_train, metric, 10);
    try out.print("gepa-optimization: {d:.1}% -> {d:.1}% ({d} candidates)\n", .{ gepa_baseline.score, optimized_eval.score, optimized.candidates.len });

    const artifact = try dszig.state.saveAlloc(arena, &subject_program);
    var loaded: DocsProgram = .{};
    try dszig.state.load(arena, &loaded, artifact, .{});
    const loaded_output = try dszig.call(&loaded, ctx, .{ .subject = "computer science" });
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = "zig-out/docs_getting_started.json", .data = artifact });
    try out.print("save-load: zig-out/docs_getting_started.json ({d} bytes), {s}\n", .{ artifact.len, loaded_output.fields().haiku });
    try out.writeAll("summary: predict=ok expanded=ok typed=ok class=ok cot=ok metrics=ok save-load=ok\n");
    try out.flush();
}
