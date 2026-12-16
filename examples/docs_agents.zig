//! Executable Zig walkthrough of the DSPy agents tutorial.
//!
//!     zig build docs_agents

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

var workspace_buffer: [4 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

// Tutorial: signature = dspy.Signature("claim -> titles: list[str]", instructions)
const ClaimTitles = dszig.Signature(struct {
    pub const instructions = "Find all Wikipedia titles relevant to verifying (or refuting) the claim.";
    pub const Input = struct { claim: []const u8 };
    pub const Output = struct { titles: []const []const u8 };
});

fn searchWikipedia(ctx: dszig.Context, args: *const dszig.value.Record) dszig.react.ToolError!dszig.Value {
    _ = args;
    var list: dszig.Array = .init(ctx.arena);
    try list.append(.{ .string = "David Gregory (physician)" });
    return .{ .array = list };
}

fn lookupWikipedia(_: dszig.Context, args: *const dszig.value.Record) dszig.react.ToolError!dszig.Value {
    _ = args;
    return .{ .string = "David Gregory (1661-1708) was a Scottish physician." };
}

const search_tool: dszig.Tool = .{
    .name = "search_wikipedia",
    .desc = "Search Wikipedia for titles matching a query.",
    .args = &.{.{ .name = "query", .schema_type = "string" }},
    .func = searchWikipedia,
};

const lookup_tool: dszig.Tool = .{
    .name = "lookup_wikipedia",
    .desc = "Look up a Wikipedia article by title.",
    .args = &.{.{ .name = "title", .schema_type = "string" }},
    .func = lookupWikipedia,
};

// Tutorial: top5_recall — strict bool during bootstrapping (trace != null), ratio otherwise.
fn top5Recall(_: Allocator, example: *const dszig.Example, prediction: ?*const dszig.optimize.RecordPrediction, trace: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    const pred = prediction orelse return 0;
    const got = (pred.get("titles") orelse return 0);
    if (got != .array) return 0;
    const want = example.record.get("titles").?;
    if (want != .array) return 0;
    var hits: f64 = 0;
    for (want.array.items) |gold| {
        for (got.array.items[0..@min(5, got.array.items.len)]) |item| {
            if (item == .string and std.mem.eql(u8, item.string, gold.string)) {
                hits += 1;
                break;
            }
        }
    }
    const recall = if (want.array.items.len == 0) 0 else hits / @as(f64, @floatFromInt(want.array.items.len));
    if (trace != null) return if (recall >= 1.0) 1 else 0;
    return recall;
}

fn makeExample(arena: Allocator, claim: []const u8, titles: []const []const u8) !dszig.Example {
    var record: dszig.value.Record = .empty;
    try record.put(arena, "claim", .{ .string = claim });
    var arr: dszig.Array = .init(arena);
    for (titles) |t| try arr.append(.{ .string = t });
    try record.put(arena, "titles", .{ .array = arr });
    return .{ .record = record, .input_keys = &.{"claim"} };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    // --- ReAct agent over the titles signature -------------------------------------
    // Tutorial: react = dspy.ReAct(signature, tools=[search_wikipedia, lookup_wikipedia])
    const react_text = "<next_thought>\nSearch Wikipedia for David Gregory.\n</next_thought>\n<tool_calls>\n{\"tool_calls\":[{\"name\":\"search_wikipedia\",\"args\":{\"query\":\"David Gregory\"}}]}\n</tool_calls>";
    const react_finish = "<next_thought>\nThe search found the relevant title; submit.\n</next_thought>\n<tool_calls>\n{\"tool_calls\":[{\"name\":\"submit\",\"args\":{\"titles\":[\"David Gregory (physician)\",\"Gregory tradition\"]}}]}\n</tool_calls>";
    var model: dszig.lm.ScriptedLM = .{ .responses = &.{ react_text, react_finish } };
    const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm() };
    var agent = try dszig.ReAct(ClaimTitles, &.{ search_tool, lookup_tool }).init(arena);
    agent.max_iters = 3;
    const output = try agent.forward(ctx, .{ .claim = "David Gregory was born in 1625." });
    try out.print("react-agent: titles={d} first='{s}'\n", .{ output.titles.len, output.titles[0] });

    // --- Evaluation with the recall metric --------------------------------------------
    {
        const devset = try arena.alloc(dszig.Example, 1);
        devset[0] = try makeExample(arena, "David Gregory was born in 1625.", &.{"David Gregory (physician)"});
        var eval_model: dszig.lm.ScriptedLM = .{ .responses = &.{ react_text, react_finish } };
        const eval_ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = eval_model.lm() };
        const result = try dszig.optimize.evaluate(@TypeOf(agent), eval_ctx, &agent, devset, top5Recall, 1);
        try out.print("evaluate: recall={d:.1}%\n", .{result.score});
    }

    // --- Saving the optimized agent --------------------------------------------------------
    {
        const artifact = try dszig.state.saveAlloc(arena, &agent);
        try out.print("save: bytes={d}\n", .{artifact.len});
    }

    try out.writeAll("summary: react-agent=ok recall-metric=ok evaluate=ok save=ok\n");
    try out.flush();
}
