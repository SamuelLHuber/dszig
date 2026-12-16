//! Executable Zig walkthrough of the DSPy tools diving-deeper documentation.
//!
//!     zig build docs_tools

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

var workspace_buffer: [2 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

fn search(ctx: dszig.Context, args: *const dszig.value.Record) dszig.react.ToolError!dszig.Value {
    const query = (args.get("query") orelse return error.InvalidArguments).string;
    _ = query;
    var list: dszig.Array = .init(ctx.arena);
    try list.append(.{ .string = "DSPy is a framework for programming language models." });
    try list.append(.{ .string = "Tools extend what agents can do." });
    return .{ .array = list };
}

// Docs md-1/md-3: a search function becomes a named, described tool.
const search_tool: dszig.Tool = .{
    .name = "search_docs",
    .desc = "Search the product documentation.",
    .args = &.{.{ .name = "query", .schema_type = "string" }},
    .func = search,
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    // --- Tool construction and direct invocation -------------------------------
    {
        var args: dszig.value.Record = .empty;
        try args.put(arena, "query", .{ .string = "what is DSPy" });
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace };
        const result = try search_tool.func(ctx, &args);
        try out.print("tool: name='{s}' results={d} first='{s}'\n", .{ search_tool.name, result.array.items.len, result.array.items[0].string });
    }

    // --- ReAct with tools ---------------------------------------------------------
    // Docs md-2: agent = dspy.ReAct("question -> answer", tools=[search])
    {
        const react_text = "<next_thought>\nSearch the docs for DSPy.\n</next_thought>\n<tool_calls>\n{\"tool_calls\":[{\"name\":\"search_docs\",\"args\":{\"query\":\"DSPy\"}}]}\n</tool_calls>";
        const react_finish = "<next_thought>\nThe docs answer the question; submit.\n</next_thought>\n<tool_calls>\n{\"tool_calls\":[{\"name\":\"submit\",\"args\":{\"answer\":\"A framework for programming language models\"}}]}\n</tool_calls>";
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{ react_text, react_finish } };
        const ctx: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model.lm() };
        var agent = try dszig.ReAct(QA, &.{search_tool}).init(arena);
        agent.max_iters = 2;
        const output = try agent.forward(ctx, .{ .question = "What is DSPy?" });
        try out.print("react-tools: answer='{s}'\n", .{output.answer});
    }

    // --- Native function calling adapter --------------------------------------------
    // Docs md-5: dspy.ChatAdapter(use_native_function_calling=True)
    {
        const react_text2 = "<next_thought>\nSearch the docs.\n</next_thought>\n<tool_calls>\n{\"tool_calls\":[{\"name\":\"search_docs\",\"args\":{\"query\":\"DSPy 3.3\"}}]}\n</tool_calls>";
        const react_finish2 = "<next_thought>\nThe docs answer the question; submit.\n</next_thought>\n<tool_calls>\n{\"tool_calls\":[{\"name\":\"submit\",\"args\":{\"answer\":\"Native function calling support\"}}]}\n</tool_calls>";
        var model2: dszig.lm.ScriptedLM = .{ .responses = &.{ react_text2, react_finish2 } };
        const ctx2: dszig.Context = .{ .arena = arena, .workspace = &workspace, .lm = model2.lm(), .use_native_function_calling = true };
        var agent2 = try dszig.ReAct(QA, &.{search_tool}).init(arena);
        agent2.max_iters = 2;
        const output2 = try agent2.forward(ctx2, .{ .question = "What changed in DSPy 3.3?" });
        try out.print("native-function-calling: enabled=true answer='{s}'\n", .{output2.answer});
    }

    // --- ToolCalls parsing --------------------------------------------------------------
    // Docs md-6: dspy.ToolCalls.from_dict_list([...])
    {
        const parsed = try std.json.parseFromSliceLeaky(dszig.Value, arena, "{\"tool_calls\":[{\"name\":\"search_docs\",\"args\":{\"query\":\"DSPy\"}}]}", .{});
        const calls = try dszig.ToolCalls.fromValue(arena, parsed);
        try out.print("tool-calls: count={d} first='{s}'\n", .{ calls.tool_calls.len, calls.tool_calls[0].name });
    }

    try out.writeAll("summary: tool=ok react-tools=ok native-function-calling=ok tool-calls=ok\n");
    try out.flush();
}
