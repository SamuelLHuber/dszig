//! Canonical MCP client evidence: connect (stdio or streamable HTTP),
//! initialize, list tools, call tools, print canonical output lines.
//! The oracle compares these against the python MCP client on the same server.
const std = @import("std");
const dszig = @import("dszig");
const mcp = dszig.mcp;

fn report(client: *mcp.Client, arena: std.mem.Allocator, w: *std.Io.Writer) !void {
    try client.initialize(arena);
    try w.print("init: protocol={s}\n", .{client.protocol});
    if (client.session_id) |sid| try w.print("session: len={d}\n", .{sid.len});

    const tools = try client.listTools(arena);
    try w.print("tools: count={d}\n", .{tools.len});
    for (tools) |t| try w.print("tool: {s} desc='{s}'\n", .{ t.name, t.description });

    var args1: dszig.ObjectMap = .empty;
    try args1.put(arena, "a", .{ .integer = 2 });
    try args1.put(arena, "b", .{ .integer = 3 });
    const r1 = try client.callTool(arena, "add", args1);
    const v1 = try mcp.convertToolResult(arena, r1, false);
    if (v1 == .string) try w.print("add: '{s}'\n", .{v1.string});

    var args2: dszig.ObjectMap = .empty;
    try args2.put(arena, "name", .{ .string = "dszig" });
    const r2 = try client.callTool(arena, "greet", args2);
    const v2 = try mcp.convertToolResult(arena, r2, false);
    if (v2 == .string) try w.print("greet: '{s}'\n", .{v2.string});

    var args3: dszig.ObjectMap = .empty;
    try args3.put(arena, "x", .{ .integer = 1 });
    const r3 = try client.callTool(arena, "fail_tool", args3);
    try w.print("fail: is_error={}\n", .{r3.is_error});
    const conv3 = mcp.convertToolResult(arena, r3, false);
    if (conv3) |_| {
        try w.print("fail-converted: no error\n", .{});
    } else |err| {
        try w.print("fail-converted: error={s}\n", .{@errorName(err)});
    }
    for (tools) |t| {
        if (std.mem.eql(u8, t.name, "add")) {
            const converted = try mcp.convertInputSchema(arena, t.input_schema);
            for (converted) |a| try w.print("arg: {s} type={s} desc='{s}'\n", .{ a.name, @tagName(a.arg_type), a.desc });
        }
    }
    try w.flush();
}

var react_workspace_buffer: [4 * 1024 * 1024]u8 = undefined;

fn reactReport(client: *mcp.Client, arena: std.mem.Allocator, w: *std.Io.Writer, init: std.process.Init) !void {
    try client.initialize(arena);
    const tools = try mcp.toolsFromMcp(arena, client);
    try w.print("react-tools: count={d}\n", .{tools.len});

    const Sig = dszig.signature.Signature(struct {
        pub const instructions = "Answer arithmetic questions.";
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { answer: []const u8 };
    });
    const turn1 = "{\"next_thought\":\"add them\",\"tool_calls\":{\"tool_calls\":[{\"name\":\"add\",\"args\":{\"a\":2,\"b\":3}}]}}";
    const turn2 = "{\"next_thought\":\"done\",\"tool_calls\":{\"tool_calls\":[{\"name\":\"submit\",\"args\":{\"answer\":\"the sum is 5\"}}]}}";
    const responses = [_][]const u8{ turn1, turn2 };
    const lm_mod = dszig.lm;
    var script: lm_mod.ScriptedLM = .{ .responses = &responses };
    const AgentType = dszig.react.ReAct(Sig, &.{});
    var agent = try AgentType.initRuntime(arena, tools);
    var ws: dszig.Workspace = .init(&react_workspace_buffer);
    const ctx: dszig.Context = .{ .workspace = &ws, .arena = arena, .lm = script.lm() };
    _ = init;
    const out = try agent.forward(ctx, .{ .question = "what is 2+3?" });
    try w.print("react-answer: '{s}'\n", .{out.answer});
    try w.print("react-termination: {s}\n", .{@tagName(out.termination_reason)});
    try w.flush();
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const out = std.debug.lockStderr(&.{});
    defer std.debug.unlockStderr();
    const w = &out.file_writer.interface;

    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 2) return error.Usage;
    if (std.mem.eql(u8, args[1], "stdio")) {
        var client = try mcp.Client.connectStdio(init.gpa, init.io, args[2..]);
        defer client.deinit();
        try report(&client, arena, w);
    } else if (std.mem.eql(u8, args[1], "http")) {
        var client = try mcp.Client.connectHttp(init.gpa, init.io, args[2], .{});
        defer client.deinit();
        try report(&client, arena, w);
    } else if (std.mem.eql(u8, args[1], "react-stdio")) {
        var client = try mcp.Client.connectStdio(init.gpa, init.io, args[2..]);
        defer client.deinit();
        try reactReport(&client, arena, w, init);
    } else return error.Usage;
}
