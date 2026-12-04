//! Callback event order replayed against tests/fixtures/callbacks.json, recorded
//! from DSPy 3.5.0 by tools/dspy_reference/gen_callbacks.py.
const std = @import("std");
const testing = std.testing;
const dszig = @import("dszig");
const Value = dszig.Value;
const Record = dszig.value.Record;
const callback = dszig.callback;

const fixture = @embedFile("fixtures/callbacks.json");

const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const question = "When did Apollo 11 land?";

const Recorded = struct {
    label: []const u8,
    kind: []const u8,
    start: bool,
    call: usize,
    parent: ?usize,
    failure: ?anyerror,
};

/// Fixed storage: handlers never allocate.
const Log = struct {
    events: [64]Recorded = undefined,
    len: usize = 0,
    ids: [32]callback.CallId = undefined,
    ids_len: usize = 0,

    fn index(log: *Log, id: callback.CallId) usize {
        for (log.ids[0..log.ids_len], 0..) |known, i| if (known == id) return i;
        log.ids[log.ids_len] = id;
        log.ids_len += 1;
        return log.ids_len - 1;
    }

    fn record(log: *Log, label: []const u8, event: *const callback.Event) void {
        const call = log.index(event.call_id);
        const parent = if (event.parent_call_id) |id| log.index(id) else null;
        log.events[log.len] = switch (event.phase) {
            .start => |s| .{ .label = label, .kind = @tagName(s), .start = true, .call = call, .parent = parent, .failure = null },
            .end => |e| .{ .label = label, .kind = @tagName(e), .start = false, .call = call, .parent = parent, .failure = failureOf(e) },
        };
        log.len += 1;
    }

    fn failureOf(end: callback.End) ?anyerror {
        return switch (end) {
            inline else => |outcome| switch (outcome) {
                .failure => |err| err,
                else => null,
            },
        };
    }

    fn onSettings(context: *anyopaque, event: *const callback.Event) void {
        record(@ptrCast(@alignCast(context)), "settings", event);
    }

    fn onInstance(context: *anyopaque, event: *const callback.Event) void {
        record(@ptrCast(@alignCast(context)), "instance", event);
    }
};

fn search(ctx: dszig.Context, _: *const Record) dszig.react.ToolError!Value {
    var list: dszig.Array = .init(ctx.arena);
    try list.append(.{ .string = "Apollo 11 landed on the Moon in 1969." });
    return .{ .array = list };
}

const search_tool: dszig.Tool = .{
    .name = "search",
    .desc = "Search the corpus.",
    .args = &.{.{ .name = "query", .schema_type = "string" }},
    .func = search,
};

/// Python exception class for a DSZig error.
fn exceptionName(err: anyerror) []const u8 {
    return switch (err) {
        error.AdapterParse => "AdapterParseError",
        else => @errorName(err),
    };
}

fn replay(name: []const u8) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const all = try std.json.parseFromSliceLeaky(Value, arena, fixture, .{});
    const case = for (all.array.items) |c| {
        if (std.mem.eql(u8, c.object.get("name").?.string, name)) break c.object;
    } else return error.MissingCase;
    const scripted_items = case.get("completions").?.array.items;
    const completions = try arena.alloc([]const u8, scripted_items.len);
    for (scripted_items, completions) |item, *out| out.* = item.string;
    var scripted: dszig.lm.ScriptedLM = .{ .responses = completions };
    var log: Log = .{};
    const settings = [_]callback.Callback{.{ .context = &log, .on_event = Log.onSettings }};
    const instance = [_]callback.Callback{.{ .context = &log, .on_event = Log.onInstance }};
    const ctx: dszig.Context = .{
        .arena = arena,
        .lm = scripted.lm(),
        .adapter = if (std.mem.eql(u8, case.get("adapter").?.string, "chat")) .chat else .xml,
        .callbacks = &settings,
    };
    const input: QA.Input = .{ .question = question };
    if (std.mem.eql(u8, name, "predict") or std.mem.eql(u8, name, "json_fallback")) {
        const program: dszig.Predict(QA) = .{};
        _ = try dszig.call(&program, ctx, input);
    } else if (std.mem.eql(u8, name, "module_failure")) {
        const program: dszig.Predict(QA) = .{};
        try testing.expectError(error.AdapterParse, dszig.call(&program, ctx, input));
    } else if (std.mem.eql(u8, name, "chain_of_thought")) {
        const program: dszig.ChainOfThought(QA) = .{};
        _ = try dszig.call(&program, ctx, input);
    } else if (std.mem.eql(u8, name, "instance_callbacks")) {
        const program: dszig.ChainOfThought(QA) = .{ .callbacks = &instance };
        _ = try dszig.call(&program, ctx, input);
    } else if (std.mem.eql(u8, name, "react")) {
        const program = try dszig.ReAct(QA, &.{search_tool}).init(arena);
        _ = try dszig.call(&program, ctx, input);
    } else return error.UnknownCase;
    try testing.expectEqual(completions.len, scripted.index);

    const expected = case.get("events").?.array.items;
    try testing.expectEqual(expected.len, log.len);
    for (expected, log.events[0..log.len], 0..) |want_value, got, position| {
        errdefer std.debug.print("{s}: event {d} differs\n", .{ name, position });
        const want = want_value.object;
        try testing.expectEqualStrings(want.get("callback").?.string, got.label);
        const handler = try std.fmt.allocPrint(arena, "on_{s}_{s}", .{ got.kind, if (got.start) "start" else "end" });
        try testing.expectEqualStrings(want.get("handler").?.string, handler);
        try testing.expectEqual(@as(usize, @intCast(want.get("call").?.integer)), got.call);
        const parent = want.get("parent").?;
        if (parent == .null) {
            try testing.expectEqual(@as(?usize, null), got.parent);
        } else try testing.expectEqual(@as(?usize, @intCast(parent.integer)), got.parent);
        const exception = want.get("exception").?;
        if (exception == .null) {
            try testing.expectEqual(@as(?anyerror, null), got.failure);
        } else try testing.expectEqualStrings(exception.string, exceptionName(got.failure orelse return error.MissingFailure));
    }
}

test "callback order matches DSPy: Predict" {
    try replay("predict");
}

test "callback order matches DSPy: ChainOfThought nests the inner Predict" {
    try replay("chain_of_thought");
}

test "callback order matches DSPy: ChatAdapter parse failure then JSONAdapter" {
    try replay("json_fallback");
}

test "callback order matches DSPy: every parse fails" {
    try replay("module_failure");
}

test "callback order matches DSPy: ReAct with one tool call" {
    try replay("react");
}

test "callback order matches DSPy: instance callbacks see only their module" {
    try replay("instance_callbacks");
}
