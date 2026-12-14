//! Native consumer for stream_status_oracle.py.
const std = @import("std");
const dszig = @import("dszig");
const status = dszig.stream_status;
const lm = dszig.lm;
const Value = dszig.Value;

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

const Collector = struct {
    arena: std.mem.Allocator,
    messages: std.ArrayList([]const u8) = .empty,

    fn onMessage(ptr: *anyopaque, message: status.Message) void {
        const self: *Collector = @ptrCast(@alignCast(ptr));
        var out: std.Io.Writer.Allocating = .init(self.arena);
        message.write(&out.writer) catch return;
        self.messages.append(self.arena, out.written()) catch return;
    }

    fn provide(ptr: *anyopaque, event: status.Event) ?status.Message {
        _ = ptr;
        return switch (event) {
            .tool_start => |tool| .{ .prefix = "custom tool start ", .text = tool.name },
            .tool_end => |end| switch (end) {
                .output => |output| if (output == .object)
                    if (output.object.get("result")) |result|
                        if (result == .string)
                            status.Message{ .prefix = "custom tool end ", .text = result.string }
                        else
                            null
                    else
                        null
                else
                    null,
                .failure => .{ .text = "custom tool end failure" },
            },
            .module_start => |module| blk: {
                const record = module.input.as(dszig.value.Record) orelse break :blk null;
                const question = record.get("question") orelse break :blk null;
                if (question != .string) break :blk null;
                break :blk .{ .prefix = "custom module start ", .text = question.string };
            },
            .module_end => |end| switch (end) {
                .output => |view| blk: {
                    const record = view.as(dszig.value.Record) orelse break :blk null;
                    const answer = record.get("answer") orelse break :blk null;
                    if (answer != .string) break :blk null;
                    break :blk .{ .prefix = "custom module end ", .text = answer.string };
                },
                .failure => null,
            },
            .lm_start => |start| blk: {
                if (start.request.messages.len == 0) break :blk null;
                const content = start.request.messages[0].content;
                if (content != .text) break :blk null;
                break :blk .{ .prefix = "custom lm start ", .text = content.text };
            },
            .lm_end => |end| switch (end) {
                .output => |completions| if (completions.len == 0 or completions[0].text == null)
                    null
                else
                    status.Message{ .prefix = "custom lm end ", .text = completions[0].text.? },
                .failure => null,
            },
        };
    }
};

const Module = struct { value: u8 = 0 };

fn emitEvent(sink: status.Sink, name: []const u8, module: *const Module, input: *const dszig.value.Record, output: *const dszig.value.Record, tool_output: Value, model: lm.LM, request: *const lm.Request, completions: []const lm.Completion) !void {
    if (std.mem.eql(u8, name, "tool_start")) {
        sink.notify(.{ .tool_start = .{ .name = "search", .input = input } });
    } else if (std.mem.eql(u8, name, "tool_start_finish")) {
        sink.notify(.{ .tool_start = .{ .name = "finish", .input = input } });
    } else if (std.mem.eql(u8, name, "tool_end")) {
        sink.notify(.{ .tool_end = .{ .output = tool_output } });
    } else if (std.mem.eql(u8, name, "tool_end_completed")) {
        sink.notify(.{ .tool_end = .{ .output = .{ .string = "Completed." } } });
    } else if (std.mem.eql(u8, name, "tool_end_failure")) {
        sink.notify(.{ .tool_end = .{ .failure = error.Intentional } });
    } else if (std.mem.eql(u8, name, "lm_start")) {
        sink.notify(.{ .lm_start = .{ .instance = model, .request = request } });
    } else if (std.mem.eql(u8, name, "lm_end")) {
        sink.notify(.{ .lm_end = .{ .output = completions } });
    } else if (std.mem.eql(u8, name, "module_start")) {
        sink.notify(.{ .module_start = .{ .instance = status.View.borrow(Module, module), .input = status.View.borrow(dszig.value.Record, input) } });
    } else if (std.mem.eql(u8, name, "module_end")) {
        sink.notify(.{ .module_end = .{ .output = status.View.borrow(dszig.value.Record, output) } });
    } else return error.InvalidOracle;
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(1024 * 1024));
    const root = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    for ((try reqField(root, "cases")).array.items) |case| {
        var collector: Collector = .{ .arena = arena };
        const custom = (try reqField(case, "custom")).bool;
        const sink: status.Sink = .{
            .context = &collector,
            .on_message = Collector.onMessage,
            .provide = if (custom) Collector.provide else null,
        };
        const module: Module = .{};
        var input: dszig.value.Record = .empty;
        try input.put(arena, "question", .{ .string = "q" });
        var output: dszig.value.Record = .empty;
        try output.put(arena, "answer", .{ .string = "yes" });
        const responses = [_][]const u8{"ok"};
        var scripted: lm.ScriptedLM = .{ .responses = &responses };
        var tool_output_record: dszig.value.Record = .empty;
        try tool_output_record.put(arena, "result", .{ .string = "ok" });
        const tool_output: Value = .{ .object = tool_output_record };
        const messages = [_]dszig.adapter.Message{.{ .role = .user, .content = .{ .text = "hello" } }};
        const request: lm.Request = .{ .messages = &messages };
        const completions = [_]lm.Completion{.{ .text = "done" }};
        for ((try reqField(case, "events")).array.items) |event| {
            try emitEvent(sink, event.string, &module, &input, &output, tool_output, scripted.lm(), &request, &completions);
        }
        const expected = (try reqField(case, "messages")).array.items;
        if (expected.len != collector.messages.items.len) {
            std.debug.print("stream status case {s}: expected {d} messages got {d}\n", .{ (try reqField(case, "name")).string, expected.len, collector.messages.items.len });
            return error.OracleMismatch;
        }
        for (expected, collector.messages.items) |want, got| {
            if (!std.mem.eql(u8, want.string, got)) {
                std.debug.print("stream status case {s}: expected '{s}' got '{s}'\n", .{ (try reqField(case, "name")).string, want.string, got });
                return error.OracleMismatch;
            }
        }
    }
}
