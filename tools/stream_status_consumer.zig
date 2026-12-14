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
            .tool_start => .{ .text = "custom tool start" },
            .tool_end => .{ .text = "custom tool end" },
            .module_start => .{ .text = "custom module start" },
            .module_end => .{ .text = "custom module end" },
            .lm_start => .{ .text = "custom lm start" },
            .lm_end => .{ .text = "custom lm end" },
        };
    }
};

const Module = struct { value: u8 = 0 };

fn emitEvent(sink: status.Sink, name: []const u8, module: *const Module, input: *const dszig.value.Record, output: *const dszig.value.Record, model: lm.LM, request: *const lm.Request, completions: []const lm.Completion) !void {
    if (std.mem.eql(u8, name, "tool_start")) {
        sink.notify(.{ .tool_start = .{ .name = "search", .input = input } });
    } else if (std.mem.eql(u8, name, "tool_start_finish")) {
        sink.notify(.{ .tool_start = .{ .name = "finish", .input = input } });
    } else if (std.mem.eql(u8, name, "tool_end")) {
        sink.notify(.{ .tool_end = .{ .output = .{ .string = "result" } } });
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
        var output: dszig.value.Record = .empty;
        const responses = [_][]const u8{"ok"};
        var scripted: lm.ScriptedLM = .{ .responses = &responses };
        const request: lm.Request = .{ .messages = &.{} };
        const completions = [_]lm.Completion{.{ .text = "done" }};
        for ((try reqField(case, "events")).array.items) |event| {
            try emitEvent(sink, event.string, &module, &input, &output, scripted.lm(), &request, &completions);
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
