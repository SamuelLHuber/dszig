//! Native mirror of compile_callbacks_oracle.py. Emits normalized compile
//! callback hierarchy JSON for differential comparison; it does not read or
//! trust the DSPy receipt.
const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

const callback = dszig.callback;
const optimize = dszig.optimize;
const Context = dszig.Context;
const Example = dszig.Example;
const Record = dszig.value.Record;
const Value = dszig.Value;

const Signature = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const Program = struct {
    z: dszig.Predict(Signature) = .{},
    compiled: bool = false,
    pub const Input = Signature.Input;
    pub const Output = struct { answer: []const u8 };
    pub fn forward(_: *const @This(), _: Context, input: Input) !Output {
        return .{ .answer = input.question };
    }
};

fn metric(_: Allocator, _: *const Example, _: ?*const optimize.RecordPrediction, _: ?*const dszig.Trace) dszig.value.ParseError!f64 {
    return 1;
}

const Phase = enum { start, end, fail };
const Outcome = enum { success, failure };

const Event = struct {
    phase: Phase,
    class_name: []const u8,
    ordinal: usize,
    parent: ?usize,
    trainset_len: ?usize,
    outcome: ?Outcome,
    output_type: ?[]const u8 = null,
    student_type: ?[]const u8 = null,
    trainset_type: ?[]const u8 = null,
    exception_exposed: bool = false,
};

const CallInfo = struct {
    id: callback.CallId,
    ordinal: usize,
    parent: ?usize,
    class_name: []const u8,
};

const Recorder = struct {
    events: [16]Event = undefined,
    len: usize = 0,
    calls: [16]CallInfo = undefined,
    calls_len: usize = 0,

    fn reset(self: *Recorder) void {
        self.len = 0;
        self.calls_len = 0;
    }

    fn ordinalOf(self: *const Recorder, id: callback.CallId) usize {
        for (self.calls[0..self.calls_len]) |call| if (call.id == id) return call.ordinal;
        unreachable;
    }

    fn onEvent(context: *anyopaque, event: *const callback.Event) void {
        const self: *Recorder = @ptrCast(@alignCast(context));
        switch (event.phase) {
            .start => |begin| switch (begin) {
                .compile => |compile_start| {
                    const ordinal = self.calls_len;
                    const parent = if (event.parent_call_id) |parent_id| self.ordinalOf(parent_id) else null;
                    self.calls[self.calls_len] = .{
                        .id = event.call_id,
                        .ordinal = ordinal,
                        .parent = parent,
                        .class_name = compile_start.class_name,
                    };
                    self.calls_len += 1;
                    self.events[self.len] = .{
                        .phase = .start,
                        .class_name = compile_start.class_name,
                        .ordinal = ordinal,
                        .parent = parent,
                        .trainset_len = compile_start.trainset_len,
                        .outcome = null,
                        .student_type = if (compile_start.student.as(Program) != null) "Program" else "other",
                        .trainset_type = if (compile_start.trainset.as([]const optimize.Example)) |rows| if (rows.len == compile_start.trainset_len) "list" else "other" else "other",
                    };
                    self.len += 1;
                },
                else => {},
            },
            .end => |finish| switch (finish) {
                .compile => |outcome| {
                    const call = for (self.calls[0..self.calls_len]) |item| {
                        if (item.id == event.call_id) break item;
                    } else unreachable;
                    const output_type: ?[]const u8 = switch (outcome) {
                        .output => |view| if (view.as(Program) != null) "Program" else "other",
                        .failure => null,
                    };
                    self.events[self.len] = .{
                        .phase = if (outcome == .failure) .fail else .end,
                        .class_name = call.class_name,
                        .ordinal = call.ordinal,
                        .parent = call.parent,
                        .trainset_len = null,
                        .outcome = if (outcome == .failure) .failure else .success,
                        .output_type = output_type,
                        .exception_exposed = outcome == .failure,
                    };
                    self.len += 1;
                },
                else => {},
            },
        }
    }

    fn handler(self: *Recorder) callback.Callback {
        return .{ .context = self, .on_event = onEvent };
    }
};

fn trainset(arena: Allocator, count: usize) ![]Example {
    const rows = try arena.alloc(Example, count);
    for (rows, 0..) |*row, i| {
        var record: Record = .empty;
        try record.ensureTotalCapacity(arena, 2);
        record.putAssumeCapacity("question", .{ .string = try std.fmt.allocPrint(arena, "q{d}", .{i}) });
        record.putAssumeCapacity("answer", .{ .string = try std.fmt.allocPrint(arena, "a{d}", .{i}) });
        row.* = .{ .record = record, .input_keys = &.{"question"} };
    }
    return rows;
}

fn contextWith(recorder: *Recorder, arena: Allocator) Context {
    const handlers = [_]callback.Callback{recorder.handler()};
    // The slice must outlive the compile call; store it in the arena.
    const copied = arena.dupe(callback.Callback, &handlers) catch unreachable;
    return .{ .arena = arena, .callbacks = copied };
}

fn runNested(recorder: *Recorder, arena: Allocator, rows: []const Example) !bool {
    recorder.reset();
    var optimizer: optimize.BootstrapFewShot = .{
        .metric = metric,
        .max_bootstrapped_demos = 0,
        .max_labeled_demos = 1,
    };
    const result = optimizer.compile(Program, arena, contextWith(recorder, arena), .{}, null, rows);
    return if (result) |_| false else |_| true;
}

fn runDirectLabeled(recorder: *Recorder, arena: Allocator, rows: []const Example) !bool {
    recorder.reset();
    const optimizer: optimize.LabeledFewShot = .{ .k = 1 };
    const result = optimizer.compileWithContext(Program, arena, contextWith(recorder, arena), .{}, rows, .{});
    return if (result) |_| false else |_| true;
}

const Recursive = struct {
    pub const dspy_class_name = "Recursive";
};

fn recursiveCompile(recorder: *Recorder, arena: Allocator, ctx: Context, depth: usize, rows: []const Example) anyerror!Program {
    const optimizer: Recursive = .{};
    const key = std.hash.Wyhash.hash(0, @typeName(Recursive));
    if (callback.compileActive(ctx.compile_frame, key)) return recursiveInner(recorder, arena, ctx, depth, rows);
    var frame: callback.CompileFrame = .{ .key = key, .parent = ctx.compile_frame };
    const student: Program = .{};
    const started = optimize.startCompile(Recursive, &optimizer, ctx, rows, dszig.stream_status.View.borrow(Program, &student));
    var inner_ctx = ctx;
    inner_ctx.compile_frame = &frame;
    if (started) |call| inner_ctx.active_call = call.id;
    const result = recursiveInner(recorder, arena, inner_ctx, depth, rows);
    if (started) |call| {
        if (result) |*program| {
            call.end(.{ .compile = .{ .output = dszig.stream_status.View.borrow(Program, program) } });
        } else |err| {
            call.end(.{ .compile = .{ .failure = err } });
        }
    }
    return result;
}

fn recursiveInner(recorder: *Recorder, arena: Allocator, ctx: Context, depth: usize, rows: []const Example) anyerror!Program {
    if (depth == 0) return recursiveCompile(recorder, arena, ctx, depth + 1, rows);
    return .{};
}

fn runRecursive(recorder: *Recorder, arena: Allocator, rows: []const Example) !bool {
    recorder.reset();
    const result = recursiveCompile(recorder, arena, contextWith(recorder, arena), 0, rows);
    return if (result) |_| false else |_| true;
}

fn nullableInt(arena: Allocator, value_opt: ?usize) !Value {
    if (value_opt) |item| return .{ .integer = @intCast(item) };
    _ = arena;
    return .null;
}

fn eventValue(arena: Allocator, event: Event) !Value {
    var object: Record = .empty;
    const end_event = event.phase != .start;
    try object.ensureTotalCapacity(arena, 8);
    object.putAssumeCapacity("class", .{ .string = event.class_name });
    if (end_event) object.putAssumeCapacity("exception_exposed", .{ .bool = event.exception_exposed });
    object.putAssumeCapacity("ordinal", .{ .integer = @intCast(event.ordinal) });
    object.putAssumeCapacity("outcome", if (event.outcome) |outcome| .{ .string = @tagName(outcome) } else .null);
    if (end_event) object.putAssumeCapacity("output_type", if (event.output_type) |name| .{ .string = name } else .null);
    if (!end_event) object.putAssumeCapacity("student_type", if (event.student_type) |name| .{ .string = name } else .null);
    if (!end_event) object.putAssumeCapacity("trainset_type", if (event.trainset_type) |name| .{ .string = name } else .null);
    object.putAssumeCapacity("parent", try nullableInt(arena, event.parent));
    object.putAssumeCapacity("phase", .{ .string = @tagName(event.phase) });
    object.putAssumeCapacity("trainset_len", try nullableInt(arena, event.trainset_len));
    return .{ .object = object };
}

fn caseValue(arena: Allocator, name: []const u8, raised: bool, recorder: *const Recorder) !Value {
    var events: dszig.Array = .init(arena);
    try events.ensureTotalCapacity(recorder.len);
    for (recorder.events[0..recorder.len]) |event| events.appendAssumeCapacity(try eventValue(arena, event));
    var object: Record = .empty;
    try object.ensureTotalCapacity(arena, 3);
    object.putAssumeCapacity("events", .{ .array = events });
    object.putAssumeCapacity("name", .{ .string = name });
    object.putAssumeCapacity("raised", .{ .bool = raised });
    return .{ .object = object };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) {
        std.log.err("usage: compile_callbacks_consumer <native-out.json>", .{});
        return error.InvalidArguments;
    }
    var recorder: Recorder = .{};
    const one = try trainset(arena, 1);
    const zero = try trainset(arena, 0);
    var cases: dszig.Array = .init(arena);
    try cases.ensureTotalCapacity(5);

    var raised = try runNested(&recorder, arena, one);
    cases.appendAssumeCapacity(try caseValue(arena, "nested_success", raised, &recorder));
    raised = try runNested(&recorder, arena, zero);
    cases.appendAssumeCapacity(try caseValue(arena, "nested_failure_empty_trainset", raised, &recorder));
    raised = try runDirectLabeled(&recorder, arena, one);
    cases.appendAssumeCapacity(try caseValue(arena, "direct_labeled_success", raised, &recorder));
    raised = try runRecursive(&recorder, arena, one);
    cases.appendAssumeCapacity(try caseValue(arena, "recursive_same_optimizer_suppressed", raised, &recorder));

    recorder.reset();
    const no_callbacks: Context = .{ .arena = arena };
    const optimizer: optimize.LabeledFewShot = .{ .k = 1 };
    const silent_result = optimizer.compileWithContext(Program, arena, no_callbacks, .{}, one, .{});
    raised = if (silent_result) |_| false else |_| true;
    cases.appendAssumeCapacity(try caseValue(arena, "negative_no_callbacks", raised, &recorder));

    var root: Record = .empty;
    try root.ensureTotalCapacity(arena, 1);
    root.putAssumeCapacity("cases", .{ .array = cases });
    var rendered: std.Io.Writer.Allocating = .init(arena);
    try dszig.pyjson.writeJson(&rendered.writer, .{ .object = root }, .indent2);
    try rendered.writer.writeByte('\n');
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[1], .data = rendered.written() });
}
