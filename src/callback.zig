//! DSPy 3.5 `dspy.utils.callback`: start/end events around module, LM,
//! adapter format/parse, tool and evaluate calls.
//!
//! The active list is the settings list (`Context.callbacks`) followed by the
//! called instance's own list. Instance callbacks of a module never reach its
//! inner calls. Each start is followed by exactly one end, on success and on
//! every error path. With no active callback nothing is numbered or dispatched.
//!
//! Upstream (DSPy 3.5.1): dspy/utils/callback.py, dspy/utils/callback_context.py

const std = @import("std");
const assert = std.debug.assert;
const lm = @import("lm.zig");
const adapter = @import("adapter.zig");
const value = @import("value.zig");
const status = @import("stream_status.zig");
const Value = @import("runtime_value.zig").Value;
const Adapter = adapter.Adapter;
const Record = value.Record;

/// DSPy uses uuid4().hex; DSZig uses a nonzero process-unique counter.
pub const CallId = u64;

/// A payload's JSON form for exporters (OpenInference `input.value` and
/// `output.value`), written on demand into the caller's bounded writer.
pub const Json = struct {
    ptr: *const anyopaque,
    write_fn: *const fn (*const anyopaque, std.mem.Allocator, *std.json.Stringify) anyerror!void,

    pub fn write(self: Json, scratch: std.mem.Allocator, json: *std.json.Stringify) anyerror!void {
        return self.write_fn(self.ptr, scratch, json);
    }
};

pub const Start = union(enum) {
    /// `name` is the program type name.
    module: struct {
        instance: status.View,
        inputs: status.View,
        name: []const u8,
        /// Source class name (`ReAct`, `Predict`), as tracing spans name it.
        class_name: []const u8 = "",
        inputs_json: ?Json = null,
    },
    /// `request.messages` is the prompt.
    lm: struct { instance: lm.LM, request: *const lm.Request },
    adapter_format: struct { adapter: Adapter, signature: *const adapter.View, demos: []const Record, inputs: *const Record },
    /// `completion` is the raw model text.
    adapter_parse: struct { adapter: Adapter, signature: *const adapter.View, completion: []const u8 },
    tool: struct { name: []const u8, input: *const value.Record },
    /// `instance` is the evaluated program; `metadata` is `Evaluate.__call__`'s
    /// `callback_metadata`.
    evaluate: struct { instance: status.View, metadata: ?*const Record = null },
    /// `Teleprompter.compile`: `instance` is the optimizer. `student` and
    /// `trainset` are typed borrowed views of the compile inputs; handlers can
    /// recover them with `View.as` when they know the program type. The slice
    /// length is also exposed directly for type-erased exporters.
    compile: struct {
        instance: status.View,
        student: status.View,
        trainset: status.View,
        trainset_len: usize,
        name: []const u8,
        class_name: []const u8 = "",
    },
    /// `Embedder.__call__` (DSPy 3.5.1 `on_embedding_start`): `instance` is
    /// the Embedder, `inputs` a view of the `[]const []const u8` texts and
    /// `kwargs` the merged per-call keyword arguments.
    embedding: struct {
        instance: status.View,
        inputs: status.View,
        batch_size: isize,
        caching: bool,
        kwargs: *const Record,
    },
};

/// One synchronous compile frame in a `Context`. Walking the parent chain is
/// the native equivalent of DSPy `_ACTIVE_COMPILES` recursion suppression:
/// nested compile calls on the same optimizer invocation key do not emit a
/// second callback pair, while different optimizers remain parent/child calls.
pub const CompileFrame = struct {
    key: usize,
    parent: ?*const CompileFrame,
};

pub fn compileActive(frame: ?*const CompileFrame, key: usize) bool {
    var current = frame;
    while (current) |item| : (current = item.parent) {
        if (item.key == key) return true;
    }
    return false;
}

pub const End = union(enum) {
    module: union(enum) { output: status.View, failure: anyerror },
    /// `Completion.metadata` carries usage and finish_reason.
    lm: union(enum) { output: []const lm.Completion, failure: lm.Error },
    adapter_format: union(enum) { output: []const adapter.Message, failure: anyerror },
    adapter_parse: union(enum) { output: *const Record, failure: anyerror },
    tool: union(enum) { output: Value, failure: anyerror },
    /// `optimize.Evaluation` from `optimize` and `parallel.Evaluator`;
    /// `bootstrap_trace.EvaluateResult` from `bootstrapTraceData`.
    evaluate: union(enum) { output: status.View, failure: anyerror },
    /// The compiled program or optimizer result on success.
    compile: union(enum) { output: status.View, failure: anyerror },
    /// `output` views the result Matrix (`embedder.Matrix`) on success.
    embedding: union(enum) { output: status.View, failure: anyerror },
};

pub const Event = struct {
    call_id: CallId,
    /// DSPy ACTIVE_CALL_ID at start time; null at the outermost call.
    parent_call_id: ?CallId,
    phase: union(enum) { start: Start, end: End },
    /// JSON of a module end's output, when the program's type has one.
    output_json: ?Json = null,
};

/// Borrowed views are valid only during on_event. Handlers cannot fail (DSPy
/// logs and swallows handler exceptions); they must not allocate from
/// ctx.arena. Concurrent evaluation calls handlers from several threads.
/// Source `instance.__class__.__name__`: a `dspy_class_name` decl, else the
/// type's name without its namespace or generic arguments.
pub fn shortName(comptime T: type) []const u8 {
    if (@typeInfo(T) == .@"struct" and @hasDecl(T, "dspy_class_name")) return T.dspy_class_name;
    const full = @typeName(T);
    const generic = std.mem.indexOfScalar(u8, full, '(') orelse full.len;
    const dot = std.mem.lastIndexOfScalar(u8, full[0..generic], '.') orelse return full[0..generic];
    return full[dot + 1 .. generic];
}

pub const Callback = struct {
    context: *anyopaque,
    on_event: *const fn (context: *anyopaque, event: *const Event) void,
};

var next_call_id: std.atomic.Value(CallId) = .init(1);

/// A fresh nonzero process-unique call identifier.
pub fn nextCallId() CallId {
    const id = next_call_id.fetchAdd(1, .monotonic);
    // An identifier is never reused: exhaustion must precede wraparound.
    assert(id != 0 and id != std.math.maxInt(CallId));
    return id;
}

/// One started call. `end` must run exactly once.
pub const Call = struct {
    id: CallId,
    parent: ?CallId,
    settings: []const Callback,
    instance: []const Callback,

    pub fn end(call: Call, outcome: End) void {
        call.endJson(outcome, null);
    }

    pub fn endJson(call: Call, outcome: End, output_json: ?Json) void {
        // DSPy 3.5.1 (#11071): end handlers run in reverse order of the start
        // handlers (LIFO), so callbacks that set and reset state unwind cleanly.
        const event: Event = .{ .call_id = call.id, .parent_call_id = call.parent, .phase = .{ .end = outcome }, .output_json = output_json };
        // Strict reversal of the concatenated [settings..., instance...] start
        // sequence: instance tier backwards, then settings tier backwards.
        for (0..call.instance.len) |index| {
            const callback = call.instance[call.instance.len - 1 - index];
            callback.on_event(callback.context, &event);
        }
        for (0..call.settings.len) |index| {
            const callback = call.settings[call.settings.len - 1 - index];
            callback.on_event(callback.context, &event);
        }
    }

    fn dispatch(call: Call, event: *const Event) void {
        for (call.settings) |callback| callback.on_event(callback.context, event);
        for (call.instance) |callback| callback.on_event(callback.context, event);
    }
};

/// Number and announce a call, or return null when no callback is active.
/// `active` is the enclosing call (`Context.active_call`).
pub fn start(settings: []const Callback, instance: []const Callback, active: ?CallId, begin: Start) ?Call {
    if (settings.len == 0 and instance.len == 0) return null;
    const call: Call = .{ .id = nextCallId(), .parent = active, .settings = settings, .instance = instance };
    assert(call.parent != call.id);
    call.dispatch(&.{ .call_id = call.id, .parent_call_id = call.parent, .phase = .{ .start = begin } });
    return call;
}

test "unset callbacks number nothing" {
    const before = next_call_id.load(.monotonic);
    try std.testing.expect(start(&.{}, &.{}, null, .{ .tool = .{ .name = "t", .input = &Record.empty } }) == null);
    try std.testing.expectEqual(before, next_call_id.load(.monotonic));
}

test "settings callbacks run before instance callbacks with one id per call" {
    const Log = struct {
        seen: [4]struct { tag: u8, id: CallId, start: bool } = undefined,
        len: usize = 0,
        fn record(self: *@This(), tag: u8, event: *const Event) void {
            self.seen[self.len] = .{ .tag = tag, .id = event.call_id, .start = event.phase == .start };
            self.len += 1;
        }
        fn settings(context: *anyopaque, event: *const Event) void {
            record(@ptrCast(@alignCast(context)), 's', event);
        }
        fn instance(context: *anyopaque, event: *const Event) void {
            record(@ptrCast(@alignCast(context)), 'i', event);
        }
    };
    var log: Log = .{};
    const call = start(
        &.{.{ .context = &log, .on_event = Log.settings }},
        &.{.{ .context = &log, .on_event = Log.instance }},
        7,
        .{ .tool = .{ .name = "t", .input = &Record.empty } },
    ).?;
    try std.testing.expectEqual(@as(?CallId, 7), call.parent);
    call.end(.{ .tool = .{ .failure = error.ToolFailed } });
    try std.testing.expectEqual(@as(usize, 4), log.len);
    // Starts run settings-first; DSPy 3.5.1 ends run LIFO: instance, then settings.
    for (log.seen, "siis", [_]bool{ true, true, false, false }) |entry, tag, is_start| {
        try std.testing.expectEqual(tag, entry.tag);
        try std.testing.expectEqual(call.id, entry.id);
        try std.testing.expectEqual(is_start, entry.start);
    }
}
