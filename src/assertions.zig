//! Assertion backtracking (`dspy.Assert` / `dspy.Suggest`): an improvement
//! over DSPy 3.5.0, which removed the feature entirely (dspy/predict/retry.py
//! is commented out and upstream documentation marks assertions deprecated,
//! pointing at Refine). This implements the documented semantics in typed
//! TigerStyle form:
//!
//! - `assertTrue` is a hard constraint: failure unwinds the module with
//!   `error.AssertionFailed` after recording its message in the sink.
//! - `suggestTrue` is a soft constraint: failure only records the message;
//!   the module completes and the wrapper decides whether to retry.
//! - `Retry(P)` re-runs the module up to `max_backtracking_attempts` times,
//!   injecting the accumulated violation messages as a `feedback` input on
//!   every predictor call. Exhausted hard failures propagate; exhausted soft
//!   failures continue with the last output, matching the documented
//!   Assert-halts / Suggest-continues distinction.
//!
//! Semantic difference from the historical reference, documented because the
//! feature no longer exists upstream: DSPy 2.x modified the failing
//! predictor's signature with `past_<field>` inputs and a `feedback` input.
//! Typed Zig modules cannot rewrite one predictor's signature at runtime, so
//! the feedback input is injected on every predictor through the same scoped
//! preparation hook Refine uses for advice. The observable behavior — retry
//! with feedback, bounded attempts, hard/soft exhaustion — is the same.
//!
//! Upstream (DSPy 3.5.0): feature removed; see dspy/predict/retry.py.

const std = @import("std");
const predict = @import("predict.zig");
const signature = @import("signature.zig");
const value = @import("value.zig");
const Allocator = std.mem.Allocator;
const Value = @import("runtime_value.zig").Value;
const Record = value.Record;
const Context = predict.Context;

/// Records assertion violations during one module attempt. The wrapper owns
/// the storage; a module only appends messages through assertTrue/suggestTrue.
pub const Sink = struct {
    messages: std.ArrayList([]const u8) = .empty,
    hard_failed: bool = false,

    fn record(self: *Sink, arena: Allocator, msg: []const u8) Allocator.Error!void {
        try self.messages.append(arena, try arena.dupe(u8, msg));
    }
};

/// `dspy.Assert(condition, msg)`: hard constraint. Failure records the
/// message and returns error.AssertionFailed, unwinding the module.
pub fn assertTrue(ctx: Context, condition: bool, msg: []const u8) error{ AssertionFailed, OutOfMemory }!void {
    if (condition) return;
    if (ctx.assertion_sink) |sink| {
        try sink.record(ctx.arena, msg);
        sink.hard_failed = true;
    }
    return error.AssertionFailed;
}

/// `dspy.Suggest(condition, msg)`: soft constraint. Failure only records the
/// message in an active retry sink; the module continues normally.
pub fn suggestTrue(ctx: Context, condition: bool, msg: []const u8) Allocator.Error!void {
    if (condition) return;
    if (ctx.assertion_sink) |sink| try sink.record(ctx.arena, msg);
}

const feedback_field: signature.Field = .{
    .name = "feedback",
    .kind = .str,
    .type_name = "str",
    .desc = "Instructions: feedback on constraint violations from earlier attempts",
    .prefix = "Instructions:",
};

/// Preparation wrapper injecting one shared `feedback` input carrying the
/// accumulated violation messages into every predictor call of the retried
/// module, mirroring the reference's dynamic feedback input.
const FeedbackWrapper = struct {
    parent: ?predict.Preparation,
    text: []const u8,

    fn preparation(self: *const FeedbackWrapper) predict.Preparation {
        return .{ .ptr = self, .prepare_fn = prepare };
    }

    fn prepare(ptr: *const anyopaque, arena: Allocator, call: predict.PreparedCall) predict.Error!predict.PreparedCall {
        const self: *const FeedbackWrapper = @ptrCast(@alignCast(ptr));
        const inputs = try arena.create(Record);
        inputs.* = try call.inputs.clone(arena);
        try inputs.put(arena, "feedback", .{ .string = self.text });
        var view = call.view;
        const exists = for (view.inputs) |field| {
            if (std.mem.eql(u8, field.name, "feedback")) break true;
        } else false;
        if (!exists) {
            const fields = try arena.alloc(signature.Field, view.inputs.len + 1);
            @memcpy(fields[0..view.inputs.len], view.inputs);
            fields[view.inputs.len] = feedback_field;
            view.inputs = fields;
        }
        const prepared: predict.PreparedCall = .{ .signature_class = view.inputs.ptr, .view = view, .inputs = inputs };
        return if (self.parent) |parent| parent.apply(arena, prepared) else prepared;
    }
};

/// `dspy.Retry` equivalent: wrap a module so assertion violations inside its
/// forward trigger bounded backtracking retries with feedback injection.
pub fn Retry(comptime P: type) type {
    return struct {
        const Self = @This();
        pub const Input = P.Input;
        pub const Output = P.Output;
        pub const Options = struct {
            /// DSPy `max_backtracking_attempts` default was 2 retries.
            max_backtracking_attempts: usize = 2,
        };

        module: P,
        max_backtracking_attempts: usize,

        pub fn init(module: P, options: Options) Self {
            return .{ .module = module, .max_backtracking_attempts = options.max_backtracking_attempts };
        }

        pub fn forward(self: *Self, ctx: Context, input: Input) anyerror!Output {
            var feedback_text: std.ArrayList(u8) = .empty;
            var attempt: usize = 0;
            while (true) {
                var sink: Sink = .{};
                var attempt_ctx = ctx;
                attempt_ctx.assertion_sink = &sink;
                const has_feedback = feedback_text.items.len > 0;
                const wrapper: FeedbackWrapper = .{ .parent = ctx.preparation, .text = feedback_text.items };
                if (has_feedback) attempt_ctx.preparation = wrapper.preparation();

                const result = self.module.forward(attempt_ctx, input) catch |err| {
                    if (err != error.AssertionFailed) return err;
                    // Hard constraint violation: retry or propagate.
                    if (attempt >= self.max_backtracking_attempts) return error.AssertionFailed;
                    try appendMessages(ctx.arena, &feedback_text, sink.messages.items, attempt > 0);
                    attempt += 1;
                    continue;
                };
                if (sink.messages.items.len == 0) return result;
                // Soft violations remain: retry with feedback, or accept the
                // output once the budget is exhausted (Suggest continues).
                if (attempt >= self.max_backtracking_attempts) return result;
                try appendMessages(ctx.arena, &feedback_text, sink.messages.items, attempt > 0);
                attempt += 1;
            }
        }

        fn appendMessages(arena: Allocator, text: *std.ArrayList(u8), messages: []const []const u8, separate: bool) Allocator.Error!void {
            for (messages) |msg| {
                if (text.items.len > 0 or separate) try text.appendSlice(arena, "\n");
                try text.appendSlice(arena, msg);
            }
        }
    };
}

// --- tests -------------------------------------------------------------------

const testing = std.testing;
const lm_mod = @import("lm.zig");
const workspace = @import("workspace.zig");

const QA = signature.Signature(struct {
    pub const instructions = "Answer questions.";
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

const AssertingModule = struct {
    pub const Input = QA.Input;
    pub const Output = QA.Output;
    predictor: predict.Predict(QA) = .{},
    require_len: usize = 3,

    pub fn forward(self: *@This(), ctx: Context, input: Input) anyerror!Output {
        const out = try self.predictor.forward(ctx, input);
        try assertTrue(ctx, out.answer.len >= self.require_len, "answer too short");
        return out;
    }
};

const SuggestingModule = struct {
    pub const Input = QA.Input;
    pub const Output = QA.Output;
    predictor: predict.Predict(QA) = .{},
    require_len: usize = 3,

    pub fn forward(self: *@This(), ctx: Context, input: Input) anyerror!Output {
        const out = try self.predictor.forward(ctx, input);
        try suggestTrue(ctx, out.answer.len >= self.require_len, "answer too short");
        return out;
    }
};

fn completions(arena: Allocator, answers: []const []const u8) Allocator.Error![]const []const u8 {
    const out = try arena.alloc([]const u8, answers.len);
    for (answers, out) |answer, *slot| {
        slot.* = try std.fmt.allocPrint(arena, "<answer>{s}</answer>", .{answer});
    }
    return out;
}

test "hard assertion retries with feedback then succeeds" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var script: lm_mod.ScriptedLM = .{ .responses = try completions(arena, &.{ "hi", "long enough" }) };
    var module: Retry(AssertingModule) = .init(.{}, .{});
    const ctx: Context = .{ .workspace = workspace.forTests(), .arena = arena, .lm = script.lm() };
    const out = try module.forward(ctx, .{ .question = "q" });
    try testing.expectEqualStrings("long enough", out.answer);
    try testing.expectEqual(@as(usize, 2), script.index);
}

test "hard assertion exhausts attempts and propagates AssertionFailed" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var script: lm_mod.ScriptedLM = .{ .responses = try completions(arena, &.{ "hi", "no", "ah" }) };
    var module: Retry(AssertingModule) = .init(.{}, .{});
    const ctx: Context = .{ .workspace = workspace.forTests(), .arena = arena, .lm = script.lm() };
    try testing.expectError(error.AssertionFailed, module.forward(ctx, .{ .question = "q" }));
    // 1 initial attempt + 2 backtracking retries = 3 LM calls.
    try testing.expectEqual(@as(usize, 3), script.index);
}

test "soft suggestion exhausts attempts and continues with the violating output" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var script: lm_mod.ScriptedLM = .{ .responses = try completions(arena, &.{ "hi", "no", "ah" }) };
    var module: Retry(SuggestingModule) = .init(.{}, .{});
    const ctx: Context = .{ .workspace = workspace.forTests(), .arena = arena, .lm = script.lm() };
    const out = try module.forward(ctx, .{ .question = "q" });
    try testing.expectEqualStrings("ah", out.answer);
    try testing.expectEqual(@as(usize, 3), script.index);
}

test "passing assertion costs exactly one attempt" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var script: lm_mod.ScriptedLM = .{ .responses = try completions(arena, &.{"plenty long"}) };
    var module: Retry(AssertingModule) = .init(.{}, .{});
    const ctx: Context = .{ .workspace = workspace.forTests(), .arena = arena, .lm = script.lm() };
    const out = try module.forward(ctx, .{ .question = "q" });
    try testing.expectEqualStrings("plenty long", out.answer);
    try testing.expectEqual(@as(usize, 1), script.index);
}

test "retries inject the violation messages as a feedback input" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    var history: lm_mod.History = .{ .arena = arena };
    var script: lm_mod.ScriptedLM = .{ .responses = try completions(arena, &.{ "hi", "long enough" }), .history = &history };
    var module: Retry(AssertingModule) = .init(.{}, .{});
    const ctx: Context = .{ .workspace = workspace.forTests(), .arena = arena, .lm = script.lm() };
    _ = try module.forward(ctx, .{ .question = "q" });
    try testing.expectEqual(@as(usize, 2), history.requests.items.len);
    const second = history.requests.items[1];
    var found = false;
    for (second.messages) |message| {
        if (std.mem.indexOf(u8, message.content.text, "answer too short") != null) found = true;
    }
    try testing.expect(found);
}
