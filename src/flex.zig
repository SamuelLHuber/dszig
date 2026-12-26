//! Native DSPy 3.5.1 `Flex(Sig)` module: code-as-parameter module whose full
//! Zig `module_src` is executed in a fresh `CodeInterpreter` (defaulting to the
//! zero-dependency Linux `ZigInterpreter`) per `forward()` call and can be
//! evolved end-to-end by `GEPA`.
//!
//! Upstream (DSPy 3.5.1):
//!   - dspy/predict/flex/flex.py
//!   - dspy/predict/flex/bridge.py
//!   - dspy/predict/flex/ctx.py
const std = @import("std");
const Allocator = std.mem.Allocator;
const ci = @import("code_interpreter.zig");
const lm = @import("lm.zig");
const predict = @import("predict.zig");
const pyjson = @import("pyjson.zig");
const runtime_value = @import("runtime_value.zig");
const signature = @import("signature.zig");
const value = @import("value.zig");
const zig_interpreter = @import("zig_interpreter.zig");

const Record = value.Record;
const Value = runtime_value.Value;

pub const FlexError = error{
    FlexExecutionFailed,
    FlexMissingSubmit,
    FlexInvalidOutput,
    FlexInvalidState,
};

pub const FlexOptions = struct {
    tools: []const ci.ToolBinding = &.{},
    interpreter_factory: ?ci.Factory = null,
    max_predictor_calls: u32 = 30,
    module_src: ?[]const u8 = null,
    /// Required when using the built-in Linux `ZigInterpreter` default factory
    /// without supplying an explicit `interpreter_factory`.
    io: ?std.Io = null,
    zig_options: zig_interpreter.Options = .{},
};

/// Native DSPy-parity `Flex(Sig)` module.
///
/// Stores `module_src` inside `state.instructions` with `state.is_code_component = true`
/// so `predict.namedPredictors` and `GEPA` discover, clone, trace, reflect on,
/// and optimize `Flex` seamlessly—both standalone and inside composite pipelines.
pub fn Flex(comptime Sig: type) type {
    return struct {
        const Self = @This();
        pub const is_dszig_predict = true;
        pub const is_dszig_flex = true;
        pub const Signature = Sig;
        pub const Input = Sig.Input;
        pub const Output = Sig.Output;

        state: predict.PredictState,
        tools: []const ci.ToolBinding = &.{},
        interpreter_factory: ?ci.Factory = null,
        max_predictor_calls: u32 = 30,
        io: ?std.Io = null,
        zig_options: zig_interpreter.Options = .{},

        pub fn init(arena: Allocator, options: FlexOptions) !Self {
            for (options.tools, 0..) |t, i| {
                if (t.name.len == 0) return error.InvalidToolName;
                if (ci.isReservedSandboxName(t.name)) return error.ReservedToolName;
                for (options.tools[0..i]) |prev| {
                    if (std.mem.eql(u8, prev.name, t.name)) return error.DuplicateToolName;
                }
            }

            const src = if (options.module_src) |provided|
                try arena.dupe(u8, provided)
            else
                try generateBaselineSource(arena, Sig, options.tools);

            const base: predict.Predict(Sig) = .{};
            var st = base.state;
            try st.forkSignatureClass(arena);
            st.instructions = src;
            st.is_code_component = true;

            return .{
                .state = st,
                .tools = options.tools,
                .interpreter_factory = options.interpreter_factory,
                .max_predictor_calls = options.max_predictor_calls,
                .io = options.io,
                .zig_options = options.zig_options,
            };
        }

        pub fn moduleSrc(self: *const Self) []const u8 {
            return self.state.instructions;
        }

        pub fn setModuleSrc(self: *Self, src: []const u8) void {
            self.state.instructions = src;
        }

        /// Mirror DSPy `Flex.dump_state()` -> `{"module_src": ...}`.
        pub fn dumpState(self: *const Self, arena: Allocator) Allocator.Error!Value {
            var rec: Record = .empty;
            try rec.put(arena, "module_src", .{ .string = self.state.instructions });
            return .{ .object = rec };
        }

        /// Mirror DSPy `Flex.load_state(state)`.
        pub fn loadState(self: *Self, state_val: Value) error{FlexInvalidState}!void {
            if (state_val != .object) return error.FlexInvalidState;
            const src_val = state_val.object.get("module_src") orelse return error.FlexInvalidState;
            if (src_val != .string or src_val.string.len == 0) return error.FlexInvalidState;
            self.state.instructions = src_val.string;
        }

        pub fn forward(self: *const Self, ctx: predict.Context, input: Input) anyerror!Output {
            const arena = ctx.arena;
            const input_record = try value.toRecord(arena, Input, input);

            const default_ci_factory: ?ci.Factory = if (self.interpreter_factory == null)
                if (self.io) |io_handle| blk: {
                    const default_zig = try arena.create(zig_interpreter.ZigInterpreterFactory);
                    default_zig.initInPlace(io_handle, self.zig_options);
                    break :blk default_zig.factory();
                } else null
            else
                null;

            const factory = try ci.resolveInterpreterFactory(
                null,
                self.interpreter_factory,
                default_ci_factory,
            );

            const interp = try factory.create();
            defer interp.shutdown();
            try interp.start();

            var sandbox: ci.SandboxSession = .{
                .ctx = ctx,
                .tools = self.tools,
                .max_calls = self.max_predictor_calls,
                .interpreter_factory = factory,
            };

            const exec_res = try interp.execute(arena, self.state.instructions, &input_record, &sandbox);
            switch (exec_res) {
                .final_output => |fin| {
                    if (fin.output != .object) {
                        try recordFailureTrace(&self.state, ctx, &input_record, "Flex submit output must be a JSON object.");
                        return error.FlexInvalidOutput;
                    }
                    const out_typed = value.fromRecord(arena, Output, &fin.output.object) catch |err| {
                        const msg = try std.fmt.allocPrint(arena, "Flex output conversion failed: {s}", .{@errorName(err)});
                        try recordFailureTrace(&self.state, ctx, &input_record, msg);
                        return err;
                    };
                    if (ctx.trace) |t| {
                        try t.recordLimited(
                            &self.state,
                            &input_record,
                            &fin.output.object,
                            &.{},
                            @intCast(@max(0, ctx.max_trace_size)),
                            false,
                        );
                    }
                    return out_typed;
                },
                .execution_error => |diag| {
                    try recordFailureTrace(&self.state, ctx, &input_record, diag);
                    return error.FlexExecutionFailed;
                },
                .text, .none => {
                    try recordFailureTrace(&self.state, ctx, &input_record, "Flex module returned without calling ctx.submit(...).");
                    return error.FlexMissingSubmit;
                },
            }
        }
    };
}

fn recordFailureTrace(
    state: *const predict.PredictState,
    ctx: predict.Context,
    input_record: *const Record,
    message: []const u8,
) !void {
    if (ctx.trace) |t| {
        var err_rec: Record = .empty;
        try err_rec.put(ctx.arena, "__flex_error__", .{ .string = message });
        try t.recordLimited(
            state,
            input_record,
            &err_rec,
            &.{},
            @intCast(@max(0, ctx.max_trace_size)),
            false,
        );
    }
}

/// Generate a valid baseline native Zig `module_src` for `Sig`, delegating to
/// `ctx.predict(...)` (or `ctx.rlm(...)` when host tools are configured).
pub fn generateBaselineSource(
    arena: Allocator,
    comptime Sig: type,
    tools: []const ci.ToolBinding,
) ![]const u8 {
    var sig_aw: std.Io.Writer.Allocating = .init(arena);
    inline for (Sig.input_fields_list, 0..) |field, i| {
        if (i > 0) try sig_aw.writer.writeAll(", ");
        try sig_aw.writer.print("{s}: {s}", .{ field.name, field.type_name });
    }
    try sig_aw.writer.writeAll(" -> ");
    inline for (Sig.output_fields_list, 0..) |field, i| {
        if (i > 0) try sig_aw.writer.writeAll(", ");
        try sig_aw.writer.print("{s}: {s}", .{ field.name, field.type_name });
    }
    const sig_str = try sig_aw.toOwnedSlice();

    var src_aw: std.Io.Writer.Allocating = .init(arena);
    try src_aw.writer.writeAll(
        \\const guest = @import("guest");
        \\
        \\pub fn run(ctx: *guest.Context) !void {
        \\    const env = try ctx.input();
        \\    const marker = "\"inputs\":";
        \\    const start = (guest.std.mem.indexOf(u8, env, marker) orelse return error.MissingInputs) + marker.len;
        \\    const state_marker = ",\"state\":";
        \\    const end = guest.std.mem.indexOfPos(u8, env, start, state_marker) orelse return error.MissingState;
        \\    const inputs_json = env[start..end];
        \\
    );
    if (tools.len > 0) {
        try src_aw.writer.writeAll("    const out = try ctx.rlm(");
        try writeZigStringLiteral(&src_aw.writer, sig_str);
        try src_aw.writer.writeAll(", ");
        try writeZigStringLiteral(&src_aw.writer, Sig.instructions);
        try src_aw.writer.writeAll(", inputs_json);\n");
    } else {
        try src_aw.writer.writeAll("    const out = try ctx.predict(");
        try writeZigStringLiteral(&src_aw.writer, sig_str);
        try src_aw.writer.writeAll(", ");
        try writeZigStringLiteral(&src_aw.writer, Sig.instructions);
        try src_aw.writer.writeAll(", inputs_json);\n");
    }
    try src_aw.writer.writeAll(
        \\    try ctx.submit(out);
        \\}
        \\
    );
    return src_aw.toOwnedSlice();
}

fn writeZigStringLiteral(writer: *std.Io.Writer, text: []const u8) std.Io.Writer.Error!void {
    try writer.writeByte('"');
    for (text) |c| switch (c) {
        '"' => try writer.writeAll("\\\""),
        '\\' => try writer.writeAll("\\\\"),
        '\n' => try writer.writeAll("\\n"),
        '\r' => try writer.writeAll("\\r"),
        '\t' => try writer.writeAll("\\t"),
        else => try writer.writeByte(c),
    };
    try writer.writeByte('"');
}

/// Strip optional markdown ```zig / ``` fences from a proposed Flex `module_src`.
pub fn stripZigCodeFence(raw: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    const marker = "```";
    const start = std.mem.indexOf(u8, trimmed, marker) orelse return trimmed;
    const after_open = trimmed[start + marker.len ..];
    const nl = std.mem.indexOfScalar(u8, after_open, '\n') orelse return trimmed;
    const body = after_open[nl + 1 ..];
    const end = std.mem.indexOf(u8, body, marker) orelse body.len;
    return std.mem.trim(u8, body[0..end], " \t\r\n");
}

test "Flex(Sig) baseline module_src executes end-to-end under Linux ZigInterpreter and supports dumpState/loadState" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const testing = std.testing;
    var arena_impl = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    const QA = signature.Signature(struct {
        pub const instructions = "Answer concisely.";
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { answer: []const u8 };
    });

    var script: lm.ScriptedLM = .{ .responses = &.{"<answer>\nParis\n</answer>"} };
    var flex = try Flex(QA).init(arena, .{ .io = testing.io });

    // Verify predict.namedPredictors discovers Flex as a code component.
    const preds = try predict.namedPredictors(arena, &flex);
    try testing.expectEqual(@as(usize, 1), preds.len);
    try testing.expect(preds[0].param.predict.is_code_component);

    // Run baseline generated Zig module_src under seccomp-bpf -> ctx.predict -> ctx.submit.
    const out = try flex.forward(
        .{ .workspace = @import("workspace.zig").forTests(), .arena = arena, .lm = script.lm(), .json_fallback = false },
        .{ .question = "Capital of France?" },
    );
    try testing.expectEqualStrings("Paris", out.answer);

    // Verify dumpState / loadState round-trip.
    const dumped = try flex.dumpState(arena);
    try testing.expect(dumped == .object);
    try testing.expectEqualStrings(flex.moduleSrc(), dumped.object.get("module_src").?.string);

    const custom_src =
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    try ctx.submit("{\"answer\":\"custom-zig-output\"}");
        \\}
    ;
    var new_state: Record = .empty;
    try new_state.put(arena, "module_src", .{ .string = custom_src });
    try flex.loadState(.{ .object = new_state });

    const out2 = try flex.forward(
        .{ .workspace = @import("workspace.zig").forTests(), .arena = arena, .lm = script.lm(), .json_fallback = false },
        .{ .question = "anything" },
    );
    try testing.expectEqualStrings("custom-zig-output", out2.answer);
}

test "GEPA optimizes Flex(Sig) native Zig module_src end-to-end and handles compile-error candidates" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const testing = std.testing;
    const gepa = @import("gepa.zig");
    const optimize = @import("optimize.zig");
    var arena_impl = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    const Task = signature.Signature(struct {
        pub const instructions = "Return the exact target token.";
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { answer: []const u8 };
    });

    const seed_src =
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    try ctx.submit("{\"answer\":\"wrong\"}");
        \\}
    ;
    const broken_proposal =
        \\<new_code>
        \\```zig
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    const bad: i32 = "syntax-or-type-error";
        \\    _ = bad;
        \\    _ = ctx;
        \\}
        \\```
        \\</new_code>
    ;
    const improved_proposal =
        \\<new_code>
        \\```zig
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    try ctx.submit("{\"answer\":\"target\"}");
        \\}
        \\```
        \\</new_code>
    ;

    const student = try Flex(Task).init(arena, .{
        .module_src = seed_src,
        .io = testing.io,
    });

    var dummy_lm: lm.ScriptedLM = .{ .responses = &.{} };
    var reflection_lm: lm.ScriptedLM = .{ .responses = &.{ broken_proposal, improved_proposal } };

    const Metric = struct {
        fn score(
            _: Allocator,
            gold: *const optimize.Example,
            pred: *const optimize.RecordPrediction,
            _: ?*const predict.Trace,
            _: ?[]const u8,
            _: ?*const predict.Trace.Step,
        ) value.ParseError!gepa.Feedback {
            const expected = (gold.record.get("answer") orelse return .{ .score = 0.0, .feedback = "missing gold" }).string;
            const actual_val = pred.fields().get("answer") orelse return .{ .score = 0.0, .feedback = "Flex failed or omitted answer; return {\"answer\":\"target\"}." };
            if (actual_val != .string) return .{ .score = 0.0, .feedback = "answer must be string" };
            if (std.mem.eql(u8, actual_val.string, expected)) {
                return .{ .score = 1.0, .feedback = "exact match" };
            }
            return .{ .score = 0.0, .feedback = "Expected answer 'target', got wrong value." };
        }
    };

    var ex_rec: Record = .empty;
    try ex_rec.put(arena, "question", .{ .string = "q1" });
    try ex_rec.put(arena, "answer", .{ .string = "target" });
    const trainset = [_]optimize.Example{
        .{ .record = ex_rec, .input_keys = &.{"question"} },
    };

    const opt: gepa.GEPA = .{
        .metric = Metric.score,
        .max_metric_calls = 8,
        .reflection_minibatch_size = 1,
        .seed = 0,
    };

    const ctx: predict.Context = .{
        .workspace = @import("workspace.zig").forTests(),
        .arena = arena,
        .lm = dummy_lm.lm(),
        .json_fallback = false,
    };
    const refl_ctx: predict.Context = .{
        .workspace = @import("workspace.zig").forTests(),
        .arena = arena,
        .lm = reflection_lm.lm(),
        .json_fallback = false,
    };

    const result = try opt.compile(Flex(Task), arena, ctx, student, &trainset, .{
        .reflection = refl_ctx,
    });
    // Evolved program must compile & execute to the improved output!
    const evolved_out = try result.program.forward(ctx, .{ .question = "q1" });
    try testing.expectEqualStrings("target", evolved_out.answer);
}
