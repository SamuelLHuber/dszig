//! Abstract CodeInterpreter protocol and host-side SandboxSession facade for
//! RLM and Flex code execution.
//!
//! Upstream (DSPy 3.5.1):
//!   - dspy/primitives/code_interpreter.py
//!   - dspy/primitives/facade.py
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const adapter = @import("adapter.zig");
const history_mod = @import("history.zig");
const lm = @import("lm.zig");
const predict = @import("predict.zig");
const pyjson = @import("pyjson.zig");
const react = @import("react.zig");
const rlm = @import("rlm.zig");
const runtime_value = @import("runtime_value.zig");
const signature = @import("signature.zig");
const value = @import("value.zig");

const Field = signature.Field;
const History = history_mod.History;
const Record = value.Record;
const Value = runtime_value.Value;

/// Canonical `dspy.FinalOutput` type shared with `rlm.zig`.
pub const FinalOutput = rlm.FinalOutput;

/// Terminal failure that submitted code cannot repair: invalid host setup,
/// process/protocol failure, or exhausted interpreter resources.
pub const CodeInterpreterError = error{
    OutOfMemory,
    UnsupportedPlatform,
    InterpreterNotStarted,
    InterpreterClosed,
    InterpreterSetupFailed,
    InterpreterProcessFailed,
    InterpreterProtocolError,
    InterpreterTimeout,
    CallBudgetExceeded,
    ReservedToolName,
    DuplicateToolName,
    InvalidToolName,
    UnknownTool,
    InvalidSignature,
    InvalidJson,
    LMError,
    Canceled,
};

/// Recoverable error raised by code running inside a healthy interpreter
/// (syntax/compile error, runtime panic/error, or tool failure).
pub const CodeExecutionError = error{
    SyntaxError,
    CompileError,
    RuntimeError,
    ToolExecutionError,
    SubModelCallLimit,
    EmptySubModelPrompt,
};

/// Result returned by `CodeInterpreter.execute`.
pub const ExecuteResult = union(enum) {
    none,
    text: []const u8,
    final_output: FinalOutput,
    execution_error: []const u8,
};

/// Host-side tool callable exposed by name inside a sandboxed interpreter.
pub const ToolBinding = struct {
    name: []const u8,
    desc: []const u8 = "",
    context: *anyopaque,
    call: *const fn (context: *anyopaque, ctx: predict.Context, args: *const Record) anyerror!Value,

    /// Wrap a compile-time `react.Tool` as a host `ToolBinding`.
    pub fn fromReactTool(comptime t: react.Tool) ToolBinding {
        const Dummy = struct {
            var tag: u8 = 0;
            fn invoke(_: *anyopaque, ctx: predict.Context, args: *const Record) anyerror!Value {
                return t.call(ctx, args);
            }
        };
        return .{
            .name = t.name,
            .desc = t.desc,
            .context = &Dummy.tag,
            .call = Dummy.invoke,
        };
    }
};

/// Reserved capability names handled by `SandboxSession`.
pub const cap_llm_query = "__dszig_llm_query";
pub const cap_llm_query_batched = "__dszig_llm_query_batched";
pub const cap_history = "__dszig_history";
pub const cap_predict = "__dszig_predict";
pub const cap_cot = "__dszig_cot";
pub const cap_react = "__dszig_react";
pub const cap_rlm = "__dszig_rlm";

pub fn isReservedSandboxName(name: []const u8) bool {
    if (name.len == 0) return true;
    if (std.mem.eql(u8, name, "dspy")) return true;
    if (std.mem.startsWith(u8, name, "_dspy")) return true;
    if (std.mem.startsWith(u8, name, "__dspy")) return true;
    if (std.mem.startsWith(u8, name, "__dszig_")) return true;
    for ([_][]const u8{
        "llm_query",
        "llm_query_batched",
        "SUBMIT",
        "print",
        "history",
        "history_processor",
        "interpreter_factory",
    }) |reserved| {
        if (std.mem.eql(u8, name, reserved)) return true;
    }
    return false;
}

/// Abstract interpreter protocol matching `dspy.CodeInterpreter`.
pub const CodeInterpreter = struct {
    ptr: *anyopaque,
    start_fn: *const fn (*anyopaque) CodeInterpreterError!void,
    execute_fn: *const fn (
        *anyopaque,
        arena: Allocator,
        code: []const u8,
        variables: *const Record,
        session: ?*SandboxSession,
    ) CodeInterpreterError!ExecuteResult,
    shutdown_fn: *const fn (*anyopaque) void,
    execution_instructions_text: []const u8 = "",

    pub fn start(self: CodeInterpreter) CodeInterpreterError!void {
        return self.start_fn(self.ptr);
    }

    pub fn execute(
        self: CodeInterpreter,
        arena: Allocator,
        code: []const u8,
        variables: *const Record,
        session: ?*SandboxSession,
    ) CodeInterpreterError!ExecuteResult {
        return self.execute_fn(self.ptr, arena, code, variables, session);
    }

    pub fn shutdown(self: CodeInterpreter) void {
        self.shutdown_fn(self.ptr);
    }

    pub fn executionInstructions(self: CodeInterpreter) []const u8 {
        return self.execution_instructions_text;
    }
};

/// Zero-argument factory returning a fresh `CodeInterpreter` per session.
pub const Factory = struct {
    ptr: *anyopaque,
    create_fn: *const fn (*anyopaque) CodeInterpreterError!CodeInterpreter,
    execution_instructions_text: []const u8 = "",

    pub fn create(self: Factory) CodeInterpreterError!CodeInterpreter {
        return self.create_fn(self.ptr);
    }

    pub fn executionInstructions(self: Factory) []const u8 {
        return self.execution_instructions_text;
    }
};

/// Resolve which interpreter factory a module receives:
/// explicit argument, else configured default, else fallback default.
/// Matches `dspy.primitives.code_interpreter.resolve_interpreter_factory`.
pub fn resolveInterpreterFactory(
    explicit: ?Factory,
    configured: ?Factory,
    default: ?Factory,
) CodeInterpreterError!Factory {
    if (explicit) |f| return f;
    if (configured) |f| return f;
    if (default) |f| return f;
    return error.InterpreterSetupFailed;
}

pub fn parseJsonValue(arena: Allocator, text: []const u8) CodeInterpreterError!Value {
    return std.json.parseFromSliceLeaky(Value, arena, text, .{}) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidJson,
    };
}

pub fn stringifyJsonValue(arena: Allocator, val: Value) CodeInterpreterError![]const u8 {
    var aw: std.Io.Writer.Allocating = .init(arena);
    pyjson.writeJson(&aw.writer, val, .minified) catch |err| switch (err) {
        error.WriteFailed => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    return aw.toOwnedSlice() catch error.OutOfMemory;
}

/// Host-side bridge connecting sandboxed guest code to host LMs, tools,
/// REPL history, and bridged DSZig sub-agents (`Predict`, `ChainOfThought`,
/// `ReAct`, recursive `RLM`).
pub const SandboxSession = struct {
    ctx: predict.Context,
    sub_lm: ?lm.LM = null,
    tools: []const ToolBinding = &.{},
    max_calls: ?u32 = 100,
    calls_used: u32 = 0,
    history: ?*const History = null,
    interpreter_factory: ?Factory = null,
    recursion_depth: u8 = 0,
    max_recursion_depth: u8 = 3,
    last_lm_error: ?anyerror = null,

    pub const max_tools: usize = 64;

    pub fn validateTools(tools: []const ToolBinding) CodeInterpreterError!void {
        if (tools.len > max_tools) return error.InterpreterSetupFailed;
        for (tools, 0..) |t, i| {
            if (t.name.len == 0) return error.InvalidToolName;
            if (isReservedSandboxName(t.name)) return error.ReservedToolName;
            for (tools[0..i]) |prev| {
                if (std.mem.eql(u8, prev.name, t.name)) return error.DuplicateToolName;
            }
        }
    }

    pub fn reserve(self: *SandboxSession, count: u32) CodeInterpreterError!void {
        if (self.max_calls) |limit| {
            if (count > limit - self.calls_used) return error.CallBudgetExceeded;
        }
        self.calls_used += count;
    }

    pub fn effectiveSubLM(self: *const SandboxSession) lm.LM {
        return self.sub_lm orelse self.ctx.lm;
    }

    /// Dispatch a capability RPC call from the guest (`tool_call` frame).
    /// Returns a JSON-encoded string allocated in `arena`.
    pub fn dispatchCapability(
        self: *SandboxSession,
        arena: Allocator,
        name: []const u8,
        argument_json: []const u8,
    ) anyerror![]const u8 {
        if (std.mem.eql(u8, name, cap_llm_query)) {
            return self.handleLlmQuery(arena, argument_json);
        }
        if (std.mem.eql(u8, name, cap_llm_query_batched)) {
            return self.handleLlmQueryBatched(arena, argument_json);
        }
        if (std.mem.eql(u8, name, cap_history)) {
            return self.handleHistory(arena);
        }
        if (std.mem.eql(u8, name, cap_predict)) {
            return self.handlePredict(arena, argument_json, false);
        }
        if (std.mem.eql(u8, name, cap_cot)) {
            return self.handlePredict(arena, argument_json, true);
        }
        if (std.mem.eql(u8, name, cap_react)) {
            return self.handleReAct(arena, argument_json);
        }
        if (std.mem.eql(u8, name, cap_rlm)) {
            return self.handleSubRlm(arena, argument_json);
        }
        for (self.tools) |t| {
            if (std.mem.eql(u8, t.name, name)) {
                const parsed = try parseJsonValue(arena, argument_json);
                const args_rec: Record = switch (parsed) {
                    .object => |obj| obj,
                    else => return error.InvalidJson,
                };
                const result = try t.call(t.context, self.ctx, &args_rec);
                return stringifyJsonValue(arena, result);
            }
        }
        return error.UnknownTool;
    }

    fn handleLlmQuery(self: *SandboxSession, arena: Allocator, argument_json: []const u8) anyerror![]const u8 {
        const parsed = try parseJsonValue(arena, argument_json);
        const prompt = switch (parsed) {
            .string => |s| s,
            .object => |obj| blk: {
                const p = obj.get("prompt") orelse return error.InvalidJson;
                if (p != .string) return error.InvalidJson;
                break :blk p.string;
            },
            else => return error.InvalidJson,
        };
        if (prompt.len == 0) return error.EmptySubModelPrompt;
        try self.reserve(1);
        const text = self.effectiveSubLM().complete(arena, .{
            .messages = &.{.{ .role = .user, .content = .{ .text = prompt } }},
            .usage_tracker = self.ctx.usage_tracker,
            .usage_failure = self.ctx.usage_failure,
        }) catch |err| {
            self.last_lm_error = err;
            return err;
        };
        return stringifyJsonValue(arena, .{ .string = text });
    }

    fn handleLlmQueryBatched(self: *SandboxSession, arena: Allocator, argument_json: []const u8) anyerror![]const u8 {
        const parsed = try parseJsonValue(arena, argument_json);
        const prompts_val = switch (parsed) {
            .array => parsed,
            .object => |obj| obj.get("prompts") orelse return error.InvalidJson,
            else => return error.InvalidJson,
        };
        if (prompts_val != .array) return error.InvalidJson;
        const items = prompts_val.array.items;
        if (items.len > std.math.maxInt(u32)) return error.CallBudgetExceeded;
        try self.reserve(@intCast(items.len));
        var outputs = runtime_value.Array.init(arena);
        try outputs.ensureTotalCapacity(items.len);
        const model = self.effectiveSubLM();
        for (items) |item| {
            if (item != .string) return error.InvalidJson;
            const reply = model.complete(arena, .{
                .messages = &.{.{ .role = .user, .content = .{ .text = item.string } }},
                .usage_tracker = self.ctx.usage_tracker,
                .usage_failure = self.ctx.usage_failure,
            }) catch |err| switch (err) {
                error.LMFailure => "[ERROR] LMFailure",
                else => {
                    self.last_lm_error = err;
                    return err;
                },
            };
            outputs.appendAssumeCapacity(.{ .string = reply });
        }
        return stringifyJsonValue(arena, .{ .array = outputs });
    }

    fn handleHistory(self: *SandboxSession, arena: Allocator) anyerror![]const u8 {
        if (self.history) |h| {
            const val = try h.toValue(arena);
            return stringifyJsonValue(arena, val);
        }
        var empty_obj: Record = .empty;
        try empty_obj.put(arena, "messages", .{ .array = runtime_value.Array.init(arena) });
        return stringifyJsonValue(arena, .{ .object = empty_obj });
    }

    fn untracedCtx(self: *const SandboxSession) predict.Context {
        var c = self.ctx;
        c.trace = null;
        return c;
    }

    fn handlePredict(
        self: *SandboxSession,
        arena: Allocator,
        argument_json: []const u8,
        chain_of_thought: bool,
    ) anyerror![]const u8 {
        const parsed = try parseJsonValue(arena, argument_json);
        if (parsed != .object) return error.InvalidJson;
        const sig_val = parsed.object.get("signature") orelse return error.InvalidJson;
        if (sig_val != .string) return error.InvalidJson;
        const instructions = if (parsed.object.get("instructions")) |iv|
            (if (iv == .string) iv.string else "")
        else
            "";
        const inputs_val = parsed.object.get("inputs") orelse Value{ .object = .empty };
        if (inputs_val != .object) return error.InvalidJson;

        try self.reserve(1);
        const state = try buildDynamicPredictState(arena, sig_val.string, instructions, chain_of_thought);
        const out_rec = state.call(self.untracedCtx(), &inputs_val.object) catch |err| {
            self.last_lm_error = err;
            return err;
        };
        return stringifyJsonValue(arena, .{ .object = out_rec });
    }

    fn handleReAct(self: *SandboxSession, arena: Allocator, argument_json: []const u8) anyerror![]const u8 {
        const parsed = try parseJsonValue(arena, argument_json);
        if (parsed != .object) return error.InvalidJson;
        const sig_val = parsed.object.get("signature") orelse return error.InvalidJson;
        if (sig_val != .string) return error.InvalidJson;
        const instructions = if (parsed.object.get("instructions")) |iv|
            (if (iv == .string) iv.string else "")
        else
            "";
        const inputs_val = parsed.object.get("inputs") orelse Value{ .object = .empty };
        if (inputs_val != .object) return error.InvalidJson;
        const max_iters: u32 = if (parsed.object.get("max_iters")) |mv|
            (if (mv == .integer and mv.integer > 0 and mv.integer <= 32) @intCast(mv.integer) else 5)
        else
            5;

        // Filter allowed tool names if provided; otherwise expose all session tools.
        var allowed_tools: std.ArrayList(ToolBinding) = .empty;
        if (parsed.object.get("tools")) |tv| {
            if (tv != .array) return error.InvalidJson;
            for (tv.array.items) |item| {
                if (item != .string) return error.InvalidJson;
                for (self.tools) |t| {
                    if (std.mem.eql(u8, t.name, item.string)) {
                        try allowed_tools.append(arena, t);
                    }
                }
            }
        } else {
            try allowed_tools.appendSlice(arena, self.tools);
        }

        // Build a compact tool-calling loop over runtime PredictState.
        var tool_desc: std.ArrayList(u8) = .empty;
        for (allowed_tools.items) |t| {
            try tool_desc.appendSlice(arena, "- ");
            try tool_desc.appendSlice(arena, t.name);
            if (t.desc.len > 0) {
                try tool_desc.appendSlice(arena, ": ");
                try tool_desc.appendSlice(arena, t.desc);
            }
            try tool_desc.append(arena, '\n');
        }
        const react_instr = try std.fmt.allocPrint(
            arena,
            "{s}\nAvailable tools (call via tool_name + tool_args_json, or set tool_name=\"finish\" when ready):\n{s}",
            .{ instructions, tool_desc.items },
        );
        const step_state = try buildDynamicPredictState(
            arena,
            "inputs_json, trajectory -> next_thought, next_tool_name, next_tool_args_json",
            react_instr,
            false,
        );
        const inputs_json = try stringifyJsonValue(arena, inputs_val);
        var trajectory: std.ArrayList(u8) = .empty;

        for (0..max_iters) |step| {
            try self.reserve(1);
            var step_in: Record = .empty;
            try step_in.put(arena, "inputs_json", .{ .string = inputs_json });
            try step_in.put(arena, "trajectory", .{ .string = trajectory.items });
            const step_out = step_state.call(self.untracedCtx(), &step_in) catch |err| {
                self.last_lm_error = err;
                return err;
            };
            const thought = if (step_out.get("next_thought")) |v| (if (v == .string) v.string else "") else "";
            const tname = if (step_out.get("next_tool_name")) |v| (if (v == .string) v.string else "finish") else "finish";
            const targs = if (step_out.get("next_tool_args_json")) |v| (if (v == .string) v.string else "{}") else "{}";
            if (std.mem.eql(u8, tname, "finish")) break;

            var obs: []const u8 = "Unknown tool";
            for (allowed_tools.items) |t| {
                if (std.mem.eql(u8, t.name, tname)) {
                    const parsed_args = parseJsonValue(arena, targs) catch Value{ .object = .empty };
                    const rec: Record = if (parsed_args == .object) parsed_args.object else Record.empty;
                    const res = t.call(t.context, self.ctx, &rec) catch |err| {
                        obs = @errorName(err);
                        break;
                    };
                    obs = try stringifyJsonValue(arena, res);
                    break;
                }
            }
            const line = try std.fmt.allocPrint(
                arena,
                "Step {d}: thought={s} tool={s}({s}) -> {s}\n",
                .{ step + 1, thought, tname, targs, obs },
            );
            try trajectory.appendSlice(arena, line);
        }

        // Extract final typed outputs matching the requested signature.
        try self.reserve(1);
        const extract_instr = try std.fmt.allocPrint(
            arena,
            "{s}\nTrajectory:\n{s}",
            .{ instructions, trajectory.items },
        );
        const final_state = try buildDynamicPredictState(arena, sig_val.string, extract_instr, false);
        const final_out = final_state.call(self.untracedCtx(), &inputs_val.object) catch |err| {
            self.last_lm_error = err;
            return err;
        };
        return stringifyJsonValue(arena, .{ .object = final_out });
    }

    fn handleSubRlm(self: *SandboxSession, arena: Allocator, argument_json: []const u8) anyerror![]const u8 {
        if (self.recursion_depth >= self.max_recursion_depth) return error.CallBudgetExceeded;
        const factory = self.interpreter_factory orelse return error.InterpreterSetupFailed;
        const parsed = try parseJsonValue(arena, argument_json);
        if (parsed != .object) return error.InvalidJson;
        const sig_val = parsed.object.get("signature") orelse return error.InvalidJson;
        if (sig_val != .string) return error.InvalidJson;
        const instructions = if (parsed.object.get("instructions")) |iv|
            (if (iv == .string) iv.string else "")
        else
            "";
        const inputs_val = parsed.object.get("inputs") orelse Value{ .object = .empty };
        if (inputs_val != .object) return error.InvalidJson;
        const max_iters: u32 = if (parsed.object.get("max_iters")) |mv|
            (if (mv == .integer and mv.integer > 0 and mv.integer <= 16) @intCast(mv.integer) else 6)
        else
            6;

        const interp = try factory.create();
        defer interp.shutdown();
        try interp.start();

        var child_session: SandboxSession = .{
            .ctx = self.ctx,
            .sub_lm = self.sub_lm,
            .tools = self.tools,
            .max_calls = if (self.max_calls) |limit| limit -| self.calls_used else null,
            .calls_used = 0,
            .history = null,
            .interpreter_factory = factory,
            .recursion_depth = self.recursion_depth + 1,
            .max_recursion_depth = self.max_recursion_depth,
        };
        defer self.calls_used += child_session.calls_used;

        var tool_desc: std.ArrayList(u8) = .empty;
        if (self.tools.len > 0) {
            try tool_desc.appendSlice(arena, "\nAvailable host tools (call via `ctx.tool(name, args_json)`):\n");
            for (self.tools) |t| {
                try tool_desc.appendSlice(arena, "- ");
                try tool_desc.appendSlice(arena, t.name);
                if (t.desc.len > 0) {
                    try tool_desc.appendSlice(arena, ": ");
                    try tool_desc.appendSlice(arena, t.desc);
                }
                try tool_desc.append(arena, '\n');
            }
        }
        const action_instr = try std.fmt.allocPrint(
            arena,
            "Sub-RLM for signature `{s}`. {s}{s}\n{s}",
            .{ sig_val.string, instructions, tool_desc.items, interp.executionInstructions() },
        );
        const action_state = try buildDynamicPredictState(
            arena,
            "inputs_json, repl_history, iteration -> reasoning, code",
            action_instr,
            false,
        );
        const inputs_json = try stringifyJsonValue(arena, inputs_val);
        var traj: std.ArrayList(u8) = .empty;

        for (0..max_iters) |i| {
            try child_session.reserve(1);
            var step_in: Record = .empty;
            try step_in.put(arena, "inputs_json", .{ .string = inputs_json });
            try step_in.put(arena, "repl_history", .{ .string = traj.items });
            try step_in.put(arena, "iteration", .{ .string = try std.fmt.allocPrint(arena, "{d}/{d}", .{ i + 1, max_iters }) });
            const act = try action_state.call(self.untracedCtx(), &step_in);
            const code_str = if (act.get("code")) |v| (if (v == .string) v.string else "") else "";
            const exec_res = try interp.execute(arena, code_str, &inputs_val.object, &child_session);
            switch (exec_res) {
                .final_output => |fin| return stringifyJsonValue(arena, fin.output),
                .text => |t| {
                    try traj.appendSlice(arena, t);
                    try traj.append(arena, '\n');
                },
                .execution_error => |e| {
                    try traj.appendSlice(arena, "[ERROR] ");
                    try traj.appendSlice(arena, e);
                    try traj.append(arena, '\n');
                },
                .none => {},
            }
        }
        // Fallback extract
        try child_session.reserve(1);
        const extract_instr = try std.fmt.allocPrint(arena, "{s}\nREPL output:\n{s}", .{ instructions, traj.items });
        const final_state = try buildDynamicPredictState(arena, sig_val.string, extract_instr, false);
        const final_out = try final_state.call(self.untracedCtx(), &inputs_val.object);
        return stringifyJsonValue(arena, .{ .object = final_out });
    }
};

/// Parse a DSPy-style signature string `"a: str, b: int -> c: str, d: float"`
/// into a runtime `predict.PredictState`.
pub fn buildDynamicPredictState(
    arena: Allocator,
    sig_str: []const u8,
    instructions: []const u8,
    chain_of_thought: bool,
) CodeInterpreterError!predict.PredictState {
    const arrow = std.mem.indexOf(u8, sig_str, "->") orelse return error.InvalidSignature;
    const lhs = std.mem.trim(u8, sig_str[0..arrow], " \t\r\n");
    const rhs = std.mem.trim(u8, sig_str[arrow + 2 ..], " \t\r\n");
    if (rhs.len == 0) return error.InvalidSignature;

    var fields: std.ArrayList(Field) = .empty;
    var input_count: usize = 0;

    if (lhs.len > 0) {
        const in_parts = try splitTopLevelCommas(arena, lhs);
        for (in_parts) |raw| {
            const trimmed = std.mem.trim(u8, raw, " \t\r\n");
            if (trimmed.len == 0) continue;
            try fields.append(arena, try parseFieldSpec(arena, trimmed));
            input_count += 1;
        }
    }

    if (chain_of_thought) {
        try fields.append(arena, .{
            .name = "reasoning",
            .kind = .str,
            .type_name = "str",
            .desc = "",
            .prefix = "Reasoning:",
            .reasoning_type = true,
            .dspy_type = true,
            .native_reasoning = true,
        });
    }

    var out_count: usize = 0;
    const out_parts = try splitTopLevelCommas(arena, rhs);
    for (out_parts) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len == 0) continue;
        try fields.append(arena, try parseFieldSpec(arena, trimmed));
        out_count += 1;
    }
    if (out_count == 0) return error.InvalidSignature;

    const field_slice = try fields.toOwnedSlice(arena);
    const descs = try arena.alloc([]const u8, field_slice.len);
    const prefixes = try arena.alloc([]const u8, field_slice.len);
    for (field_slice, descs, prefixes) |f, *d, *p| {
        d.* = f.desc;
        p.* = f.prefix;
    }
    const identity = try arena.create(u8);
    identity.* = 0;
    return .{
        .signature_class = identity,
        .fields = field_slice,
        .input_count = input_count,
        .instructions = try arena.dupe(u8, instructions),
        .descs = descs,
        .prefixes = prefixes,
    };
}

fn splitTopLevelCommas(arena: Allocator, text: []const u8) Allocator.Error![]const []const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    var depth: usize = 0;
    var start: usize = 0;
    for (text, 0..) |c, i| {
        switch (c) {
            '[', '(', '{' => depth += 1,
            ']', ')', '}' => depth -|= 1,
            ',' => if (depth == 0) {
                try parts.append(arena, text[start..i]);
                start = i + 1;
            },
            else => {},
        }
    }
    try parts.append(arena, text[start..]);
    return parts.toOwnedSlice(arena);
}

fn parseFieldSpec(arena: Allocator, spec: []const u8) CodeInterpreterError!Field {
    var name = spec;
    var type_str: []const u8 = "str";
    if (std.mem.indexOfScalar(u8, spec, ':')) |colon| {
        name = std.mem.trim(u8, spec[0..colon], " \t\r\n");
        type_str = std.mem.trim(u8, spec[colon + 1 ..], " \t\r\n");
    }
    if (name.len == 0) return error.InvalidSignature;
    const dup_name = try arena.dupe(u8, name);
    const prefix = try formatPrefix(arena, dup_name);
    const kind: signature.Kind = if (std.mem.eql(u8, type_str, "int") or std.mem.eql(u8, type_str, "i64"))
        .int
    else if (std.mem.eql(u8, type_str, "float") or std.mem.eql(u8, type_str, "f64"))
        .float
    else if (std.mem.eql(u8, type_str, "bool"))
        .boolean
    else if (std.mem.eql(u8, type_str, "list[str]"))
        .str_list
    else if (std.mem.startsWith(u8, type_str, "list"))
        .json
    else if (std.mem.eql(u8, type_str, "dict[str, str]") or std.mem.eql(u8, type_str, "dict[str,str]"))
        .str_dict
    else if (std.mem.startsWith(u8, type_str, "dict"))
        .json_object
    else
        .str;
    return .{
        .name = dup_name,
        .kind = kind,
        .type_name = try arena.dupe(u8, type_str),
        .desc = "",
        .prefix = prefix,
        .schema = if (kind == .json) "{\"type\":\"array\"}" else "",
        .xml_schema = if (kind == .json) "{\"type\":\"array\"}" else "",
        .validate = if (kind == .json) validateJsonArray else null,
        .xml_validate = if (kind == .json) validateJsonArray else null,
    };
}

fn validateJsonArray(_: Allocator, v: Value) @import("types.zig").Error!Value {
    if (v != .array) return error.ParseValue;
    return v;
}

fn formatPrefix(arena: Allocator, name: []const u8) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var cap_next = true;
    for (name) |c| {
        if (c == '_') {
            try out.append(arena, ' ');
            cap_next = true;
        } else if (cap_next) {
            try out.append(arena, std.ascii.toUpper(c));
            cap_next = false;
        } else {
            try out.append(arena, c);
        }
    }
    try out.append(arena, ':');
    return out.toOwnedSlice(arena);
}

test "resolveInterpreterFactory follows explicit > configured > default precedence" {
    const testing = std.testing;
    const Dummy = struct {
        fn create(_: *anyopaque) CodeInterpreterError!CodeInterpreter {
            return error.InterpreterNotStarted;
        }
    };
    var a: u8 = 1;
    var b: u8 = 2;
    var c: u8 = 3;
    const fa: Factory = .{ .ptr = &a, .create_fn = Dummy.create, .execution_instructions_text = "a" };
    const fb: Factory = .{ .ptr = &b, .create_fn = Dummy.create, .execution_instructions_text = "b" };
    const fc: Factory = .{ .ptr = &c, .create_fn = Dummy.create, .execution_instructions_text = "c" };

    try testing.expectEqualStrings("a", (try resolveInterpreterFactory(fa, fb, fc)).executionInstructions());
    try testing.expectEqualStrings("b", (try resolveInterpreterFactory(null, fb, fc)).executionInstructions());
    try testing.expectEqualStrings("c", (try resolveInterpreterFactory(null, null, fc)).executionInstructions());
    try testing.expectError(error.InterpreterSetupFailed, resolveInterpreterFactory(null, null, null));
}

test "SandboxSession dispatches llm_query, history, predict, cot, and host tools with budget" {
    const testing = std.testing;
    var arena_impl = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    var mock: lm.ScriptedLM = .{ .responses = &.{
        "sub-reply",
        "<answer>\n42\n</answer>",
        "<reasoning>\nthinking\n</reasoning>\n\n<answer>\n99\n</answer>",
    } };
    const HostTool = struct {
        fn add(_: *anyopaque, _: predict.Context, args: *const Record) anyerror!Value {
            const x = (args.get("x") orelse return error.InvalidArguments).integer;
            const y = (args.get("y") orelse return error.InvalidArguments).integer;
            return .{ .integer = x + y };
        }
    };
    var tag: u8 = 0;
    const tools = [_]ToolBinding{.{
        .name = "add",
        .desc = "Add two integers",
        .context = &tag,
        .call = HostTool.add,
    }};
    try SandboxSession.validateTools(&tools);

    var hist_msg: Record = .empty;
    try hist_msg.put(arena, "iteration", .{ .string = "1/5" });
    const hist: History = .{ .messages = &.{hist_msg} };

    var session: SandboxSession = .{
        .ctx = .{ .arena = arena, .lm = mock.lm() },
        .tools = &tools,
        .max_calls = 3,
        .history = &hist,
    };

    const q = try session.dispatchCapability(arena, cap_llm_query, "{\"prompt\":\"hello\"}");
    try testing.expectEqualStrings("\"sub-reply\"", q);

    const h = try session.dispatchCapability(arena, cap_history, "{}");
    try testing.expect(std.mem.indexOf(u8, h, "\"1/5\"") != null);

    const tool_res = try session.dispatchCapability(arena, "add", "{\"x\":3,\"y\":4}");
    try testing.expectEqualStrings("7", tool_res);

    const pred = try session.dispatchCapability(
        arena,
        cap_predict,
        "{\"signature\":\"q: str -> answer: int\",\"inputs\":{\"q\":\"life\"}}",
    );
    try testing.expect(std.mem.indexOf(u8, pred, "42") != null);

    const cot = try session.dispatchCapability(
        arena,
        cap_cot,
        "{\"signature\":\"q: str -> answer: int\",\"inputs\":{\"q\":\"more\"}}",
    );
    try testing.expect(std.mem.indexOf(u8, cot, "99") != null);
    try testing.expect(std.mem.indexOf(u8, cot, "thinking") != null);

    // Budget of 3 LM calls is now exhausted.
    try testing.expectError(
        error.CallBudgetExceeded,
        session.dispatchCapability(arena, cap_llm_query, "{\"prompt\":\"over\"}"),
    );
}
