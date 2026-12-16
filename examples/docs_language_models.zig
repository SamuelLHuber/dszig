//! Executable Zig walkthrough of the DSPy language-models documentation.
//!
//!     zig build docs_language_models

const std = @import("std");
const dszig = @import("dszig");

var workspace_buffer: [2 * 1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    // --- Calling the LM directly ------------------------------------------
    // Docs: lm("Say this is a test!", temperature=0.7) => ['This is a test!']
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"This is a test!"} };
        const lm = model.lm();
        const messages = [_]dszig.adapter.Message{.{ .role = .user, .content = .{ .text = "Say this is a test!" } }};
        const direct = try lm.completeMany(arena, .{
            .messages = &messages,
            .options = .{ .temperature = 0.7 },
        });
        try out.print("direct-call: '{s}'\n", .{direct[0]});
    }

    // --- Inspecting output and usage metadata -------------------------------
    // Docs: len(lm.history); lm.history[-1].keys()
    {
        var history: dszig.lm.History = .{ .arena = arena };
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{ "This is a test!", "Again.", "Third." }, .history = &history };
        const lm = model.lm();
        const messages = [_]dszig.adapter.Message{.{ .role = .user, .content = .{ .text = "Say this is a test!" } }};
        for (0..3) |_| _ = try lm.completeMany(arena, .{ .messages = &messages });
        const last = history.last().?;
        try out.print("history: calls={d} keys=messages,options,tools,decision messages_len={d}\n", .{ history.requests.items.len, last.messages.len });
    }

    // --- Using the LM with DSPy modules --------------------------------------
    // Docs: qa = dspy.ChainOfThought('question -> answer'); qa(question=...)
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"<plan>\nUse the reference statement directly.\n</plan>\n\n<answer>\nThe castle David Gregory inherited has 7 floors.\n</answer>"} };
        const program: dszig.ChainOfThought(QA) = .{};
        const ctx: dszig.Context = .{ .workspace = &workspace, .arena = arena, .lm = model.lm(), .adapter = .xml, .json_fallback = false };
        const response = try program.forward(ctx, .{ .question = "How many floors are in the castle David Gregory inherited?" });
        try out.print("module-answer: '{s}'\n", .{response.answer});
    }

    // --- Using multiple LMs ---------------------------------------------------
    // Docs: dspy.configure globally or dspy.context(lm=...) in a block.
    // DSZig represents the block-scoped override explicitly: the LM rides in
    // the caller-owned Context value, so both models are visible at the call
    // site — thread-safe by construction rather than by lock.
    {
        var first: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>Cannot be determined with the information provided.</answer>"} };
        var second: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>The castle David Gregory inherited has 7 floors.</answer>"} };
        const program: dszig.Predict(QA) = .{};
        const base: dszig.Context = .{ .workspace = &workspace, .arena = arena, .lm = first.lm(), .adapter = .xml, .json_fallback = false };
        const r1 = try program.forward(base, .{ .question = "How many floors?" });
        var scoped = base;
        scoped.lm = second.lm();
        const r2 = try program.forward(scoped, .{ .question = "How many floors?" });
        try out.print("multi-lm: GPT-4o-mini='{s}' GPT-3.5-turbo='{s}'\n", .{ r1.answer, r2.answer });
    }

    // --- Configuring LM generation --------------------------------------------
    // Docs: dspy.LM(..., temperature=0.9, max_tokens=3000, stop=None, cache=False)
    {
        var history: dszig.lm.History = .{ .arena = arena };
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"This is a test!"}, .history = &history };
        const lm = model.lm();
        const messages = [_]dszig.adapter.Message{.{ .role = .user, .content = .{ .text = "Say this is a test!" } }};
        _ = try lm.completeMany(arena, .{
            .messages = &messages,
            .options = .{ .temperature = 0.9, .max_tokens = 3000 },
        });
        const recorded = history.last().?;
        try out.print("generation-config: temperature={d} max_tokens={d}\n", .{ recorded.options.temperature.?, recorded.options.max_tokens.?.? });
    }

    // --- rollout_id forces a fresh request while caching -----------------------
    // Docs: lm("Say this is a test!", rollout_id=1, temperature=1.0)
    {
        var history: dszig.lm.History = .{ .arena = arena };
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"This is a test!"}, .history = &history };
        const lm = model.lm();
        const messages = [_]dszig.adapter.Message{.{ .role = .user, .content = .{ .text = "Say this is a test!" } }};
        _ = try lm.completeMany(arena, .{
            .messages = &messages,
            .options = .{ .temperature = 1.0, .rollout_id = .{ .integer = 1 } },
        });
        const recorded = history.last().?;
        try out.print("rollout: recorded=true temperature={d}\n", .{recorded.options.temperature.?});
    }

    // --- Per-invocation module config -------------------------------------------
    // Docs: predict(question=..., config={"rollout_id": 5, "temperature": 1.0})
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>53</answer>"} };
        const program: dszig.Predict(QA) = .{};
        const ctx: dszig.Context = .{
            .workspace = &workspace,
            .arena = arena,
            .lm = model.lm(),
            .adapter = .xml,
            .json_fallback = false,
            .lm_options = .{ .temperature = 1.0, .rollout_id = .{ .integer = 5 } },
        };
        const response = try program.forward(ctx, .{ .question = "What is 1 + 52?" });
        try out.print("module-config: answer='{s}' temperature={d}\n", .{ response.answer, ctx.lm_options.temperature.? });
    }

    // --- Handling LM errors ------------------------------------------------------
    // Docs: catch dspy.LMError subclasses exposing code/model/provider/retry_after.
    {
        const kind = try dszig.errors.classifyProviderHttpError(arena, .openai, 429, "{\"error\":{\"message\":\"slow down\",\"type\":\"rate_limit_error\"}}");
        try out.print("lm-error: kind={s}\n", .{@tagName(kind)});
        const ctx_kind = try dszig.errors.classifyProviderHttpError(arena, .openai, 400, "{\"error\":{\"message\":\"maximum context length\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}");
        try out.print("lm-error-context: kind={s}\n", .{@tagName(ctx_kind)});
    }

    try out.writeAll("summary: direct-call=ok history=ok module=ok multi-lm=ok generation-config=ok rollout=ok module-config=ok lm-error=ok\n");
    try out.flush();
}
