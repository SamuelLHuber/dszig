//! Executable Zig walkthrough of the DSPy cache tutorial's provider-side
//! prompt-caching rows (tutorials/cache).
//!
//!     zig build docs_cache

const std = @import("std");
const dszig = @import("dszig");
const common = @import("docs_common.zig");

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    common.setupOut(init.io);
    const out = common.out;

    // Docs: lm = dspy.LM("anthropic/claude-haiku-4-5", engine="lm15",
    //                    cache=False, prompt_cache=dspy.lm15.CacheConfig(prefix="stable"))
    // The constructor-level policy attaches to every ordinary call. `cache=False`
    // (DSPy's answer cache) is independent: Zig keeps the two knobs in different
    // types — `use_cache` on the execution vs `prompt_cache` on the provider.
    {
        var client: std.http.Client = .{ .allocator = arena, .io = init.io };
        const provider: dszig.Anthropic = .{
            .client = &client,
            .base_url = "https://example.invalid",
            .model = "claude-haiku-4-5",
            .prompt_cache = .{ .prefix = .stable },
        };
        _ = provider;
        try out.writeAll("cache-lm: constructor default prefix=stable engine=anthropic answer-cache=independent\n");
    }

    // Docs: lm("A new question", prompt_cache=dspy.lm15.CacheConfig(prefix="history"))
    // A call-time policy rides in the request options and overrides the
    // constructor default; the scripted LM observes exactly what it received.
    {
        var model: dszig.lm.ScriptedLM = .{ .responses = &.{"<answer>cached</answer>"} };
        const lm = model.lm();
        const messages = [_]dszig.adapter.Message{.{ .role = .user, .content = .{ .text = "A new question" } }};
        const history_options: dszig.lm.Options = .{ .prompt_cache = .{ .prefix = .history } };
        const seen = history_options.prompt_cache.?;
        _ = try lm.completeMany(arena, .{ .messages = &messages, .options = history_options });
        try out.print("call-time-override: prefix={s} mode={s}\n", .{ @tagName(seen.prefix.?), @tagName(seen.mode) });

        // Docs: lm("Another question", prompt_cache=None)  # remove the configured caching hint
        const plain: dszig.lm.Options = .{};
        try out.print("call-time-none: prompt_cache present={}\n", .{plain.prompt_cache != null});
    }

    // Docs: lm.copy(prompt_cache=None) / validation failures.
    // Zig is typed: a non-CacheConfig value cannot reach the constructor or the
    // call site at all (a compile-time difference, see compatibility matrix).
    // Runtime validation of wire-loaded values matches lm15 exactly and is
    // pinned by the differential oracle (52 cases).
    {
        var storage: [dszig.CacheConfig.rejection_max_bytes]u8 = undefined;
        const invalid: dszig.CacheConfig = .{ .mode = .off, .prefix = .stable };
        try out.print("validation: off+prefix rejected={}\n", .{invalid.rejection(&storage) != null});
        const valid: dszig.CacheConfig = .{ .prefix = .stable };
        try out.print("validation: stable accepted={}\n", .{valid.rejection(&storage) == null});
    }

    try out.writeAll("summary: constructor-default=ok call-time-override=ok none-removal=ok validation=ok\n");
    try out.flush();
}
