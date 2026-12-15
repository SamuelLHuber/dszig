//! Offline executable counterpart of DSPy's installation/LM-configuration examples.
//! Provider construction is explicit in Zig: no hidden process-global configure().
//!
//!     zig build docs_installation

const std = @import("std");
const dszig = @import("dszig");

var workspace_buffer: [1024 * 1024]u8 = undefined;
var workspace: dszig.Workspace = .init(&workspace_buffer);

const rules = [_]dszig.lm.KeywordLM.Rule{
    .{ .scope = .any, .needle = "capital of France", .response = "The capital of France is Paris." },
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    var model: dszig.lm.KeywordLM = .{ .rules = &rules, .default = "No answer." };
    const lm = model.lm();
    const messages = [_]dszig.adapter.Message{.{ .role = .user, .content = .{ .text = "What is the capital of France?" } }};
    const direct = try lm.completeMany(arena, .{
        .messages = &messages,
        .options = .{ .temperature = 0.0, .max_tokens = 128 },
    });
    try out.print("direct-lm: {d} completion(s), first={s}\n", .{ direct.len, direct[0] });

    // DSPy's global dspy.configure(lm=...) is represented by an explicit,
    // statically scoped Context. Every call site receives exactly the LM and
    // generation options it uses; there is no mutable process-global default.
    const ctx: dszig.Context = .{
        .arena = arena,
        .workspace = &workspace,
        .lm = lm,
        .lm_options = .{ .temperature = 0.0, .max_tokens = 128 },
    };
    const Capitals = dszig.Signature(struct {
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { answer: []const u8 };
    });
    const response = "<answer>\nThe capital of France is Paris.\n</answer>";
    var configured_model: dszig.lm.KeywordLM = .{ .rules = &.{.{ .scope = .any, .needle = "<question>", .response = response }}, .default = response };
    var configured_ctx = ctx;
    configured_ctx.lm = configured_model.lm();
    var predict: dszig.Predict(Capitals) = .{};
    const answer = try dszig.call(&predict, configured_ctx, .{ .question = "What is the capital of France?" });
    try out.print("explicit-config: temperature={d:.1}, max_tokens={d}, answer={s}\n", .{ configured_ctx.lm_options.temperature.?, configured_ctx.lm_options.max_tokens.?.?, answer.fields().answer });
    try out.writeAll("summary: direct-lm=ok explicit-config=ok generation-options=ok\n");
    try out.flush();
}
