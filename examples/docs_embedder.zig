//! Executable Zig walkthrough of the DSPy Embedder documentation.
//!
//!     zig build docs_embedder

const std = @import("std");
const dszig = @import("dszig");
const common = @import("docs_common.zig");

const embedding = @import("dszig").embedder;

const CharCounts = struct {
    fn run(_: *anyopaque, arena: std.mem.Allocator, texts: []const []const u8, _: @import("dszig").ObjectMap) anyerror!embedding.Batch {
        const values = try arena.alloc(f32, texts.len * 2);
        for (texts, 0..) |text, i| {
            values[i * 2] = @floatFromInt(text.len);
            var letters: usize = 0;
            for (text) |c| {
                if (std.ascii.isAlphabetic(c)) letters += 1;
            }
            values[i * 2 + 1] = @floatFromInt(letters);
        }
        return .{ .float32 = .{ .values = values, .rows = texts.len, .columns = 2 } };
    }
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    common.setupOut(init.io);
    const out = common.out;

    // --- Custom callable embedder -------------------------------------------------
    // Docs: dspy.Embedder(model.encode) — a callable accepting a list of strings
    // and returning one embedding vector per input.
    var context: u8 = 0;
    var model = try embedding.Embedder.initCustom(init.gpa, .{ .context = &context, .embed = CharCounts.run }, .{});
    defer model.deinit();
    const vectors = try model.embed(arena, &.{ "hello", "world" }, .{});
    try out.print("embed: rows={d} columns={d} first_len={d}\n", .{ vectors.rows, vectors.columns, vectors.row(0)[0] });

    // --- embedOne ------------------------------------------------------------------
    const one = try model.embedOne(arena, "documentation", .{});
    try out.print("embed-one: len={d} letters={d}\n", .{ one[0], one[1] });

    // --- Caching ---------------------------------------------------------------------
    // Repeated inputs are served from the in-memory batch cache.
    const again = try model.embed(arena, &.{"hello"}, .{});
    try out.print("cache: rows={d} len={d}\n", .{ again.rows, again.row(0)[0] });

    // --- Hosted configuration ------------------------------------------------------------
    // Docs: dspy.Embedder("openai/text-embedding-3-small", dimensions=512) and
    // azure/<deployment>. Hosted wire behavior (endpoint resolution, header and
    // batch encoding, credential precedence) is oracle-covered in the library
    // tests; the example keeps the offline callable path the docs recommend for
    // non-OpenAI providers.
    try out.writeAll("hosted: wire-evidence=unit-tested offline=callable\n");

    try out.writeAll("summary: embed=ok embed-one=ok cache=ok\n");
    try out.flush();
}
