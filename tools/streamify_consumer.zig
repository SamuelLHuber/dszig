const std = @import("std");
const dszig = @import("dszig");
const lm = dszig.lm;
const Value = dszig.Value;

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(4 * 1024 * 1024));
    const root = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    const cases = (try reqField(root, "cases")).array.items;

    const xml_fields = [_]lm.XmlStreamListener.Field{
        .{ .name = "reasoning" },
        .{ .name = "answer" },
    };

    for (cases) |row| {
        const name = (try reqField(row, "name")).string;
        const adapter = (try reqField(row, "adapter")).string;
        const field = (try reqField(row, "field")).string;
        const chunks = (try reqField(row, "chunks")).array.items;
        const allow_reuse = (try reqField(row, "allow_reuse")).bool;
        const expected_text = (try reqField(row, "text")).string;
        const expected_pieces = (try reqField(row, "pieces")).array.items;
        const expected_last = (try reqField(row, "saw_last_chunk")).bool;

        var marker_buf: [128]u8 = undefined;
        var pending_buf: [1024]u8 = undefined;
        var output_buf: [1024]u8 = undefined;

        var collected: std.Io.Writer.Allocating = .init(arena);
        defer collected.deinit();
        var pieces: std.ArrayList([]const u8) = .empty;
        var saw_last_chunk = false;

        const record = struct {
            fn run(arena_allocator: std.mem.Allocator, writer: *std.Io.Writer.Allocating, out: *std.ArrayList([]const u8), saw: *bool, frag: lm.ChatStreamListener.Fragment) !void {
                try writer.writer.writeAll(frag.text);
                try out.append(arena_allocator, try arena_allocator.dupe(u8, frag.text));
                saw.* = saw.* or frag.is_last_chunk;
            }
        }.run;

        if (std.mem.eql(u8, adapter, "chat")) {
            var listener = try lm.ChatStreamListener.init(.{
                .wire_field = field,
                .marker_storage = &marker_buf,
                .pending_storage = &pending_buf,
                .output_storage = &output_buf,
                .allow_reuse = allow_reuse,
            });
            for (chunks) |ch| {
                if (try listener.receive(ch.string)) |frag| try record(arena, &collected, &pieces, &saw_last_chunk, frag);
            }
            if (try listener.finalize()) |frag| if (frag.text.len != 0) try record(arena, &collected, &pieces, &saw_last_chunk, frag);
        } else if (std.mem.eql(u8, adapter, "json")) {
            var listener = try lm.JsonStreamListener.init(.{
                .wire_field = field,
                .pending_storage = &pending_buf,
                .output_storage = &output_buf,
                .allow_reuse = allow_reuse,
            });
            for (chunks) |ch| {
                if (try listener.receive(ch.string)) |frag| try record(arena, &collected, &pieces, &saw_last_chunk, frag);
            }
            if (try listener.finalize()) |frag| if (frag.text.len != 0) try record(arena, &collected, &pieces, &saw_last_chunk, frag);
        } else if (std.mem.eql(u8, adapter, "xml")) {
            var listener = try lm.XmlStreamListener.init(.{
                .wire_field = field,
                .output_fields = &xml_fields,
                .pending_storage = &pending_buf,
                .output_storage = &output_buf,
                .allow_reuse = allow_reuse,
            });
            for (chunks) |ch| {
                if (try listener.receive(ch.string)) |frag| try record(arena, &collected, &pieces, &saw_last_chunk, frag);
            }
            if (try listener.finalize()) |frag| if (frag.text.len != 0) try record(arena, &collected, &pieces, &saw_last_chunk, frag);
        } else {
            return error.InvalidOracle;
        }

        const actual = collected.written();
        if (!std.mem.eql(u8, expected_text, actual)) {
            std.debug.print("streamify case {s}: expected '{s}' got '{s}'\n", .{ name, expected_text, actual });
            return error.OracleMismatch;
        }
        if (pieces.items.len != expected_pieces.len) {
            std.debug.print("streamify case {s}: expected {d} pieces got {d}\n", .{ name, expected_pieces.len, pieces.items.len });
            for (pieces.items) |piece| std.debug.print("native piece '{s}'\n", .{piece});
            return error.OracleMismatch;
        }
        for (expected_pieces, pieces.items) |expected_piece, actual_piece| {
            if (!std.mem.eql(u8, expected_piece.string, actual_piece)) {
                std.debug.print("streamify case {s}: expected piece '{s}' got '{s}'\n", .{ name, expected_piece.string, actual_piece });
                return error.OracleMismatch;
            }
        }
        if (expected_last != saw_last_chunk) {
            std.debug.print("streamify case {s}: expected saw_last_chunk {} got {}\n", .{ name, expected_last, saw_last_chunk });
            return error.OracleMismatch;
        }
    }
}
