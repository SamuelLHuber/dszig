const std = @import("std");
const dszig = @import("dszig");
const Image = dszig.Image;
const Value = dszig.Value;

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

fn optStr(obj: Value, key: []const u8) ?[]const u8 {
    if (obj != .object) return null;
    const v = obj.object.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn optStrEq(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return std.mem.eql(u8, a.?, b.?);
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

    for (cases) |row| {
        const name = (try reqField(row, "name")).string;
        const kind = (try reqField(row, "kind")).string;
        const payload = try reqField(row, "payload");
        const expected_ok = (try reqField(row, "construct_ok")).bool;

        const constructed: ?Image = if (std.mem.eql(u8, kind, "from_value"))
            Image.fromValue(arena, payload) catch null
        else if (std.mem.eql(u8, kind, "from_path"))
            Image.fromPath(arena, init.io, payload.string, 1024 * 1024) catch null
        else
            return error.InvalidOracle;

        if ((constructed != null) != expected_ok) {
            std.debug.print("Image case {s}: construct_ok expected {} got {}\n", .{ name, expected_ok, constructed != null });
            return error.OracleMismatch;
        }
        const img = constructed orelse continue;

        const expected_url = (try reqField(row, "url")).string;
        if (!std.mem.eql(u8, expected_url, img.url)) {
            std.debug.print("Image case {s}: url expected '{s}' got '{s}'\n", .{ name, expected_url, img.url });
            return error.OracleMismatch;
        }

        const expected_fmt_ok = (try reqField(row, "format_ok")).bool;
        const formatted: ?Value = img.format(arena) catch null;
        if ((formatted != null) != expected_fmt_ok) {
            std.debug.print("Image case {s}: format_ok expected {} got {}\n", .{ name, expected_fmt_ok, formatted != null });
            return error.OracleMismatch;
        }
        const fmt_val = formatted orelse continue;

        const expected_parts = (try reqField(row, "parts")).array.items;
        if (fmt_val != .array or fmt_val.array.items.len != expected_parts.len) {
            std.debug.print("Image case {s}: parts len mismatch\n", .{name});
            return error.OracleMismatch;
        }

        for (expected_parts, fmt_val.array.items) |exp_p, act_p| {
            const exp_kind = (try reqField(exp_p, "kind")).string;
            const exp_mt = optStr(exp_p, "media_type");
            const act_mt = optStr(act_p, "media_type");
            if (!optStrEq(exp_mt, act_mt)) {
                std.debug.print("Image case {s}: media_type expected {?s} got {?s}\n", .{ name, exp_mt, act_mt });
                return error.OracleMismatch;
            }
            if (std.mem.eql(u8, exp_kind, "url")) {
                const exp_u = (try reqField(exp_p, "url")).string;
                const act_u = optStr(act_p, "url") orelse "";
                if (!std.mem.eql(u8, exp_u, act_u)) {
                    std.debug.print("Image case {s}: part url expected '{s}' got '{s}'\n", .{ name, exp_u, act_u });
                    return error.OracleMismatch;
                }
            } else {
                const exp_d = (try reqField(exp_p, "data")).string;
                const act_d = optStr(act_p, "data") orelse "";
                if (!std.mem.eql(u8, exp_d, act_d)) {
                    std.debug.print("Image case {s}: part data mismatch\n", .{name});
                    return error.OracleMismatch;
                }
            }
        }
    }
}
