const std = @import("std");
const dszig = @import("dszig");
const Audio = dszig.Audio;
const Value = dszig.Value;
const runtime = dszig.runtime_value;

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

fn optStr(obj: Value, key: []const u8) ?[]const u8 {
    if (obj != .object) return null;
    const v = obj.object.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn expectEq(name: []const u8, field: []const u8, expected: []const u8, actual: []const u8) !void {
    if (!std.mem.eql(u8, expected, actual)) {
        std.debug.print("Audio case {s}: {s} expected '{s}' got '{s}'\n", .{ name, field, expected, actual });
        return error.OracleMismatch;
    }
}

fn keywordsValue(arena: std.mem.Allocator, spec: Value) !Value {
    var object: runtime.ObjectMap = .empty;
    if (spec != .object) return .{ .object = object };
    var it = spec.object.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const item = entry.value_ptr.*;
        if (item != .object) return error.InvalidOracle;
        const ty = (try reqField(item, "type")).string;
        if (std.mem.eql(u8, ty, "string")) {
            try object.put(arena, key, .{ .string = (try reqField(item, "value")).string });
        } else if (std.mem.eql(u8, ty, "int")) {
            try object.put(arena, key, .{ .integer = (try reqField(item, "value")).integer });
        } else return error.InvalidOracle;
    }
    return .{ .object = object };
}

fn positionalValue(arena: std.mem.Allocator, kind: []const u8, input: Value) !?Value {
    if (std.mem.eql(u8, kind, "pos_string")) {
        return .{ .string = (try reqField(input, "value")).string };
    }
    if (std.mem.eql(u8, kind, "pos_bytes")) {
        const b64 = (try reqField(input, "b64")).string;
        const raw = try arena.alloc(u8, try std.base64.standard.Decoder.calcSizeForSlice(b64));
        try std.base64.standard.Decoder.decode(raw, b64);
        return try dszig.python_value.bytes(arena, raw);
    }
    if (std.mem.eql(u8, kind, "pos_dict")) {
        var object: runtime.ObjectMap = .empty;
        try object.put(arena, "data", .{ .string = (try reqField(input, "dict_data")).string });
        try object.put(arena, "audio_format", .{ .string = (try reqField(input, "dict_format")).string });
        if ((input.object.get("extra") orelse .null) != .null) try object.put(arena, "x", .{ .integer = 1 });
        return .{ .object = object };
    }
    if (std.mem.eql(u8, kind, "pos_copy")) {
        var kw: runtime.ObjectMap = .empty;
        try kw.put(arena, "data", .{ .string = (try reqField(input, "dict_data")).string });
        try kw.put(arena, "audio_format", .{ .string = (try reqField(input, "dict_format")).string });
        const inner = try Audio.init(arena, null, .{ .object = kw });
        const boxed = try arena.create(Audio);
        boxed.* = inner;
        return boxed.borrowedRuntime();
    }
    return error.InvalidOracle;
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
        const input = try reqField(row, "input");
        const expected_ok = (try reqField(row, "construct_ok")).bool;

        var keywords: runtime.ObjectMap = .empty;
        if (optStr(input, "kw_format")) |kwf| try keywords.put(arena, "audio_format", .{ .string = kwf });
        if (optStr(input, "audio_format")) |af| try keywords.put(arena, "audio_format", .{ .string = af });
        if (optStr(input, "kw_data")) |kwd| try keywords.put(arena, "data", .{ .string = kwd });
        if (input.object.get("sampling_rate")) |sr| {
            if (sr == .integer) try keywords.put(arena, "sampling_rate", .{ .integer = 16000 });
        }

        const constructed: ?Audio = if (std.mem.eql(u8, kind, "keywords"))
            Audio.init(arena, null, try keywordsValue(arena, try reqField(input, "keys"))) catch null
        else if (std.mem.eql(u8, kind, "from_path"))
            Audio.fromPath(arena, init.io, (try reqField(input, "path")).string, .{ .max_bytes = 1024 * 1024 }) catch null
        else blk: {
            const source = try positionalValue(arena, kind, input);
            break :blk Audio.init(arena, source, .{ .object = keywords }) catch null;
        };

        if ((constructed != null) != expected_ok) {
            std.debug.print("Audio case {s}: construct_ok expected {} got {}\n", .{ name, expected_ok, constructed != null });
            return error.OracleMismatch;
        }
        const audio = constructed orelse continue;

        try expectEq(name, "data", (try reqField(row, "data")).string, audio.data);
        try expectEq(name, "audio_format", (try reqField(row, "audio_format")).string, audio.audio_format);

        var repr_writer: std.Io.Writer.Allocating = .init(arena);
        audio.writeRepr(&repr_writer.writer) catch return error.OracleMismatch;
        try expectEq(name, "repr", (try reqField(row, "repr")).string, repr_writer.written());

        const serialized = audio.serialize(arena) catch return error.OracleMismatch;
        try expectEq(name, "str", (try reqField(row, "str")).string, serialized);

        const expected_fmt_ok = (try reqField(row, "format_ok")).bool;
        const formatted: ?Value = audio.format(arena) catch null;
        if ((formatted != null) != expected_fmt_ok) {
            std.debug.print("Audio case {s}: format_ok expected {} got {}\n", .{ name, expected_fmt_ok, formatted != null });
            return error.OracleMismatch;
        }
        const fmt_val = formatted orelse continue;
        const expected_parts = (try reqField(row, "parts")).array.items;
        if (fmt_val != .array or fmt_val.array.items.len != expected_parts.len) {
            std.debug.print("Audio case {s}: parts len mismatch\n", .{name});
            return error.OracleMismatch;
        }
        for (expected_parts, fmt_val.array.items) |exp_p, act_p| {
            try expectEq(name, "part media_type", (try reqField(exp_p, "media_type")).string, optStr(act_p, "media_type") orelse "");
            try expectEq(name, "part data", (try reqField(exp_p, "data")).string, optStr(act_p, "data") orelse "");
        }
    }
}
