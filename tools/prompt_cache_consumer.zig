const std = @import("std");
const dszig = @import("dszig");
const prompt_cache = dszig.prompt_cache;
const Value = dszig.Value;

fn valuesEqual(a: Value, b: Value) bool {
    if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
    return switch (a) {
        .null => true,
        .bool => |x| x == b.bool,
        .integer => |x| x == b.integer,
        .float => |x| x == b.float,
        .string => |x| std.mem.eql(u8, x, b.string),
        else => false,
    };
}

fn dictsEqual(expected: Value, actual: Value) bool {
    if (expected != .object or actual != .object) return false;
    if (expected.object.count() != actual.object.count()) return false;
    var it = expected.object.iterator();
    while (it.next()) |entry| {
        const other = actual.object.get(entry.key_ptr.*) orelse return false;
        if (!valuesEqual(entry.value_ptr.*, other)) return false;
    }
    return true;
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(4 * 1024 * 1024));
    const cases = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    if (cases != .array) return error.InvalidOracle;

    var storage: [prompt_cache.CacheConfig.rejection_max_bytes]u8 = undefined;
    var index: usize = 0;
    for (cases.array.items) |case| {
        index += 1;
        if (case != .object) return error.InvalidOracle;
        const input = case.object.get("input") orelse return error.InvalidOracle;
        const expected = case.object.get("expected") orelse return error.InvalidOracle;
        if (expected != .object) return error.InvalidOracle;

        const result = prompt_cache.fromValue(input, &storage);
        if (expected.object.get("error")) |expected_error| {
            switch (result) {
                .rejection => |message| {
                    if (!std.mem.eql(u8, message, expected_error.string)) {
                        std.debug.print("case {d}: expected error '{s}' got '{s}'\n", .{ index, expected_error.string, message });
                        return error.OracleMismatch;
                    }
                },
                .config => {
                    std.debug.print("case {d}: expected error '{s}' but input validated\n", .{ index, expected_error.string });
                    return error.OracleMismatch;
                },
                .missing => {
                    std.debug.print("case {d}: input was not an object\n", .{index});
                    return error.InvalidOracle;
                },
            }
        } else if (expected.object.get("value")) |expected_value| {
            switch (result) {
                .config => |config| {
                    if (!config.isValid()) {
                        std.debug.print("case {d}: config parsed but failed post-validation\n", .{index});
                        return error.OracleMismatch;
                    }
                    const expected_dict = expected_value.object.get("dict") orelse return error.InvalidOracle;
                    const actual = try config.toValue(arena);
                    if (!dictsEqual(expected_dict, actual)) {
                        std.debug.print("case {d}: serialized dict mismatch\n", .{index});
                        return error.OracleMismatch;
                    }
                },
                .rejection => |message| {
                    std.debug.print("case {d}: expected success but rejected: {s}\n", .{ index, message });
                    return error.OracleMismatch;
                },
                .missing => return error.InvalidOracle,
            }
        } else return error.InvalidOracle;
    }
    std.debug.print("ok: {d} cases verified\n", .{index});
}
