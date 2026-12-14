const std = @import("std");
const dszig = @import("dszig");
const usage = dszig.usage_tracker;
const Value = dszig.Value;

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

fn valuesEqual(a: Value, b: Value) bool {
    if (a == .float and b == .float) return @abs(a.float - b.float) < 1e-12;
    if (a == .integer and b == .float) return @abs(@as(f64, @floatFromInt(a.integer)) - b.float) < 1e-12;
    if (a == .float and b == .integer) return @abs(a.float - @as(f64, @floatFromInt(b.integer))) < 1e-12;
    if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
    return switch (a) {
        .null => true,
        .bool => |v| v == b.bool,
        .integer => |v| v == b.integer,
        .float => unreachable,
        .number_string => |v| std.mem.eql(u8, v, b.number_string),
        .string => |v| std.mem.eql(u8, v, b.string),
        .array => |arr| {
            if (arr.items.len != b.array.items.len) return false;
            for (arr.items, b.array.items) |x, y| if (!valuesEqual(x, y)) return false;
            return true;
        },
        .object => |obj| {
            if (obj.count() != b.object.count()) return false;
            var it = obj.iterator();
            while (it.next()) |e| {
                const other = b.object.get(e.key_ptr.*) orelse return false;
                if (!valuesEqual(e.value_ptr.*, other)) return false;
            }
            return true;
        },
        .custom => false,
    };
}

fn graphToRuntime(arena: std.mem.Allocator, gv: usage.Graph.Value) !Value {
    return switch (gv) {
        .null => .null,
        .bool => |b| .{ .bool = b },
        .integer => |i| .{ .integer = i },
        .float => |f| .{ .float = f },
        .number_string => |s| .{ .number_string = s },
        .string => |s| .{ .string = s },
        .array => |arr| blk: {
            var out: dszig.Array = .init(arena);
            for (arr.items) |item| try out.append(try graphToRuntime(arena, item));
            break :blk .{ .array = out };
        },
        .object => |obj| blk: {
            var out: dszig.ObjectMap = .empty;
            var it = obj.iterator();
            while (it.next()) |entry| {
                try out.put(arena, entry.key_ptr.*, try graphToRuntime(arena, entry.value_ptr.*));
            }
            break :blk .{ .object = out };
        },
        .dictionary => |dict| blk: {
            var out: dszig.ObjectMap = .empty;
            for (dict.entries.items) |entry| {
                if (entry.key != .string) return error.InvalidOracle;
                try out.put(arena, entry.key.string, try graphToRuntime(arena, entry.value));
            }
            break :blk .{ .object = out };
        },
        else => error.InvalidOracle,
    };
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(4 * 1024 * 1024));
    const root = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    const scenarios = (try reqField(root, "scenarios")).array.items;

    var storage: usage.Storage = .{ .arena = arena, .io = init.io };
    const limits: usage.UsageTracker.Limits = .{ .models = 16, .entries = 64 };

    // Scenario 1
    {
        const s1 = scenarios[0];
        var tracker: usage.UsageTracker = undefined;
        try tracker.init(&storage, limits);
        const entries = (try reqField(s1, "entries")).array.items;
        for (entries) |pair| {
            const model = pair.array.items[0].string;
            const entry = try usage.Graph.fromValue(arena, pair.array.items[1]);
            try tracker.addUsage(model, entry);
        }
        const actual = try graphToRuntime(arena, try tracker.getTotalTokens(arena));
        const expected = try reqField(s1, "totals");
        if (!valuesEqual(expected, actual)) {
            std.debug.print("track_usage scenario 1 mismatch\n", .{});
            return error.OracleMismatch;
        }
    }

    // Scenario 2: nested Scope rollup + post-exit non-rollup
    {
        const s2 = scenarios[1];
        var active: ?*usage.UsageTracker = null;
        var parent_scope: usage.Scope = undefined;
        try parent_scope.init(&storage, &active, limits);
        try active.?.addUsage("m1", try usage.Graph.fromValue(arena, try std.json.parseFromSliceLeaky(Value, arena, "{\"prompt_tokens\":10}", .{})));

        var child_scope: usage.Scope = undefined;
        try child_scope.init(&storage, &active, limits);
        try active.?.addUsage("m1", try usage.Graph.fromValue(arena, try std.json.parseFromSliceLeaky(Value, arena, "{\"prompt_tokens\":20,\"completion_tokens\":5}", .{})));
        try active.?.addUsage("m2", try usage.Graph.fromValue(arena, try std.json.parseFromSliceLeaky(Value, arena, "{\"prompt_tokens\":7}", .{})));
        try child_scope.finish();

        // Post-exit addition to child must not reach parent
        try child_scope.tracker.addUsage("m1", try usage.Graph.fromValue(arena, try std.json.parseFromSliceLeaky(Value, arena, "{\"prompt_tokens\":999}", .{})));
        try child_scope.tracker.addUsage("m3", try usage.Graph.fromValue(arena, try std.json.parseFromSliceLeaky(Value, arena, "{\"prompt_tokens\":888}", .{})));

        try parent_scope.finish();

        const actual_parent = try graphToRuntime(arena, try parent_scope.tracker.getTotalTokens(arena));
        const actual_child = try graphToRuntime(arena, try child_scope.tracker.getTotalTokens(arena));
        if (!valuesEqual(try reqField(s2, "parent_totals"), actual_parent)) {
            std.debug.print("track_usage scenario 2 parent mismatch\n", .{});
            return error.OracleMismatch;
        }
        if (!valuesEqual(try reqField(s2, "child_totals"), actual_child)) {
            std.debug.print("track_usage scenario 2 child mismatch\n", .{});
            return error.OracleMismatch;
        }
    }
}
