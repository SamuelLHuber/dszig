const std = @import("std");
const dszig = @import("dszig");

const Allocator = std.mem.Allocator;
const Value = dszig.Value;
const Record = dszig.ObjectMap;
const Example = dszig.optimize.Example;

fn fail(index: usize, comptime fmt: []const u8, args: anytype) error{OracleMismatch} {
    std.debug.print("case {d}: " ++ fmt ++ "\n", .{index} ++ args);
    return error.OracleMismatch;
}

fn floatRepr(arena: Allocator, f: f64) Allocator.Error![]const u8 {
    var aw: std.Io.Writer.Allocating = .init(arena);
    dszig.pyjson.writeFloat(&aw.writer, f, .python) catch return error.OutOfMemory;
    return aw.written();
}

/// Build the oracle's tagged representation for a runtime value.
fn tagged(arena: Allocator, v: Value) Allocator.Error!Value {
    var rec: Record = .empty;
    switch (v) {
        .null => try rec.put(arena, "t", .{ .string = "null" }),
        .bool => |b| {
            try rec.put(arena, "t", .{ .string = "bool" });
            try rec.put(arena, "v", .{ .bool = b });
        },
        .integer => |i| {
            try rec.put(arena, "t", .{ .string = "int" });
            try rec.put(arena, "v", .{ .integer = i });
        },
        .float => |f| {
            try rec.put(arena, "t", .{ .string = "float" });
            try rec.put(arena, "v", .{ .string = try floatRepr(arena, f) });
        },
        .number_string => |s| {
            try rec.put(arena, "t", .{ .string = "int" });
            const parsed = std.fmt.parseInt(i64, s, 10) catch 0;
            try rec.put(arena, "v", .{ .integer = parsed });
        },
        .string => |s| {
            try rec.put(arena, "t", .{ .string = "str" });
            try rec.put(arena, "v", .{ .string = s });
        },
        .array => |a| {
            try rec.put(arena, "t", .{ .string = "list" });
            var items: dszig.Array = .init(arena);
            for (a.items) |item| try items.append(try tagged(arena, item));
            try rec.put(arena, "v", .{ .array = items });
        },
        .object => |o| {
            try rec.put(arena, "t", .{ .string = "dict" });
            var inner: Record = .empty;
            var it = o.iterator();
            while (it.next()) |entry| try inner.put(arena, entry.key_ptr.*, try tagged(arena, entry.value_ptr.*));
            try rec.put(arena, "v", .{ .object = inner });
        },
        .custom => return error.OutOfMemory,
    }
    return .{ .object = rec };
}

fn valuesEqual(arena: Allocator, a: Value, b: Value) bool {
    if (std.meta.activeTag(a) != std.meta.activeTag(b)) {
        // int/float mismatch is a genuine mismatch; everything else strict.
        return false;
    }
    return switch (a) {
        .null => true,
        .bool => |x| x == b.bool,
        .integer => |x| x == b.integer,
        .float => |x| x == b.float or (std.math.isNan(x) and std.math.isNan(b.float)),
        .number_string => |x| std.mem.eql(u8, x, b.number_string),
        .string => |x| std.mem.eql(u8, x, b.string),
        .array => |x| blk: {
            if (x.items.len != b.array.items.len) break :blk false;
            for (x.items, b.array.items) |ai, bi| {
                if (!valuesEqual(arena, ai, bi)) break :blk false;
            }
            break :blk true;
        },
        .object => |x| blk: {
            if (x.count() != b.object.count()) break :blk false;
            var it = x.iterator();
            while (it.next()) |entry| {
                const other = b.object.get(entry.key_ptr.*) orelse break :blk false;
                if (!valuesEqual(arena, entry.value_ptr.*, other)) break :blk false;
            }
            break :blk true;
        },
        .custom => false,
    };
}

fn rowsTagged(arena: Allocator, examples: []const Example) Allocator.Error!Value {
    var rows: dszig.Array = .init(arena);
    for (examples) |ex| {
        var row: Record = .empty;
        var fields: Record = .empty;
        var it = ex.record.iterator();
        while (it.next()) |entry| try fields.put(arena, entry.key_ptr.*, try tagged(arena, entry.value_ptr.*));
        try row.put(arena, "fields", .{ .object = fields });
        var keys: dszig.Array = .init(arena);
        // The oracle compares input keys sorted; Python stores them in a set.
        const sorted = try arena.alloc([]const u8, ex.input_keys.len);
        @memcpy(sorted, ex.input_keys);
        std.mem.sort([]const u8, sorted, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        for (sorted) |k| try keys.append(.{ .string = k });
        try row.put(arena, "input_keys", .{ .array = keys });
        try rows.append(.{ .object = row });
    }
    return .{ .array = rows };
}

fn compareValue(arena: Allocator, index: usize, what: []const u8, expected: Value, actual: Value) error{ OracleMismatch, OutOfMemory }!void {
    if (!valuesEqual(arena, expected, actual)) {
        var aw: std.Io.Writer.Allocating = .init(arena);
        std.json.Stringify.value(expected, .{}, &aw.writer) catch {};
        const exp_text = aw.written();
        var bw: std.Io.Writer.Allocating = .init(arena);
        std.json.Stringify.value(actual, .{}, &bw.writer) catch {};
        return fail(index, "{s} mismatch\nexpected: {s}\nactual: {s}", .{ what, exp_text, bw.written() });
    }
}

fn sizeEnd(size: Value, len: usize) usize {
    if (size.object.get("float")) |f| {
        return @intFromFloat(@as(f64, @floatFromInt(len)) * f.float);
    }
    return @intCast(size.object.get("int").?.integer);
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = init.io;

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[1], arena, .limited(16 * 1024 * 1024));
    const payload = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    const cases = payload.object.get("cases").?.array.items;

    const dl = dszig.DataLoader.init();
    var index: usize = 0;
    for (cases) |case| {
        index += 1;
        const obj = case.object;
        const name = obj.get("name").?.string;
        const expected = obj.get("expected").?.object;

        // Negative-control fixture overrides rewrite the on-disk content first.
        if (obj.get("fixture_override")) |override| {
            const file_name = obj.get("file").?.string;
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file_name, .data = override.string });
        }

        var outcome_error: ?[]const u8 = null;
        var outcome_value: Value = .null;

        if (std.mem.startsWith(u8, name, "csv")) {
            const file_name = obj.get("file").?.string;
            var fields: ?[]const []const u8 = null;
            if (obj.get("fields")) |fval| {
                var list = try arena.alloc([]const u8, fval.array.items.len);
                for (fval.array.items, 0..) |item, i| list[i] = item.string;
                fields = list;
            }
            var keys: []const []const u8 = &.{};
            if (obj.get("input_keys")) |kval| {
                var list = try arena.alloc([]const u8, kval.array.items.len);
                for (kval.array.items, 0..) |item, i| list[i] = item.string;
                keys = list;
            }
            if (dl.fromCsv(arena, io, file_name, fields, keys)) |examples| {
                outcome_value = try rowsTagged(arena, examples);
            } else |err| {
                outcome_error = @errorName(err);
            }
        } else if (std.mem.eql(u8, name, "json")) {
            const file_name = obj.get("file").?.string;
            var keys: []const []const u8 = &.{};
            if (obj.get("input_keys")) |kval| {
                var list = try arena.alloc([]const u8, kval.array.items.len);
                for (kval.array.items, 0..) |item, i| list[i] = item.string;
                keys = list;
            }
            if (dl.fromJson(arena, io, file_name, null, keys)) |examples| {
                outcome_value = try rowsTagged(arena, examples);
            } else |err| {
                outcome_error = @errorName(err);
            }
        } else if (std.mem.eql(u8, name, "sample")) {
            const examples = dl.fromCsv(arena, io, "big.csv", null, &.{}) catch return fail(index, "fixture load failed", .{});
            var rng = dszig.pyrandom.Random.init(@intCast(obj.get("seed").?.integer));
            const n: usize = @intCast(obj.get("n").?.integer);
            if (dl.sample(arena, examples, n, &rng)) |sampled| {
                outcome_value = try rowsTagged(arena, sampled);
            } else |err| {
                outcome_error = @errorName(err);
            }
        } else if (std.mem.eql(u8, name, "split")) {
            const examples = dl.fromCsv(arena, io, "big.csv", null, &.{}) catch return fail(index, "fixture load failed", .{});
            var rng = dszig.pyrandom.Random.init(@intCast(obj.get("seed").?.integer));
            const ts = obj.get("train_size").?;
            const train_size: ?dszig.dataloader.Size = if (ts.object.get("float")) |f|
                .{ .float = f.float }
            else
                .{ .integer = @intCast(ts.object.get("int").?.integer) };
            var test_size: ?dszig.dataloader.Size = null;
            if (obj.get("test_size")) |vs| {
                if (vs != .null) {
                    test_size = if (vs.object.get("float")) |f|
                        .{ .float = f.float }
                    else
                        .{ .integer = @intCast(vs.object.get("int").?.integer) };
                }
            }
            if (dl.trainTestSplit(arena, examples, train_size, test_size, &rng)) |split| {
                var rec: Record = .empty;
                try rec.put(arena, "train", try rowsTagged(arena, split.train));
                try rec.put(arena, "test", try rowsTagged(arena, split.@"test"));
                outcome_value = .{ .object = rec };
            } else |err| {
                outcome_error = @errorName(err);
            }
        } else return fail(index, "unknown case kind {s}", .{name});

        if (expected.get("error")) |expected_error| {
            const zig_err = outcome_error orelse
                return fail(index, "expected error '{s}' but input succeeded", .{expected_error.string});
            const translated = translateError(arena, zig_err, obj) catch
                return fail(index, "untranslatable error {s}", .{zig_err});
            if (!std.mem.eql(u8, translated, expected_error.string)) {
                return fail(index, "expected error '{s}' got '{s}'", .{ expected_error.string, translated });
            }
        } else if (expected.get("value")) |expected_value| {
            if (outcome_error) |zig_err| {
                return fail(index, "expected success got error {s}", .{zig_err});
            }
            try compareValue(arena, index, "value", expected_value, outcome_value);
        }
    }
}

fn renderSize(arena: Allocator, size: Value) []const u8 {
    if (size.object.get("float")) |f| {
        return floatRepr(arena, f.float) catch "0.0";
    }
    return std.fmt.allocPrint(arena, "{d}", .{size.object.get("int").?.integer}) catch "0";
}

fn translateError(arena: Allocator, zig_err: []const u8, case: Record) error{Untranslatable}![]const u8 {
    if (std.mem.eql(u8, zig_err, "FileNotFound")) {
        const file_name = case.get("file").?.string;
        return std.fmt.allocPrint(arena, "FileNotFoundError: Unable to find '{s}'", .{file_name}) catch error.Untranslatable;
    }
    if (std.mem.eql(u8, zig_err, "DatasetEmpty")) return "ValueError: Instruction \"train\" corresponds to no data!";
    if (std.mem.eql(u8, zig_err, "DatasetGeneration")) return "DatasetGenerationError: An error occurred while generating the dataset";
    if (std.mem.eql(u8, zig_err, "SampleOutOfRange")) return "ValueError: Sample larger than population or is negative";
    if (std.mem.eql(u8, zig_err, "MissingField")) {
        const field = case.get("fields").?.array.items[0].string;
        return std.fmt.allocPrint(arena, "KeyError: '{s}'", .{field}) catch error.Untranslatable;
    }
    if (std.mem.eql(u8, zig_err, "InvalidTrainSize")) {
        const ts = renderSize(arena, case.get("train_size").?);
        return std.fmt.allocPrint(arena, "ValueError: Invalid `train_size`. Please provide a float between 0 and 1 to represent the proportion of the dataset to include in the train split or an int to represent the absolute number of samples to include in the train split. Received `train_size`: {s}.", .{ts}) catch error.Untranslatable;
    }
    if (std.mem.eql(u8, zig_err, "InvalidTestSize")) {
        const ts = renderSize(arena, case.get("test_size").?);
        return std.fmt.allocPrint(arena, "ValueError: Invalid `test_size`. Please provide a float between 0 and 1 to represent the proportion of the dataset to include in the test split or an int to represent the absolute number of samples to include in the test split. Received `test_size`: {s}.", .{ts}) catch error.Untranslatable;
    }
    if (std.mem.eql(u8, zig_err, "TrainTestSizeOverflow")) {
        // The reference reports the computed integer endpoints.
        const train_end = sizeEnd(case.get("train_size").?, 20);
        const test_end = sizeEnd(case.get("test_size").?, 20);
        return std.fmt.allocPrint(arena, "ValueError: `train_size` + `test_size` cannot exceed the total number of samples. Received `train_size`: {d}, `test_size`: {d}, and `dataset_size`: 20.", .{ train_end, test_end }) catch error.Untranslatable;
    }
    return error.Untranslatable;
}
