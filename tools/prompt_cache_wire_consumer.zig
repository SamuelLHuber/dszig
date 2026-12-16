const std = @import("std");
const dszig = @import("dszig");
const sdk = dszig.sdk_response;
const Value = dszig.Value;

fn jsonEqual(a: Value, b: Value) bool {
    if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
    return switch (a) {
        .null => true,
        .bool => |x| x == b.bool,
        .integer => |x| x == b.integer,
        .float => |x| x == b.float,
        .number_string => |x| std.mem.eql(u8, x, b.number_string),
        .string => |x| std.mem.eql(u8, x, b.string),
        .array => |x| blk: {
            if (x.items.len != b.array.items.len) break :blk false;
            for (x.items, b.array.items) |ai, bi| {
                if (!jsonEqual(ai, bi)) break :blk false;
            }
            break :blk true;
        },
        .object => |x| blk: {
            if (x.count() != b.object.count()) break :blk false;
            var it = x.iterator();
            while (it.next()) |entry| {
                const other = b.object.get(entry.key_ptr.*) orelse break :blk false;
                if (!jsonEqual(entry.value_ptr.*, other)) break :blk false;
            }
            break :blk true;
        },
        .custom => false,
    };
}

fn dropKeys(arena: std.mem.Allocator, value: Value, keys: []const []const u8) !Value {
    // The Python boundary strips "model" and stream flags; align both sides by
    // removing nothing here — payloads compare as produced.
    _ = arena;
    _ = keys;
    return value;
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(16 * 1024 * 1024));
    const cases = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    if (cases != .array) return error.InvalidOracle;

    var client: std.http.Client = .{ .allocator = init.gpa, .io = init.io };
    defer client.deinit();

    var index: usize = 0;
    for (cases.array.items) |case| {
        index += 1;
        if (case != .object) return error.InvalidOracle;
        const name = case.object.get("name").?.string;
        const canonical = case.object.get("canonical") orelse return error.InvalidOracle;
        const expected = case.object.get("expected") orelse return error.InvalidOracle;

        const request = sdk.Request.fromValue(arena, canonical) catch |err| {
            std.debug.print("{s}: canonical request rejected: {s}\n", .{ name, @errorName(err) });
            return error.OracleMismatch;
        };
        defer request.release();

        const provider: dszig.lm.OpenAI = .{
            .client = &client,
            .base_url = "https://example.invalid/v1",
            .model = "unused",
            .api = .chat_completions,
        };
        const wire = provider.requestBody(arena, request) catch |err| {
            if (expected.object.get("error")) |_| continue;
            std.debug.print("{s}: wire build failed: {s}\n", .{ name, @errorName(err) });
            return error.OracleMismatch;
        };
        if (expected.object.get("error")) |expected_error| {
            std.debug.print("{s}: expected error '{s}' but wire build succeeded\n", .{ name, expected_error.string });
            return error.OracleMismatch;
        }
        const actual = dszig.json_repair.parseJson(arena, wire.body) catch {
            std.debug.print("{s}: wire body is not valid JSON\n", .{name});
            return error.OracleMismatch;
        };
        const expected_payload = expected.object.get("payload") orelse return error.InvalidOracle;
        // The Python boundary omits "model"; both sides include max token naming
        // per their own dialect mapping, compared verbatim here.
        var adjusted = actual;
        if (actual == .object) {
            var copy = actual.object;
            _ = copy.swapRemove("model");
            adjusted = .{ .object = copy };
        }
        if (!jsonEqual(expected_payload, adjusted)) {
            std.debug.print("{s}: payload mismatch\n  expected: ", .{name});
            expected_payload.dump();
            std.debug.print("\n  actual: ", .{});
            adjusted.dump();
            std.debug.print("\n", .{});
            return error.OracleMismatch;
        }
    }
    _ = dropKeys;
    std.debug.print("ok: {d} wire scenarios verified\n", .{index});
}
