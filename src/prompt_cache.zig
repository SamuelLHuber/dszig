//! `dspy.lm15.CacheConfig`: provider-side prompt-cache intent, distinct from
//! DSPy's answer cache. Validation messages and the serialized wire shape
//! match lm15 exactly; type-level rejection of non-string/non-int fields is a
//! comptime difference of the typed Zig API.

const std = @import("std");
const runtime_value = @import("runtime_value.zig");

const Allocator = std.mem.Allocator;
const Value = runtime_value.Value;

pub const Mode = enum {
    auto,
    off,

    pub fn name(self: Mode) []const u8 {
        return @tagName(self);
    }
};

pub const Retention = enum {
    short,
    long,

    pub fn name(self: Retention) []const u8 {
        return @tagName(self);
    }
};

pub const Prefix = enum {
    stable,
    history,

    pub fn name(self: Prefix) []const u8 {
        return @tagName(self);
    }
};

pub const CacheConfig = struct {
    mode: Mode = .auto,
    retention: ?Retention = null,
    key: ?[]const u8 = null,
    prefix_until_index: ?u64 = null,
    prefix: ?Prefix = null,
    resource: ?[]const u8 = null,

    pub const rejection_max_bytes = 160;

    /// Null when valid; otherwise the exact Python exception line lm15 raises,
    /// `TypeError: ...` or `ValueError: ...`. Python raises TypeError for
    /// wrong-type inputs the Zig type system rejects at comptime; only the
    /// value-level rejections reachable through deserialization appear here.
    pub fn rejection(self: CacheConfig, storage: *[rejection_max_bytes]u8) ?[]const u8 {
        if (self.key) |key| {
            if (key.len == 0) return "ValueError: CacheConfig.key cannot be empty";
        }
        if (self.resource) |resource| {
            if (resource.len == 0) return "ValueError: CacheConfig.resource cannot be empty";
        }
        if (self.mode == .off and (self.retention != null or self.key != null or
            self.prefix != null or self.prefix_until_index != null or self.resource != null))
        {
            return "ValueError: CacheConfig(mode='off') cannot specify retention, key, prefix, prefix_until_index, or resource";
        }
        if (self.prefix != null and self.prefix_until_index != null) {
            return "ValueError: CacheConfig cannot specify both prefix and prefix_until_index";
        }
        if (self.prefix_until_index) |index| {
            if (index < 0) {
                return std.fmt.bufPrint(storage, "ValueError: prefix_until_index must be >= 0", .{}) catch unreachable;
            }
        }
        return null;
    }

    pub fn isValid(self: CacheConfig) bool {
        var storage: [rejection_max_bytes]u8 = undefined;
        return self.rejection(&storage) == null;
    }

    /// JSON form of the lm15 wire dict, used inside canonical request and
    /// cache-key serialization. `mode` is always present; empty optional
    /// fields are omitted in lm15's fixed field order.
    pub fn jsonStringify(self: CacheConfig, jws: *std.json.Stringify) error{WriteFailed}!void {
        try jws.beginObject();
        try jws.objectField("mode");
        try jws.write(self.mode.name());
        if (self.retention) |retention| {
            try jws.objectField("retention");
            try jws.write(retention.name());
        }
        if (self.key) |key| {
            try jws.objectField("key");
            try jws.write(key);
        }
        if (self.prefix_until_index) |index| {
            try jws.objectField("prefix_until_index");
            try jws.write(index);
        }
        if (self.prefix) |prefix| {
            try jws.objectField("prefix");
            try jws.write(prefix.name());
        }
        if (self.resource) |resource| {
            try jws.objectField("resource");
            try jws.write(resource);
        }
        try jws.endObject();
    }

    /// lm15 `cache_config_to_dict`: insertion-ordered fields with empty
    /// optional values omitted. `mode` is always present.
    pub fn toValue(self: CacheConfig, arena: Allocator) Allocator.Error!Value {
        var object: runtime_value.ObjectMap = .empty;
        try object.put(arena, "mode", .{ .string = self.mode.name() });
        if (self.retention) |retention| try object.put(arena, "retention", .{ .string = retention.name() });
        if (self.key) |key| try object.put(arena, "key", .{ .string = key });
        if (self.prefix_until_index) |index| try object.put(arena, "prefix_until_index", .{ .integer = @intCast(index) });
        if (self.prefix) |prefix| try object.put(arena, "prefix", .{ .string = prefix.name() });
        if (self.resource) |resource| try object.put(arena, "resource", .{ .string = resource });
        return .{ .object = object };
    }
};

/// lm15 `cache_config_from_dict`: unknown or invalid wire values reject with
/// the same messages Python raises, in `CacheConfig.__post_init__` precedence
/// order (mode, retention, prefix, key, resource, off-combination,
/// prefix/index exclusion, index type and sign). Returns null when `value` is
/// not an object at all, mirroring the typed boundary refusing a non-mapping.
pub fn fromValue(value: Value, storage: *[CacheConfig.rejection_max_bytes]u8) union(enum) {
    config: CacheConfig,
    rejection: []const u8,
    missing,
} {
    if (value != .object) return .missing;
    const object = value.object;

    const Raw = struct {
        mode: ?Value = null,
        retention: ?Value = null,
        key: ?Value = null,
        prefix_until_index: ?Value = null,
        prefix: ?Value = null,
        resource: ?Value = null,
    };
    var raw: Raw = .{};
    if (object.get("mode")) |v| raw.mode = v;
    if (object.get("retention")) |v| raw.retention = v;
    if (object.get("key")) |v| raw.key = v;
    if (object.get("prefix_until_index")) |v| raw.prefix_until_index = v;
    if (object.get("prefix")) |v| raw.prefix = v;
    if (object.get("resource")) |v| raw.resource = v;

    var out: CacheConfig = .{};

    // Steps 1-3: mode/retention/prefix. lm15 has no type check here: any
    // non-matching value (including null mode, ints, bools) raises ValueError
    // naming the Python-formatted value. Null retention/prefix mean absent.
    if (raw.mode) |v| {
        out.mode = parseEnumValue(Mode, v) orelse {
            return .{ .rejection = unsupportedEnumMessage(storage, "mode", v) };
        };
    }
    if (raw.retention) |v| {
        if (v != .null) {
            out.retention = parseEnumValue(Retention, v) orelse {
                return .{ .rejection = unsupportedEnumMessage(storage, "retention", v) };
            };
        }
    }
    if (raw.prefix) |v| {
        if (v != .null) {
            out.prefix = parseEnumValue(Prefix, v) orelse {
                return .{ .rejection = unsupportedEnumMessage(storage, "prefix", v) };
            };
        }
    }
    // Steps 4-5: key/resource text, non-empty when present.
    if (raw.key) |v| {
        if (v == .null) {} else if (v != .string) {
            return .{ .rejection = "TypeError: CacheConfig.key must be a string" };
        } else {
            if (v.string.len == 0) return .{ .rejection = "ValueError: CacheConfig.key cannot be empty" };
            out.key = v.string;
        }
    }
    if (raw.resource) |v| {
        if (v == .null) {} else if (v != .string) {
            return .{ .rejection = "TypeError: CacheConfig.resource must be a string" };
        } else {
            if (v.string.len == 0) return .{ .rejection = "ValueError: CacheConfig.resource cannot be empty" };
            out.resource = v.string;
        }
    }
    // Step 8 first half: index type coercion happens before the off-combination
    // and exclusion checks in Python? No: `__post_init__` runs off-combination
    // and exclusion BEFORE the index coercion. Reproduce that order exactly.
    if (out.mode == .off and (out.retention != null or out.key != null or
        out.prefix != null or raw.prefix_until_index != null or out.resource != null))
    {
        return .{ .rejection = "ValueError: CacheConfig(mode='off') cannot specify retention, key, prefix, prefix_until_index, or resource" };
    }
    if (out.prefix != null and raw.prefix_until_index != null) {
        return .{ .rejection = "ValueError: CacheConfig cannot specify both prefix and prefix_until_index" };
    }
    if (raw.prefix_until_index) |v| {
        switch (v) {
            .null => {},
            .integer => |index| {
                if (index < 0) return .{ .rejection = "ValueError: prefix_until_index must be >= 0" };
                out.prefix_until_index = @intCast(index);
            },
            .float => |index| {
                // lm15 coerces same-valued floats (2.0 -> 2) and rejects the rest.
                if (@floor(index) == index and index >= -9.007199254740992e15 and index <= 9.007199254740992e15) {
                    const coerced: i64 = @intFromFloat(index);
                    if (coerced < 0) return .{ .rejection = "ValueError: prefix_until_index must be >= 0" };
                    out.prefix_until_index = @intCast(coerced);
                } else {
                    return .{ .rejection = "TypeError: prefix_until_index must be an int" };
                }
            },
            else => return .{ .rejection = "TypeError: prefix_until_index must be an int" },
        }
    }
    return .{ .config = out };
}

fn parseEnumValue(comptime T: type, value: Value) ?T {
    if (value != .string) return null;
    return std.meta.stringToEnum(T, value.string);
}

/// Python `str(value)` for the scalars that reach cache-config validation:
/// None/True/False, bare strings and numbers, matching f-string interpolation.
fn writePythonScalar(writer: *std.Io.Writer, value: Value) std.Io.Writer.Error!void {
    switch (value) {
        .null => try writer.writeAll("None"),
        .bool => |b| try writer.writeAll(if (b) "True" else "False"),
        .integer => |i| try writer.print("{d}", .{i}),
        .float => |f| {
            if (std.math.isNan(f)) {
                try writer.writeAll("nan");
            } else if (std.math.isPositiveInf(f)) {
                try writer.writeAll("inf");
            } else if (std.math.isNegativeInf(f)) {
                try writer.writeAll("-inf");
            } else {
                var buf: [64]u8 = undefined;
                const digits = std.fmt.bufPrint(&buf, "{d}", .{f}) catch unreachable;
                try writer.writeAll(digits);
                const integral = std.mem.indexOfAny(u8, digits, ".eE") == null;
                if (integral) try writer.writeAll(".0");
            }
        },
        .number_string => |s| try writer.writeAll(s),
        .string => |s| try writer.writeAll(s),
        else => try writer.writeAll("<unsupported>"),
    }
}

fn unsupportedEnumMessage(storage: *[CacheConfig.rejection_max_bytes]u8, comptime field: []const u8, value: Value) []const u8 {
    var stream: std.Io.Writer = .fixed(storage);
    stream.print("ValueError: unsupported cache {s}: ", .{field}) catch unreachable;
    writePythonScalar(&stream, value) catch unreachable;
    return stream.buffered();
}

test "CacheConfig validation and serde mirror lm15" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var storage: [CacheConfig.rejection_max_bytes]u8 = undefined;

    const valid: CacheConfig = .{ .prefix = .stable };
    try std.testing.expect(valid.isValid());
    const encoded = try valid.toValue(arena);
    const json = try std.json.Stringify.valueAlloc(arena, encoded, .{});
    try std.testing.expectEqualStrings("{\"mode\":\"auto\",\"prefix\":\"stable\"}", json);

    const off_with_prefix: CacheConfig = .{ .mode = .off, .prefix = .stable };
    try std.testing.expectEqualStrings(
        "ValueError: CacheConfig(mode='off') cannot specify retention, key, prefix, prefix_until_index, or resource",
        off_with_prefix.rejection(&storage).?,
    );

    const both: CacheConfig = .{ .prefix = .history, .prefix_until_index = 2 };
    try std.testing.expectEqualStrings(
        "ValueError: CacheConfig cannot specify both prefix and prefix_until_index",
        both.rejection(&storage).?,
    );
}

test "fromValue reproduces lm15 cache_config_from_dict validation" {
    var storage: [CacheConfig.rejection_max_bytes]u8 = undefined;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var object: runtime_value.ObjectMap = .empty;
    try object.put(arena, "mode", .{ .string = "bogus" });
    switch (fromValue(.{ .object = object }, &storage)) {
        .rejection => |message| try std.testing.expectEqualStrings("ValueError: unsupported cache mode: bogus", message),
        else => return error.TestUnexpectedResult,
    }

    var null_mode: runtime_value.ObjectMap = .empty;
    try null_mode.put(arena, "mode", .null);
    switch (fromValue(.{ .object = null_mode }, &storage)) {
        .rejection => |message| try std.testing.expectEqualStrings("ValueError: unsupported cache mode: None", message),
        else => return error.TestUnexpectedResult,
    }

    var coerced: runtime_value.ObjectMap = .empty;
    try coerced.put(arena, "prefix_until_index", .{ .float = 2.0 });
    switch (fromValue(.{ .object = coerced }, &storage)) {
        .config => |config| try std.testing.expectEqual(@as(u64, 2), config.prefix_until_index.?),
        else => return error.TestUnexpectedResult,
    }

    var fractional: runtime_value.ObjectMap = .empty;
    try fractional.put(arena, "prefix_until_index", .{ .float = 2.5 });
    switch (fromValue(.{ .object = fractional }, &storage)) {
        .rejection => |message| try std.testing.expectEqualStrings("TypeError: prefix_until_index must be an int", message),
        else => return error.TestUnexpectedResult,
    }
}
