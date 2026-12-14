const std = @import("std");
const dszig = @import("dszig");
const errors = dszig.errors;
const Value = dszig.Value;

fn kindFromName(name: []const u8) !errors.Kind {
    return std.meta.stringToEnum(errors.Kind, name) orelse error.UnknownKind;
}

fn providerFromName(name: []const u8) !errors.Provider {
    if (std.mem.eql(u8, name, "openai")) return .openai;
    if (std.mem.eql(u8, name, "anthropic")) return .anthropic;
    if (std.mem.eql(u8, name, "gemini")) return .gemini;
    return .generic;
}

fn reqField(obj: Value, key: []const u8) !Value {
    if (obj != .object) return error.InvalidOracle;
    return obj.object.get(key) orelse error.InvalidOracle;
}

fn expectBool(label: []const u8, expected: bool, actual: bool) !void {
    if (expected != actual) {
        std.debug.print("mismatch {s}: expected {} got {}\n", .{ label, expected, actual });
        return error.OracleMismatch;
    }
}

fn expectOptionalSeconds(label: []const u8, expected: Value, actual: ?f64) !void {
    switch (expected) {
        .null => if (actual != null) {
            std.debug.print("{s}: expected null got {d}\n", .{ label, actual.? });
            return error.OracleMismatch;
        },
        .integer => |n| {
            if (actual == null or actual.? != @as(f64, @floatFromInt(n))) {
                std.debug.print("{s}: expected {d} got {?d}\n", .{ label, n, actual });
                return error.OracleMismatch;
            }
        },
        .float => |n| {
            if (actual == null or actual.? != n) {
                std.debug.print("{s}: expected {d} got {?d}\n", .{ label, n, actual });
                return error.OracleMismatch;
            }
        },
        else => return error.InvalidOracle,
    }
}

pub fn main(init: std.process.Init) !void {
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) return error.InvalidArguments;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(4 * 1024 * 1024));
    const root = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});

    const taxonomy = try reqField(root, "taxonomy");
    for (taxonomy.array.items) |row| {
        const kind_name = (try reqField(row, "kind")).string;
        const kind = try kindFromName(kind_name);

        const expected_code = try reqField(row, "default_code");
        const actual_code = kind.defaultCode();
        switch (expected_code) {
            .null => if (actual_code != null) {
                std.debug.print("default_code mismatch for {s}: expected null got {s}\n", .{ kind_name, actual_code.? });
                return error.OracleMismatch;
            },
            .string => |s| if (actual_code == null or !std.mem.eql(u8, s, actual_code.?)) {
                std.debug.print("default_code mismatch for {s}: expected {s} got {?s}\n", .{ kind_name, s, actual_code });
                return error.OracleMismatch;
            },
            else => return error.InvalidOracle,
        }

        const expected_retryable = (try reqField(row, "retryable")).bool;
        try expectBool(kind_name, expected_retryable, kind.isRetryable());
        try expectBool(kind_name, expected_retryable, errors.isRetryableLmError(kind.toError()));

        try expectBool(kind_name, (try reqField(row, "is_dspy_error")).bool, kind.isDSPyError());
        try expectBool(kind_name, (try reqField(row, "is_lm_error")).bool, kind.isLMError());
        try expectBool(kind_name, (try reqField(row, "is_config_error")).bool, kind.isLMConfigurationError());
        try expectBool(kind_name, (try reqField(row, "is_provider_error")).bool, kind.isLMProviderError());
        try expectBool(kind_name, (try reqField(row, "is_invalid_request_error")).bool, kind.isLMInvalidRequestError());
        try expectBool(kind_name, (try reqField(row, "is_unexpected_error")).bool, kind.isLMUnexpectedError());
    }

    const status_cases = try reqField(root, "status_cases");
    for (status_cases.array.items) |row| {
        const status: u16 = @intCast((try reqField(row, "status")).integer);
        const expected = try kindFromName((try reqField(row, "kind")).string);
        const actual = errors.mapHttpStatus(status);
        if (expected != actual) {
            std.debug.print("status {d}: expected {s} got {s}\n", .{ status, @tagName(expected), @tagName(actual) });
            return error.OracleMismatch;
        }
    }

    // Fixed point after every HTTP-date below; numeric parsing is independent
    // of this value, while all date cases are in the past and canonically zero.
    const fixed_now: i64 = 1_445_500_000;
    const retry_after_cases = try reqField(root, "retry_after_cases");
    for (retry_after_cases.array.items) |row| {
        const input = (try reqField(row, "input")).string;
        try expectOptionalSeconds(input, try reqField(row, "seconds"), errors.parseRetryAfterSecondsAt(input, fixed_now));
    }
    const retry_after_ms_cases = try reqField(root, "retry_after_ms_cases");
    for (retry_after_ms_cases.array.items) |row| {
        const input = (try reqField(row, "input")).string;
        try expectOptionalSeconds(input, try reqField(row, "seconds"), errors.parseRetryAfterMilliseconds(input));
    }

    const provider_cases = try reqField(root, "provider_cases");
    for (provider_cases.array.items) |row| {
        const prov_name = (try reqField(row, "provider")).string;
        const prov = try providerFromName(prov_name);
        const status: u16 = @intCast((try reqField(row, "status")).integer);
        const body = (try reqField(row, "body")).string;
        const expected = try kindFromName((try reqField(row, "kind")).string);
        const actual = try errors.classifyProviderHttpError(arena, prov, status, body);
        if (expected != actual) {
            std.debug.print(
                "provider {s} status {d} body={s}: expected {s} got {s}\n",
                .{ prov_name, status, body, @tagName(expected), @tagName(actual) },
            );
            return error.OracleMismatch;
        }
    }
}
