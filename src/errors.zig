//! Native DSPy 3.5.0 error taxonomy, hierarchy predicates, retry classification,
//! and provider HTTP error classifiers (ported from `dspy/utils/exceptions.py`,
//! `dspy/clients/errors.py`, and vendored `lm15` error mapping).
//!
//! Zig uses flat error sets rather than Python exception object hierarchies.
//! Each DSPy exception class maps to a distinct Zig error value, composed into
//! error sets that mirror DSPy 3.5.0's class hierarchy, paired with `Kind` for
//! exhaustive switching, `defaultCode()`, and hierarchy queries.
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const pyjson = @import("pyjson.zig");
const runtime = @import("runtime_value.zig");
const Value = runtime.Value;

pub const LMTransportError = error{LMTransport};
pub const LMLockTimeoutError = error{LMLockTimeout};
pub const LMCollectionLimitError = error{LMCollectionLimit};
pub const LMNotConfiguredError = error{NoLM};
pub const LMConfigurationError = LMNotConfiguredError || error{LMConfiguration};
pub const LMUnsupportedFeatureError = error{UnsupportedFeature};
pub const LMAuthError = error{LMAuth};
pub const LMBillingError = error{LMBilling};
pub const LMRateLimitError = error{LMRateLimit};
pub const ContextWindowExceededError = error{ContextWindowExceeded};
pub const LMUnsupportedModelError = error{LMUnsupportedModel};
pub const LMInvalidRequestError = ContextWindowExceededError || LMUnsupportedModelError || error{LMInvalidRequest};
pub const LMTimeoutError = error{LMTimeout};
pub const LMServerError = error{LMServer};
pub const LMProviderError = LMAuthError || LMBillingError || LMRateLimitError ||
    LMInvalidRequestError || LMTimeoutError || LMServerError || error{LMProvider};
pub const LMStreamAssemblyError = error{LMStreamAssembly};
pub const LMUnexpectedError = LMStreamAssemblyError || error{LMUnexpected};
pub const LMError = LMTransportError || LMLockTimeoutError || LMCollectionLimitError ||
    LMConfigurationError || LMUnsupportedFeatureError || LMProviderError ||
    LMUnexpectedError || error{LMFailure};
pub const AdapterParseError = error{AdapterParse};
pub const CodeInterpreterError = error{ CodeInterpreter, CodeExecution };
pub const DSPyError = LMError || AdapterParseError || CodeInterpreterError;

/// Structured metadata corresponding to `dspy.DSPyError` attributes.
/// All string slices are caller-owned / borrowed; no heap allocation is required.
pub const Details = struct {
    kind: Kind,
    code: ?[]const u8 = null,
    model: ?[]const u8 = null,
    provider: ?[]const u8 = null,
    provider_code: ?[]const u8 = null,
    status: ?u16 = null,
    request_id: ?[]const u8 = null,
    retry_after: ?f64 = null,
    feature: ?[]const u8 = null,
    message: []const u8 = "",

    pub fn effectiveCode(self: Details) ?[]const u8 {
        return self.code orelse self.kind.defaultCode();
    }
};

pub const Kind = enum {
    dspy_error,
    lm_error,
    transport,
    lock_timeout,
    collection_limit,
    configuration,
    not_configured,
    unsupported_feature,
    provider,
    unexpected,
    stream_assembly,
    auth,
    billing,
    rate_limit,
    invalid_request,
    context_window_exceeded,
    unsupported_model,
    timeout,
    server,
    adapter_parse_error,
    code_interpreter,
    code_execution,

    /// Matches `default_code` on each class in DSPy 3.5.0 `utils/exceptions.py`.
    pub fn defaultCode(self: Kind) ?[]const u8 {
        return switch (self) {
            .dspy_error, .code_interpreter, .code_execution => null,
            .lm_error => "lm_error",
            .transport => "transport",
            .lock_timeout => "lock_timeout",
            .collection_limit => "collection_limit",
            .configuration => "configuration",
            .not_configured => "not_configured",
            .unsupported_feature => "unsupported_feature",
            .provider => "provider",
            .unexpected => "unexpected",
            .stream_assembly => "stream_assembly",
            .auth => "auth",
            .billing => "billing",
            .rate_limit => "rate_limit",
            .invalid_request => "invalid_request",
            .context_window_exceeded => "context_window_exceeded",
            .unsupported_model => "unsupported_model",
            .timeout => "timeout",
            .server => "server",
            .adapter_parse_error => "adapter_parse_error",
        };
    }

    /// Matches `_RETRYABLE_LM_ERRORS` in DSPy 3.5.0 `utils/exceptions.py`:
    /// `(LMRateLimitError, LMTimeoutError, LMServerError, LMTransportError, LMLockTimeoutError)`.
    pub fn isRetryable(self: Kind) bool {
        return switch (self) {
            .rate_limit, .timeout, .server, .transport, .lock_timeout => true,
            else => false,
        };
    }

    pub fn isDSPyError(self: Kind) bool {
        _ = self;
        return true;
    }

    pub fn isLMError(self: Kind) bool {
        return switch (self) {
            .dspy_error, .adapter_parse_error, .code_interpreter, .code_execution => false,
            else => true,
        };
    }

    pub fn isLMConfigurationError(self: Kind) bool {
        return self == .configuration or self == .not_configured;
    }

    pub fn isLMProviderError(self: Kind) bool {
        return switch (self) {
            .provider,
            .auth,
            .billing,
            .rate_limit,
            .invalid_request,
            .context_window_exceeded,
            .unsupported_model,
            .timeout,
            .server,
            => true,
            else => false,
        };
    }

    pub fn isLMInvalidRequestError(self: Kind) bool {
        return self == .invalid_request or self == .context_window_exceeded or self == .unsupported_model;
    }

    pub fn isLMUnexpectedError(self: Kind) bool {
        return self == .unexpected or self == .stream_assembly;
    }

    pub fn isCodeInterpreterError(self: Kind) bool {
        return self == .code_interpreter or self == .code_execution;
    }

    pub fn toError(self: Kind) DSPyError {
        return switch (self) {
            .dspy_error, .lm_error => error.LMFailure,
            .transport => error.LMTransport,
            .lock_timeout => error.LMLockTimeout,
            .collection_limit => error.LMCollectionLimit,
            .configuration => error.LMConfiguration,
            .not_configured => error.NoLM,
            .unsupported_feature => error.UnsupportedFeature,
            .provider => error.LMProvider,
            .unexpected => error.LMUnexpected,
            .stream_assembly => error.LMStreamAssembly,
            .auth => error.LMAuth,
            .billing => error.LMBilling,
            .rate_limit => error.LMRateLimit,
            .invalid_request => error.LMInvalidRequest,
            .context_window_exceeded => error.ContextWindowExceeded,
            .unsupported_model => error.LMUnsupportedModel,
            .timeout => error.LMTimeout,
            .server => error.LMServer,
            .adapter_parse_error => error.AdapterParse,
            .code_interpreter => error.CodeInterpreter,
            .code_execution => error.CodeExecution,
        };
    }

    pub fn fromError(err: anyerror) ?Kind {
        return switch (err) {
            error.LMFailure => .lm_error,
            error.LMTransport => .transport,
            error.LMLockTimeout => .lock_timeout,
            error.LMCollectionLimit => .collection_limit,
            error.LMConfiguration => .configuration,
            error.NoLM => .not_configured,
            error.UnsupportedFeature => .unsupported_feature,
            error.LMProvider => .provider,
            error.LMUnexpected => .unexpected,
            error.LMStreamAssembly => .stream_assembly,
            error.LMAuth => .auth,
            error.LMBilling => .billing,
            error.LMRateLimit => .rate_limit,
            error.LMInvalidRequest => .invalid_request,
            error.ContextWindowExceeded => .context_window_exceeded,
            error.LMUnsupportedModel => .unsupported_model,
            error.LMTimeout => .timeout,
            error.LMServer => .server,
            error.AdapterParse => .adapter_parse_error,
            error.CodeInterpreter => .code_interpreter,
            error.CodeExecution => .code_execution,
            else => null,
        };
    }
};

/// Native equivalent of `dspy.is_retryable_lm_error(error)`.
/// Matches DSPy 3.5.0: retryable iff the error is one of `LMRateLimit`,
/// `LMTimeout`, `LMServer`, `LMTransport`, `LMLockTimeout` (or an explicit
/// custom-engine `RetryableLMFailure`).
pub fn isRetryableLmError(err: anyerror) bool {
    if (err == error.RetryableLMFailure) return true;
    const kind = Kind.fromError(err) orelse return false;
    return kind.isRetryable();
}

pub const Provider = enum {
    generic,
    openai,
    anthropic,
    gemini,
};

/// Exact port of `lm15.errors.map_http_error` status mapping.
pub fn mapHttpStatus(status: u16) Kind {
    if (status == 401 or status == 403) return .auth;
    if (status == 402) return .billing;
    if (status == 408 or status == 504) return .timeout;
    if (status == 429) return .rate_limit;
    if (status == 400 or status == 404 or status == 409 or status == 413 or status == 422) return .invalid_request;
    if (status >= 500 and status <= 599) return .server;
    return .provider;
}

const ModelNotFoundForm = struct {
    code: []const u8,
    prefix: ?[]const u8 = null,
    contains: ?[]const u8 = null,
    suffix: ?[]const u8 = null,
};

const model_not_found_forms = [_]ModelNotFoundForm{
    .{ .code = "not_found_error", .prefix = "model: " },
    .{ .code = "invalid_request_error", .contains = "The supported API model names are " },
    .{ .code = "1211" },
    .{ .code = "1214", .prefix = "modelCode: " },
    .{ .code = "400", .suffix = " is not a valid model ID" },
    .{ .code = "invalid-argument", .prefix = "Model not found: " },
    .{ .code = "validation_error", .contains = "The provided model identifier is invalid" },
    .{ .code = "invalid_request_error", .prefix = "Deployment ", .suffix = " doesn't exist or isn't accessible." },
};

fn isPinnedModelNotFoundCodeWithTextTests(code: []const u8) bool {
    for (model_not_found_forms) |form| {
        if (!std.mem.eql(u8, form.code, code)) continue;
        return form.prefix != null or form.contains != null or form.suffix != null;
    }
    return false;
}

/// Exact port of `lm15.errors.is_pinned_model_not_found` (MAP-15).
pub fn isPinnedModelNotFound(provider_code: ?[]const u8, message: ?[]const u8) bool {
    const code = provider_code orelse return false;
    if (code.len == 0) return false;
    const text = message orelse "";
    for (model_not_found_forms) |form| {
        if (!std.mem.eql(u8, form.code, code)) continue;
        if (form.prefix) |p| if (!std.mem.startsWith(u8, text, p)) continue;
        if (form.contains) |c| if (std.mem.indexOf(u8, text, c) == null) continue;
        if (form.suffix) |s| if (!std.mem.endsWith(u8, text, s)) continue;
        return true;
    }
    return false;
}

const AuthFailedForm = struct {
    code: []const u8,
    reason: ?[]const u8 = null,
    prefix: ?[]const u8 = null,
};

const auth_failed_forms = [_]AuthFailedForm{
    .{ .code = "INVALID_ARGUMENT", .reason = "API_KEY_INVALID" },
    .{ .code = "invalid-argument", .prefix = "Incorrect API key provided" },
};

/// Exact port of `lm15.errors.is_pinned_auth_failure` (MAP-18).
pub fn isPinnedAuthFailure(provider_code: ?[]const u8, message: ?[]const u8, reasons: []const []const u8) bool {
    const code = provider_code orelse return false;
    if (code.len == 0) return false;
    const text = message orelse "";
    for (auth_failed_forms) |form| {
        if (!std.mem.eql(u8, form.code, code)) continue;
        if (form.reason) |req| {
            var found = false;
            for (reasons) |r| {
                if (std.mem.eql(u8, r, req)) {
                    found = true;
                    break;
                }
            }
            if (!found) continue;
        }
        if (form.prefix) |p| if (!std.mem.startsWith(u8, text, p)) continue;
        return true;
    }
    return false;
}

fn parseNonnegativeSeconds(text: []const u8) ?f64 {
    // Python float() rejects hexadecimal strings; Zig parseFloat accepts them.
    const start: usize = if (text.len > 0 and (text[0] == '+' or text[0] == '-')) 1 else 0;
    if (text.len >= start + 2 and text[start] == '0' and (text[start + 1] == 'x' or text[start + 1] == 'X')) return null;
    const val = std.fmt.parseFloat(f64, text) catch return null;
    if (!std.math.isFinite(val) or val < 0) return null;
    return val;
}

fn monthNumber(name: []const u8) ?u8 {
    const names = [_][]const u8{ "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec" };
    if (name.len != 3) return null;
    var lower: [3]u8 = undefined;
    for (name, 0..) |byte, i| lower[i] = std.ascii.toLower(byte);
    for (names, 1..) |candidate, number| {
        if (std.mem.eql(u8, &lower, candidate)) return @intCast(number);
    }
    return null;
}

fn parseFixedWidth(comptime T: type, text: []const u8) ?T {
    if (text.len == 0) return null;
    for (text) |byte| if (!std.ascii.isDigit(byte)) return null;
    return std.fmt.parseInt(T, text, 10) catch null;
}

/// Days from the civil epoch, Howard Hinnant's serial algorithm.
fn daysFromCivil(year_input: i64, month: u8, day: u8) i64 {
    var year = year_input;
    if (month <= 2) year -= 1;
    const era = @divFloor(year, 400);
    const yoe = year - era * 400;
    const mp = @mod(@as(i64, month) + 9, 12);
    const doy = @divFloor(153 * mp + 2, 5) + day - 1;
    const doe = yoe * 365 + @divFloor(yoe, 4) - @divFloor(yoe, 100) + doy;
    return era * 146097 + doe - 719468;
}

fn asciiWhitespace(byte: u8) bool {
    return byte == ' ' or byte == '\t' or byte == '\r' or byte == '\n' or byte == 0x0b or byte == 0x0c;
}

fn splitAsciiWhitespace(text: []const u8, out: []?[]const u8) usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and asciiWhitespace(text[i])) i += 1;
        if (i >= text.len) break;
        const start_index = i;
        while (i < text.len and !asciiWhitespace(text[i])) i += 1;
        if (count < out.len) out[count] = text[start_index..i];
        count += 1;
    }
    return count;
}

fn lowerToken(comptime cap: usize, text: []const u8, out: *[cap]u8) ?[]const u8 {
    if (text.len > cap) return null;
    for (text, 0..) |byte, i| out[i] = std.ascii.toLower(byte);
    return out[0..text.len];
}

fn isDayName(text: []const u8) bool {
    const names = [_][]const u8{ "mon", "tue", "wed", "thu", "fri", "sat", "sun" };
    var lower: [9]u8 = undefined;
    const token = lowerToken(9, text, &lower) orelse return false;
    for (names) |name| if (std.mem.eql(u8, token, name)) return true;
    return false;
}

fn fullMonthNumber(text: []const u8) ?u8 {
    const names = [_][]const u8{ "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec", "january", "february", "march", "april", "june", "august", "september", "october", "november", "december" };
    var lower: [9]u8 = undefined;
    const token = lowerToken(9, text, &lower) orelse return null;
    // `may`/`june`/`july` are both abbreviations and full names in Python's
    // table; index order still yields the same month number.
    const months = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 6, 8, 9, 10, 11, 12 };
    if (std.mem.eql(u8, token, "july")) return 7;
    for (names, months) |name, number| {
        if (std.mem.eql(u8, token, name)) return number;
    }
    return null;
}

fn stripTrailingComma(text: []const u8) []const u8 {
    return if (text.len != 0 and text[text.len - 1] == ',') text[0 .. text.len - 1] else text;
}

fn parsePythonInt(text: []const u8) ?i64 {
    if (text.len == 0) return null;
    var start_index: usize = 0;
    if (text[0] == '+' or text[0] == '-') start_index = 1;
    if (start_index == text.len) return null;
    for (text[start_index..]) |byte| if (!std.ascii.isDigit(byte)) return null;
    return std.fmt.parseInt(i64, text, 10) catch null;
}

fn leapYear(year: i64) bool {
    return @rem(year, 4) == 0 and (@rem(year, 100) != 0 or @rem(year, 400) == 0);
}

fn validDateTime(year: i64, month: i64, day: i64, hour: i64, minute: i64, second: i64) bool {
    if (year < 1 or year > 9999 or month < 1 or month > 12) return false;
    if (hour < 0 or hour > 23 or minute < 0 or minute > 59 or second < 0 or second > 59) return false;
    const lengths = [_]i64{ 31, if (leapYear(year)) 29 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
    return day >= 1 and day <= lengths[@intCast(month - 1)];
}

fn splitTime(text_input: []const u8, parts: *[3]?[]const u8) ?usize {
    const text = stripTrailingComma(text_input);
    const colon_count = std.mem.count(u8, text, ":");
    const separator: u8 = if (colon_count > 0) ':' else if (std.mem.indexOfScalar(u8, text, '.') != null) '.' else return null;
    var count: usize = 0;
    var rest = text;
    while (true) {
        if (count >= 3) return null;
        if (std.mem.indexOfScalar(u8, rest, separator)) |index| {
            parts[count] = rest[0..index];
            count += 1;
            rest = rest[index + 1 ..];
        } else {
            parts[count] = rest;
            count += 1;
            break;
        }
    }
    return if (count == 2 or count == 3) count else null;
}

/// `email.utils.parsedate_to_datetime` as lm15 uses it for Retry-After,
/// including RFC 850/asctime forms, then converts to a nonnegative delta.
fn parseHttpDateSeconds(text_input: []const u8, now_unix: i64) ?f64 {
    var raw: [6]?[]const u8 = @splat(null);
    const token_count = splitAsciiWhitespace(std.mem.trim(u8, text_input, " \t\r\n"), &raw);
    if (token_count == 0) return null;
    var parts: [6][]const u8 = undefined;
    var count: usize = 0;
    // Keep one extra token for a leading weekday: Python removes that token
    // before truncating the remaining date fields to five.
    const relevant_count = @min(token_count, raw.len);
    for (raw[0..relevant_count]) |item| {
        if (item) |token| {
            parts[count] = token;
            count += 1;
        }
    }

    // Python `_parsedate_tz`: discard an initial weekday token or the portion
    // before a comma embedded in the first token.
    if (count > 0 and ((parts[0].len != 0 and parts[0][parts[0].len - 1] == ',') or isDayName(parts[0]))) {
        std.mem.copyForwards([]const u8, parts[0 .. count - 1], parts[1..count]);
        count -= 1;
    } else if (count > 0) {
        if (std.mem.lastIndexOfScalar(u8, parts[0], ',')) |comma| parts[0] = parts[0][comma + 1 ..];
    }

    // RFC 850: `06-Nov-94 08:49:37 GMT`.
    if (count == 3) {
        var date_parts = std.mem.splitScalar(u8, parts[0], '-');
        const first = date_parts.next();
        const second = date_parts.next();
        const third = date_parts.next();
        if (first != null and second != null and third != null and date_parts.next() == null) {
            const zone = parts[2];
            const clock = parts[1];
            parts[0] = first.?;
            parts[1] = second.?;
            parts[2] = third.?;
            parts[3] = clock;
            parts[4] = zone;
            count = 5;
        }
    }

    if (count == 4) {
        const clock_zone = parts[3];
        var split: ?usize = null;
        if (std.mem.indexOfScalar(u8, clock_zone, '+')) |index| {
            if (index > 0) split = index;
        }
        if (split == null) {
            if (std.mem.indexOfScalar(u8, clock_zone, '-')) |index| {
                if (index > 0) split = index;
            }
        }
        if (split) |index| {
            parts[4] = clock_zone[index..];
            parts[3] = clock_zone[0..index];
        } else {
            parts[4] = "";
        }
        count = 5;
    }
    if (count < 5) return null;
    count = 5;

    var day_text = parts[0];
    var month_text = parts[1];
    var year_text = parts[2];
    var time_text = parts[3];
    var zone_text = parts[4];
    const month = fullMonthNumber(month_text) orelse blk: {
        const swapped = month_text;
        month_text = day_text;
        day_text = swapped;
        break :blk fullMonthNumber(month_text) orelse return null;
    };
    day_text = stripTrailingComma(day_text);
    if (std.mem.indexOfScalar(u8, year_text, ':')) |_| {
        const swapped = year_text;
        year_text = time_text;
        time_text = swapped;
    }
    year_text = stripTrailingComma(year_text);
    if (year_text.len == 0) return null;
    if (!std.ascii.isDigit(year_text[0])) {
        const swapped = year_text;
        year_text = zone_text;
        zone_text = swapped;
    }
    time_text = stripTrailingComma(time_text);

    var time_parts: [3]?[]const u8 = @splat(null);
    const time_count = splitTime(time_text, &time_parts) orelse return null;
    const hour = parsePythonInt(time_parts[0].?) orelse return null;
    const minute = parsePythonInt(time_parts[1].?) orelse return null;
    const second = if (time_count == 3) parsePythonInt(time_parts[2].?) orelse return null else 0;
    var year = parsePythonInt(year_text) orelse return null;
    const day = parsePythonInt(day_text) orelse return null;
    if (year < 100) year += if (year > 68) 1900 else 2000;
    if (!validDateTime(year, month, day, hour, minute, second)) return null;

    var zone_lower: [8]u8 = undefined;
    const zone_name = if (zone_text.len <= zone_lower.len) blk: {
        for (zone_text, 0..) |byte, i| zone_lower[i] = std.ascii.toUpper(byte);
        break :blk zone_lower[0..zone_text.len];
    } else "";
    const Zone = struct { name: []const u8, minutes: i64 };
    const zones = [_]Zone{
        .{ .name = "UT", .minutes = 0 },     .{ .name = "UTC", .minutes = 0 },    .{ .name = "GMT", .minutes = 0 },    .{ .name = "Z", .minutes = 0 },
        .{ .name = "AST", .minutes = -400 }, .{ .name = "ADT", .minutes = -300 }, .{ .name = "EST", .minutes = -500 }, .{ .name = "EDT", .minutes = -400 },
        .{ .name = "CST", .minutes = -600 }, .{ .name = "CDT", .minutes = -500 }, .{ .name = "MST", .minutes = -700 }, .{ .name = "MDT", .minutes = -600 },
        .{ .name = "PST", .minutes = -800 }, .{ .name = "PDT", .minutes = -700 },
    };
    var offset_seconds: i64 = 0;
    var found = false;
    for (zones) |zone| {
        if (std.mem.eql(u8, zone_name, zone.name)) {
            // The table's values look like minutes only because Python's
            // numeric conversion below treats -400 as four hours. They are
            // really HHMM integers.
            const absolute = @abs(zone.minutes);
            const sign: i64 = if (zone.minutes < 0) -1 else 1;
            offset_seconds = sign * (@as(i64, @intCast(absolute / 100)) * 3600 + @as(i64, @intCast(absolute % 100)) * 60);
            found = true;
            break;
        }
    }
    if (!found) {
        if (parsePythonInt(zone_text)) |numeric| {
            if (numeric == std.math.minInt(i64)) return null;
            if (!(numeric == 0 and zone_text.len > 0 and zone_text[0] == '-')) {
                const absolute = @abs(numeric);
                const sign: i64 = if (numeric < 0) -1 else 1;
                offset_seconds = sign * (@as(i64, @intCast(absolute / 100)) * 3600 + @as(i64, @intCast(absolute % 100)) * 60);
                found = true;
            }
        }
    }
    // Invalid zones and -0000 become naive datetimes, which lm15 then treats
    // as UTC. `timezone()` itself rejects offsets of 24 hours or more.
    if (found and (offset_seconds <= -86_400 or offset_seconds >= 86_400)) return null;

    const days = daysFromCivil(year, @intCast(month), @intCast(day));
    const unix = days * 86_400 + hour * 3600 + minute * 60 + second - offset_seconds;
    return @max(0.0, @as(f64, @floatFromInt(unix - now_unix)));
}

pub fn parseRetryAfterSecondsAt(header: []const u8, now_unix: i64) ?f64 {
    const trimmed = std.mem.trim(u8, header, " \t\r\n\x0b\x0c");
    if (trimmed.len == 0) return null;
    if (parseNonnegativeSeconds(trimmed)) |seconds| return seconds;
    return parseHttpDateSeconds(trimmed, now_unix);
}

fn validMillisecondsFormat(text: []const u8) bool {
    var i: usize = 0;
    if (i < text.len and text[i] == '+') i += 1;
    var integer_digits: usize = 0;
    while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) integer_digits += 1;
    var fraction_digits: usize = 0;
    if (i < text.len and text[i] == '.') {
        i += 1;
        while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) fraction_digits += 1;
    }
    if (integer_digits == 0 and fraction_digits == 0) return false;
    if (integer_digits == 0 and text[0] != '.' and !(text.len > 1 and text[0] == '+' and text[1] == '.')) return false;
    if (i < text.len and (text[i] == 'e' or text[i] == 'E')) {
        i += 1;
        if (i < text.len and (text[i] == '+' or text[i] == '-')) i += 1;
        var exponent_digits: usize = 0;
        while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) exponent_digits += 1;
        if (exponent_digits == 0) return false;
    }
    return i == text.len;
}

pub fn parseRetryAfterMilliseconds(header: []const u8) ?f64 {
    // Python applies the 256-character cap to the raw value before strip().
    if (header.len > 256) return null;
    const trimmed = std.mem.trim(u8, header, " \t\r\n\x0b\x0c");
    if (trimmed.len == 0 or !validMillisecondsFormat(trimmed)) return null;
    const milliseconds = parseNonnegativeSeconds(trimmed) orelse return null;
    return milliseconds / 1000.0;
}

// Python json accepts nonfinite literals. Zig JSON does not, so encode them
// as a truthy non-string number; classification only depends on type/truthiness
// because "nan"/"inf" are not recognized provider codes.
fn pythonJsonCopy(allocator: Allocator, body: []const u8) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, body.len + 8);
    var in_string = false;
    var escaped = false;
    var i: usize = 0;
    while (i < body.len) {
        const byte = body[i];
        if (in_string) {
            try out.append(allocator, byte);
            if (escaped) {
                escaped = false;
            } else if (byte == '\\') {
                escaped = true;
            } else if (byte == '"') {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if (byte == '"') {
            in_string = true;
            try out.append(allocator, byte);
            i += 1;
        } else if (std.mem.startsWith(u8, body[i..], "NaN")) {
            try out.appendSlice(allocator, "1");
            i += 3;
        } else if (std.mem.startsWith(u8, body[i..], "Infinity")) {
            try out.appendSlice(allocator, "1");
            i += 8;
        } else if (std.mem.startsWith(u8, body[i..], "-Infinity")) {
            try out.appendSlice(allocator, "1");
            i += 9;
        } else {
            try out.append(allocator, byte);
            i += 1;
        }
    }
    return out.toOwnedSlice(allocator);
}

/// Classify a provider HTTP error response. Allocation is bounded by the
/// already-bounded response body and released before returning. Matches DSPy
/// 3.5.0 `OpenAILM.normalize_error`, `AnthropicLM.normalize_error`,
/// `GeminiLM.normalize_error`, and `lm15.errors.map_http_error`, including
/// Python JSON's nonfinite literals and last duplicate-key behavior.
pub fn classifyProviderHttpError(backing_allocator: Allocator, provider: Provider, status: u16, body: []const u8) Allocator.Error!Kind {
    const fallback = mapHttpStatus(status);
    if (provider == .generic or body.len == 0) return fallback;

    var scratch: std.heap.ArenaAllocator = .init(backing_allocator);
    defer scratch.deinit();
    const allocator = scratch.allocator();
    const copy = try pythonJsonCopy(allocator, body);
    const parsed = std.json.parseFromSliceLeaky(Value, allocator, copy, .{
        .duplicate_field_behavior = .use_last,
    }) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else fallback;
    if (parsed != .object) return fallback;

    return switch (provider) {
        .generic => fallback,
        .openai => classifyOpenAI(allocator, status, parsed, fallback),
        .anthropic => classifyAnthropic(allocator, status, parsed, fallback),
        .gemini => classifyGemini(allocator, status, parsed, fallback),
    };
}

const MessageValue = struct {
    text: []const u8 = "",
    is_string: bool = true,
    truthy: bool = false,
};

fn pythonTruthy(v: Value) bool {
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .integer => |i| i != 0,
        .float => |f| f != 0, // Python bool(nan) is true; f != 0 is true for nan.
        .number_string => |text| blk: {
            const parsed = std.fmt.parseFloat(f64, text) catch break :blk text.len != 0;
            break :blk parsed != 0;
        },
        .string => |text| text.len != 0,
        .array => |items| items.items.len != 0,
        .object => |obj| obj.count() != 0,
        .custom => true, // JSON parsing never produces this; Python objects are truthy by default.
    };
}

fn providerMessage(scratch: Allocator, err_val: Value) MessageValue {
    if (err_val == .object) {
        const raw = err_val.object.get("message") orelse return .{};
        return if (raw == .string) .{ .text = raw.string, .truthy = raw.string.len != 0 } else .{ .is_string = false, .truthy = pythonTruthy(raw) };
    }
    if (err_val == .string) return .{ .text = err_val.string };
    if (err_val == .array) {
        var out: std.Io.Writer.Allocating = .init(scratch);
        pyjson.writeStr(&out.writer, err_val) catch return .{ .is_string = false };
        return .{ .text = out.written() };
    }
    // For a non-object `error` member Python uses str(err): scalar values
    // become text, while aggregate/object values keep Python object behavior.
    return switch (err_val) {
        .integer => |i| .{ .text = std.fmt.allocPrint(scratch, "{d}", .{i}) catch return .{ .is_string = false } },
        .float => |f| .{ .text = std.fmt.allocPrint(scratch, "{d}", .{f}) catch return .{ .is_string = false } },
        .number_string => |text| .{ .text = text },
        .bool => |b| .{ .text = if (b) "True" else "False" },
        .null => .{ .text = "None" },
        else => .{ .is_string = false },
    };
}

fn classifyOpenAI(scratch: Allocator, status: u16, data: Value, fallback: Kind) Kind {
    const err_val = data.object.get("error") orelse return fallback;
    const message = providerMessage(scratch, err_val);
    const code = if (err_val == .object) getCodeString(scratch, err_val, "code") catch return fallback else "";
    const err_type = if (err_val == .object) getCodeString(scratch, err_val, "type") catch return fallback else "";
    const provider_code: ?[]const u8 = if (code.len != 0) code else if (err_type.len != 0) err_type else null;

    // DSPy constructs the typed error inside the same broad try block.
    // Non-string messages make the guidance-applying Auth/ContextLength/
    // RateLimit constructors raise, but UnsupportedModelError and BillingError
    // do not append guidance. Consequently only model/billing refinements can
    // survive a non-string message; 404 message scans and pinned forms with
    // text tests raise before reaching them. A non-object scalar `error` is
    // already text here because Python used str(err).
    if (!message.is_string) {
        if (std.mem.eql(u8, code, "context_length_exceeded")) return fallback;
        if (isOpenAIModelErrorCode(code)) return .unsupported_model;
        if (status == 404) {
            // Python's join raises for truthy non-string values. Falsey ones
            // (None, {}, [], 0) are simply omitted, leaving code/type text.
            if (message.truthy) return fallback;
            if (isModelMessage("", code, err_type)) return .unsupported_model;
        }
        if (provider_code) |pc| {
            if (std.mem.eql(u8, pc, "1211")) return .unsupported_model;
            if (message.truthy and isPinnedModelNotFoundCodeWithTextTests(pc)) return fallback;
        }
        if (std.mem.eql(u8, code, "insufficient_quota") or std.mem.eql(u8, code, "1113") or
            std.mem.eql(u8, err_type, "insufficient_quota") or std.mem.eql(u8, err_type, "exceeded_current_quota_error")) return .billing;
        return fallback;
    }
    const msg = message.text;

    if (isPinnedAuthFailure(provider_code, msg, &.{})) return .auth;
    if (std.mem.eql(u8, code, "context_length_exceeded")) return .context_window_exceeded;
    if (isOpenAIModelErrorCode(code) or
        (status == 404 and isModelMessage(msg, code, err_type)) or
        isPinnedModelNotFound(provider_code, msg)) return .unsupported_model;
    if (std.mem.eql(u8, code, "insufficient_quota") or std.mem.eql(u8, code, "1113") or
        std.mem.eql(u8, err_type, "insufficient_quota") or std.mem.eql(u8, err_type, "exceeded_current_quota_error")) return .billing;
    if (std.mem.eql(u8, code, "invalid_api_key") or std.mem.eql(u8, err_type, "authentication_error")) return .auth;
    if (std.mem.eql(u8, code, "rate_limit_exceeded") or std.mem.eql(u8, err_type, "rate_limit_error")) return .rate_limit;
    return fallback;
}

fn classifyAnthropic(scratch: Allocator, status: u16, data: Value, fallback: Kind) Kind {
    _ = status;
    const inner = data.object.get("error");
    const err_val = if (inner != null and (inner.? == .object or inner.? == .string)) inner.? else data;
    if (err_val != .object and err_val != .string) return fallback;
    const message = providerMessage(scratch, err_val);
    if (!message.is_string) return fallback;
    const msg = message.text;
    const err_type = if (err_val == .object) blk: {
        const t = getCodeString(scratch, err_val, "type") catch return fallback;
        break :blk if (t.len != 0) t else getCodeString(scratch, err_val, "code") catch return fallback;
    } else "";
    const provider_code: ?[]const u8 = if (err_type.len != 0) err_type else null;

    if (isPinnedAuthFailure(provider_code, msg, &.{})) return .auth;
    if (isAnthropicContextLengthMessage(msg)) return .context_window_exceeded;
    if (std.mem.eql(u8, err_type, "DeploymentNotFound") or
        ((std.mem.eql(u8, err_type, "not_found_error") or std.mem.eql(u8, err_type, "resource_not_found_error")) and
            isModelMessage(msg, "", "")) or
        isPinnedModelNotFound(provider_code, msg))
    {
        return .unsupported_model;
    }
    if (anthropicErrorType(err_type)) |kind| return kind;
    return fallback;
}

fn classifyGemini(scratch: Allocator, status: u16, data: Value, fallback: Kind) Kind {
    _ = status;
    const err_val = data.object.get("error") orelse return fallback;
    if (err_val != .object) {
        const message = providerMessage(scratch, err_val);
        if (!message.is_string) return fallback;
        return if (isGeminiContextLengthMessage(message.text)) .context_window_exceeded else fallback;
    }
    const err_status = getCodeString(scratch, err_val, "status") catch return fallback;
    const provider_code: ?[]const u8 = if (err_status.len != 0) err_status else null;

    var reasons: std.ArrayList([]const u8) = .empty;
    if (err_val.object.get("details")) |details| {
        if (details == .array) {
            for (details.array.items) |item| {
                if (item != .object) continue;
                const ty = getString(item, "@type") orelse continue;
                if (!std.mem.endsWith(u8, ty, "google.rpc.ErrorInfo")) continue;
                const reason = getString(item, "reason") orelse continue;
                reasons.append(scratch, reason) catch return fallback;
            }
        }
    }

    const raw_message = err_val.object.get("message") orelse Value{ .string = "" };
    if (raw_message != .string) {
        // The Google ErrorInfo auth form has no message test, so it precedes
        // DSPy's non-string-message fallback. Other forms do not.
        if (isPinnedAuthFailure(provider_code, "", reasons.items)) return .auth;
        return fallback;
    }
    const msg = raw_message.string;

    if (isPinnedAuthFailure(provider_code, msg, reasons.items)) return .auth;
    if (isGeminiContextLengthMessage(msg)) return .context_window_exceeded;
    if (std.mem.eql(u8, err_status, "NOT_FOUND") and isModelMessage(msg, "", "")) return .unsupported_model;
    if (geminiErrorStatus(err_status)) |kind| return kind;
    return fallback;
}

fn anthropicErrorType(err_type: []const u8) ?Kind {
    if (std.mem.eql(u8, err_type, "authentication_error") or
        std.mem.eql(u8, err_type, "permission_error") or
        std.mem.eql(u8, err_type, "invalid_authentication_error")) return .auth;
    if (std.mem.eql(u8, err_type, "billing_error")) return .billing;
    if (std.mem.eql(u8, err_type, "rate_limit_error")) return .rate_limit;
    if (std.mem.eql(u8, err_type, "request_too_large") or
        std.mem.eql(u8, err_type, "not_found_error") or
        std.mem.eql(u8, err_type, "resource_not_found_error") or
        std.mem.eql(u8, err_type, "invalid_request_error")) return .invalid_request;
    if (std.mem.eql(u8, err_type, "DeploymentNotFound")) return .unsupported_model;
    if (std.mem.eql(u8, err_type, "api_error") or std.mem.eql(u8, err_type, "overloaded_error")) return .server;
    if (std.mem.eql(u8, err_type, "timeout_error")) return .timeout;
    return null;
}

fn geminiErrorStatus(err_status: []const u8) ?Kind {
    if (std.mem.eql(u8, err_status, "INVALID_ARGUMENT") or std.mem.eql(u8, err_status, "NOT_FOUND")) return .invalid_request;
    if (std.mem.eql(u8, err_status, "FAILED_PRECONDITION")) return .billing;
    if (std.mem.eql(u8, err_status, "PERMISSION_DENIED") or std.mem.eql(u8, err_status, "UNAUTHENTICATED")) return .auth;
    if (std.mem.eql(u8, err_status, "RESOURCE_EXHAUSTED")) return .rate_limit;
    if (std.mem.eql(u8, err_status, "INTERNAL") or std.mem.eql(u8, err_status, "UNAVAILABLE")) return .server;
    if (std.mem.eql(u8, err_status, "DEADLINE_EXCEEDED")) return .timeout;
    return null;
}

fn isOpenAIModelErrorCode(code: []const u8) bool {
    return std.mem.eql(u8, code, "model_not_found") or
        std.mem.eql(u8, code, "model_not_available") or
        std.mem.eql(u8, code, "unsupported_model") or
        std.mem.eql(u8, code, "DeploymentNotFound");
}

fn loweredAsciiAt(text: []const u8, start: usize) u8 {
    if (start >= text.len) return 0;
    const width = std.unicode.utf8ByteSequenceLength(text[start]) catch return text[start];
    if (width == 1) return std.ascii.toLower(text[start]);
    if (start + width > text.len) return 0;
    const cp = std.unicode.utf8Decode(text[start..][0..width]) catch return 0;
    // Python str.lower maps U+212A KELVIN SIGN to ASCII "k"; the needles here
    // are ASCII, so other non-ASCII codepoints can never match them.
    if (cp == 0x212a) return 'k';
    return 0;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i < haystack.len) : (i += 1) {
        var j: usize = 0;
        var at = i;
        while (j < needle.len and at < haystack.len) {
            const actual = loweredAsciiAt(haystack, at);
            if (actual != needle[j]) break;
            const width = std.unicode.utf8ByteSequenceLength(haystack[at]) catch 1;
            at += @max(@as(usize, 1), width);
            j += 1;
        }
        if (j == needle.len) return true;
    }
    return false;
}

fn isModelMessage(message: []const u8, code: []const u8, err_type: []const u8) bool {
    const has_model = containsIgnoreCase(message, "model") or
        containsIgnoreCase(code, "model") or
        containsIgnoreCase(err_type, "model");
    if (!has_model) return false;
    const markers = [_][]const u8{
        "not found",
        "does not exist",
        "not exist",
        "not supported",
        "unsupported",
        "not available",
        "unknown",
    };
    for (markers) |m| {
        if (containsIgnoreCase(message, m) or containsIgnoreCase(code, m) or containsIgnoreCase(err_type, m)) {
            return true;
        }
    }
    return false;
}

fn isAnthropicContextLengthMessage(msg: []const u8) bool {
    return containsIgnoreCase(msg, "prompt is too long") or
        containsIgnoreCase(msg, "too many tokens") or
        containsIgnoreCase(msg, "context window") or
        containsIgnoreCase(msg, "context length") or
        (containsIgnoreCase(msg, "token") and (containsIgnoreCase(msg, "limit") or containsIgnoreCase(msg, "exceed")));
}

fn isGeminiContextLengthMessage(msg: []const u8) bool {
    return (containsIgnoreCase(msg, "token") and (containsIgnoreCase(msg, "limit") or containsIgnoreCase(msg, "exceed"))) or
        containsIgnoreCase(msg, "too long") or
        containsIgnoreCase(msg, "context is too long") or
        containsIgnoreCase(msg, "context length");
}

fn getString(obj: Value, key: []const u8) ?[]const u8 {
    if (obj != .object) return null;
    const v = obj.object.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn getCodeString(scratch: Allocator, obj: Value, key: []const u8) Allocator.Error![]const u8 {
    if (obj != .object) return "";
    const v = obj.object.get(key) orelse return "";
    // Python providers use str(err.get(key) or ""). Preserve that truthiness
    // and scalar spelling; aggregate values cannot affect the pinned provider
    // codes and remain empty here.
    return switch (v) {
        .string => |s| s,
        .integer => |i| if (i == 0) "" else try std.fmt.allocPrint(scratch, "{d}", .{i}),
        .bool => |b| if (b) "True" else "",
        .null => "",
        .float => |f| blk: {
            if (!std.math.isFinite(f) or f == 0) break :blk "";
            break :blk try std.fmt.allocPrint(scratch, "{d}", .{f});
        },
        .number_string => |s| if (s.len == 0) "" else s,
        else => "",
    };
}

test "error taxonomy hierarchy, default codes, and retryability match DSPy 3.5.0" {
    const testing = std.testing;

    // Retryable set: exactly LMRateLimit, LMTimeout, LMServer, LMTransport, LMLockTimeout
    try testing.expect(isRetryableLmError(error.LMRateLimit));
    try testing.expect(isRetryableLmError(error.LMTimeout));
    try testing.expect(isRetryableLmError(error.LMServer));
    try testing.expect(isRetryableLmError(error.LMTransport));
    try testing.expect(isRetryableLmError(error.LMLockTimeout));
    try testing.expect(isRetryableLmError(error.RetryableLMFailure));

    // Non-retryable set
    try testing.expect(!isRetryableLmError(error.LMAuth));
    try testing.expect(!isRetryableLmError(error.LMBilling));
    try testing.expect(!isRetryableLmError(error.LMInvalidRequest));
    try testing.expect(!isRetryableLmError(error.ContextWindowExceeded));
    try testing.expect(!isRetryableLmError(error.LMUnsupportedModel));
    try testing.expect(!isRetryableLmError(error.LMCollectionLimit));
    try testing.expect(!isRetryableLmError(error.LMConfiguration));
    try testing.expect(!isRetryableLmError(error.NoLM));
    try testing.expect(!isRetryableLmError(error.UnsupportedFeature));
    try testing.expect(!isRetryableLmError(error.LMProvider));
    try testing.expect(!isRetryableLmError(error.LMUnexpected));
    try testing.expect(!isRetryableLmError(error.LMStreamAssembly));
    try testing.expect(!isRetryableLmError(error.AdapterParse));
    try testing.expect(!isRetryableLmError(error.LMFailure));
    try testing.expect(!isRetryableLmError(error.OutOfMemory));

    // Roundtrip Kind <-> Zig error
    for (std.enums.values(Kind)) |k| {
        if (k != .dspy_error) {
            try testing.expectEqual(k, Kind.fromError(k.toError()).?);
        }
    }

    // Hierarchy checks
    try testing.expect(Kind.not_configured.isLMConfigurationError());
    try testing.expect(Kind.context_window_exceeded.isLMInvalidRequestError());
    try testing.expect(Kind.unsupported_model.isLMInvalidRequestError());
    try testing.expect(Kind.context_window_exceeded.isLMProviderError());
    try testing.expect(Kind.stream_assembly.isLMUnexpectedError());
    try testing.expect(!Kind.adapter_parse_error.isLMError());
    try testing.expect(!Kind.transport.isLMProviderError());
    try testing.expect(!Kind.lock_timeout.isLMProviderError());

    // Default codes
    try testing.expectEqualStrings("context_window_exceeded", Kind.context_window_exceeded.defaultCode().?);
    try testing.expectEqualStrings("adapter_parse_error", Kind.adapter_parse_error.defaultCode().?);
    try testing.expectEqual(@as(?[]const u8, null), Kind.dspy_error.defaultCode());
}

test "HTTP and provider error classification matches DSPy 3.5.0" {
    const testing = std.testing;
    try testing.expectEqual(Kind.auth, mapHttpStatus(401));
    try testing.expectEqual(Kind.auth, mapHttpStatus(403));
    try testing.expectEqual(Kind.billing, mapHttpStatus(402));
    try testing.expectEqual(Kind.timeout, mapHttpStatus(408));
    try testing.expectEqual(Kind.timeout, mapHttpStatus(504));
    try testing.expectEqual(Kind.rate_limit, mapHttpStatus(429));
    try testing.expectEqual(Kind.invalid_request, mapHttpStatus(400));
    try testing.expectEqual(Kind.server, mapHttpStatus(503));
    try testing.expectEqual(Kind.provider, mapHttpStatus(418));

    // OpenAI: billing overrides 429 rate-limit
    try testing.expectEqual(
        Kind.billing,
        try classifyProviderHttpError(std.testing.allocator, .openai, 429, "{\"error\":{\"code\":\"insufficient_quota\",\"message\":\"You exceeded your current quota\"}}"),
    );
    // OpenAI: unsupported model
    try testing.expectEqual(
        Kind.unsupported_model,
        try classifyProviderHttpError(std.testing.allocator, .openai, 404, "{\"error\":{\"code\":\"model_not_found\",\"message\":\"The model does not exist\"}}"),
    );
    // Anthropic: billing_error & overloaded_error
    try testing.expectEqual(
        Kind.billing,
        try classifyProviderHttpError(std.testing.allocator, .anthropic, 400, "{\"error\":{\"type\":\"billing_error\",\"message\":\"credit balance too low\"}}"),
    );
    try testing.expectEqual(
        Kind.server,
        try classifyProviderHttpError(std.testing.allocator, .anthropic, 529, "{\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}"),
    );
    // Gemini: MAP-18 API_KEY_INVALID on 400
    try testing.expectEqual(
        Kind.auth,
        try classifyProviderHttpError(
            std.testing.allocator,
            .gemini,
            400,
            "{\"error\":{\"status\":\"INVALID_ARGUMENT\",\"message\":\"API key not valid\",\"details\":[{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"API_KEY_INVALID\"}]}}",
        ),
    );
    // Retry-After parsing
    try testing.expectEqual(@as(?f64, 30.0), parseRetryAfterSecondsAt(" 30 ", 0));
    try testing.expectEqual(@as(?f64, 1.5), parseRetryAfterSecondsAt("1.5", 0));
    try testing.expectEqual(@as(?f64, null), parseRetryAfterSecondsAt("-1", 0));
    try testing.expectEqual(@as(?f64, null), parseRetryAfterSecondsAt("invalid", 0));
}

test "Retry-After parsing accepts numeric and HTTP-date hints and rejects invalid values" {
    const now: i64 = 1_445_412_480; // 2015-10-21 07:28:00 UTC
    try std.testing.expectEqual(@as(f64, 2.5), parseRetryAfterSecondsAt(" 2.5 ", now).?);
    try std.testing.expectEqual(@as(f64, 0), parseRetryAfterSecondsAt("Wed, 21 Oct 2015 07:28:00 GMT", now).?);
    try std.testing.expectEqual(@as(f64, 60), parseRetryAfterSecondsAt("21 Oct 2015 07:29:00 GMT", now).?);
    try std.testing.expectEqual(@as(f64, 3660), parseRetryAfterSecondsAt("Wed, 21 Oct 2015 09:29:00 +0100", now).?);
    try std.testing.expect(parseRetryAfterSecondsAt("-1", now) == null);
    try std.testing.expect(parseRetryAfterSecondsAt("NaN", now) == null);
    try std.testing.expect(parseRetryAfterSecondsAt("not a date", now) == null);
    try std.testing.expectEqual(@as(f64, 0.125), parseRetryAfterMilliseconds("125").?);
    try std.testing.expect(parseRetryAfterMilliseconds("-1") == null);
    var raw_ms: [257]u8 = undefined;
    @memset(&raw_ms, ' ');
    raw_ms[253..256].* = "125".*;
    try std.testing.expectEqual(@as(f64, 0.125), parseRetryAfterMilliseconds(raw_ms[0..256]).?);
    try std.testing.expect(parseRetryAfterMilliseconds(&raw_ms) == null);
}
