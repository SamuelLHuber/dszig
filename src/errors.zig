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

/// Parse numeric delta-seconds from an HTTP `Retry-After` header.
pub fn parseRetryAfterSeconds(header: []const u8) ?f64 {
    const trimmed = std.mem.trim(u8, header, " \t\r\n");
    if (trimmed.len == 0) return null;
    const val = std.fmt.parseFloat(f64, trimmed) catch return null;
    if (!std.math.isFinite(val) or val < 0) return null;
    return val;
}

/// Classify a provider HTTP error response using a fixed stack buffer (zero heap
/// allocation). Matches DSPy 3.5.0 `OpenAILM.normalize_error`,
/// `AnthropicLM.normalize_error`, `GeminiLM.normalize_error`, and
/// `lm15.errors.map_http_error`.
pub fn classifyProviderHttpError(provider: Provider, status: u16, body: []const u8) Kind {
    const fallback = mapHttpStatus(status);
    if (provider == .generic or body.len == 0) return fallback;

    var scratch_buf: [64 * 1024]u8 = undefined;
    var scratch: std.heap.FixedBufferAllocator = .init(&scratch_buf);
    const parsed = std.json.parseFromSliceLeaky(Value, scratch.allocator(), body, .{}) catch return fallback;
    if (parsed != .object) return fallback;

    return switch (provider) {
        .generic => fallback,
        .openai => classifyOpenAI(status, parsed, fallback),
        .anthropic => classifyAnthropic(status, parsed, fallback),
        .gemini => classifyGemini(scratch.allocator(), status, parsed, fallback),
    };
}

fn classifyOpenAI(status: u16, data: Value, fallback: Kind) Kind {
    const err_val = data.object.get("error") orelse return fallback;
    const msg = if (err_val == .object) getString(err_val, "message") orelse "" else if (err_val == .string) err_val.string else "";
    const code = if (err_val == .object) getCodeString(err_val, "code") else "";
    const err_type = if (err_val == .object) getCodeString(err_val, "type") else "";
    const provider_code: ?[]const u8 = if (code.len != 0) code else if (err_type.len != 0) err_type else null;

    if (isPinnedAuthFailure(provider_code, msg, &.{})) return .auth;
    if (std.mem.eql(u8, code, "context_length_exceeded")) return .context_window_exceeded;
    if (isOpenAIModelErrorCode(code) or
        (status == 404 and isModelMessage(msg, code, err_type)) or
        isPinnedModelNotFound(provider_code, msg))
    {
        return .unsupported_model;
    }
    if (std.mem.eql(u8, code, "insufficient_quota") or
        std.mem.eql(u8, code, "1113") or
        std.mem.eql(u8, err_type, "insufficient_quota") or
        std.mem.eql(u8, err_type, "exceeded_current_quota_error"))
    {
        return .billing;
    }
    if (std.mem.eql(u8, code, "invalid_api_key") or std.mem.eql(u8, err_type, "authentication_error")) {
        return .auth;
    }
    if (std.mem.eql(u8, code, "rate_limit_exceeded") or std.mem.eql(u8, err_type, "rate_limit_error")) {
        return .rate_limit;
    }
    return fallback;
}

fn classifyAnthropic(status: u16, data: Value, fallback: Kind) Kind {
    _ = status;
    const inner = data.object.get("error");
    const err_val = if (inner != null and (inner.? == .object or inner.? == .string)) inner.? else data;
    const msg = if (err_val == .object) getString(err_val, "message") orelse "" else if (err_val == .string) err_val.string else "";
    const err_type = if (err_val == .object) blk: {
        const t = getCodeString(err_val, "type");
        break :blk if (t.len != 0) t else getCodeString(err_val, "code");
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

fn classifyGemini(scratch: std.mem.Allocator, status: u16, data: Value, fallback: Kind) Kind {
    _ = status;
    const err_val = data.object.get("error") orelse return fallback;
    if (err_val != .object) {
        const msg = switch (err_val) {
            .string => |s| s,
            .array => blk: {
                var out: std.Io.Writer.Allocating = .init(scratch);
                pyjson.writeStr(&out.writer, err_val) catch return fallback;
                break :blk out.written();
            },
            else => return fallback,
        };
        return if (isGeminiContextLengthMessage(msg)) .context_window_exceeded else fallback;
    }
    const err_status = getCodeString(err_val, "status");
    const provider_code: ?[]const u8 = if (err_status.len != 0) err_status else null;

    var reasons_buf: [16][]const u8 = undefined;
    var reasons_len: usize = 0;
    if (err_val.object.get("details")) |details| {
        if (details == .array) {
            for (details.array.items) |item| {
                if (item != .object) continue;
                const ty = getString(item, "@type") orelse continue;
                if (!std.mem.endsWith(u8, ty, "google.rpc.ErrorInfo")) continue;
                const reason = getString(item, "reason") orelse continue;
                if (reasons_len < reasons_buf.len) {
                    reasons_buf[reasons_len] = reason;
                    reasons_len += 1;
                }
            }
        }
    }

    const msg_val = err_val.object.get("message") orelse Value{ .string = "" };
    if (msg_val != .string) {
        // Check pinned auth failure even before message check only if message is string;
        // in DSPy, `err.get("message", "")` is non-string -> `.lower()` raises AttributeError
        // -> falls back to map_http_error, UNLESS MAP-18 matched first.
        if (isPinnedAuthFailure(provider_code, "", reasons_buf[0..reasons_len])) return .auth;
        return fallback;
    }
    const msg = msg_val.string;

    if (isPinnedAuthFailure(provider_code, msg, reasons_buf[0..reasons_len])) return .auth;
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

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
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

fn getCodeString(obj: Value, key: []const u8) []const u8 {
    if (obj != .object) return "";
    const v = obj.object.get(key) orelse return "";
    return switch (v) {
        .string => |s| s,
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
        classifyProviderHttpError(.openai, 429, "{\"error\":{\"code\":\"insufficient_quota\",\"message\":\"You exceeded your current quota\"}}"),
    );
    // OpenAI: unsupported model
    try testing.expectEqual(
        Kind.unsupported_model,
        classifyProviderHttpError(.openai, 404, "{\"error\":{\"code\":\"model_not_found\",\"message\":\"The model does not exist\"}}"),
    );
    // Anthropic: billing_error & overloaded_error
    try testing.expectEqual(
        Kind.billing,
        classifyProviderHttpError(.anthropic, 400, "{\"error\":{\"type\":\"billing_error\",\"message\":\"credit balance too low\"}}"),
    );
    try testing.expectEqual(
        Kind.server,
        classifyProviderHttpError(.anthropic, 529, "{\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}"),
    );
    // Gemini: MAP-18 API_KEY_INVALID on 400
    try testing.expectEqual(
        Kind.auth,
        classifyProviderHttpError(
            .gemini,
            400,
            "{\"error\":{\"status\":\"INVALID_ARGUMENT\",\"message\":\"API key not valid\",\"details\":[{\"@type\":\"type.googleapis.com/google.rpc.ErrorInfo\",\"reason\":\"API_KEY_INVALID\"}]}}",
        ),
    );
    // Retry-After parsing
    try testing.expectEqual(@as(?f64, 30.0), parseRetryAfterSeconds(" 30 "));
    try testing.expectEqual(@as(?f64, 1.5), parseRetryAfterSeconds("1.5"));
    try testing.expectEqual(@as(?f64, null), parseRetryAfterSeconds("-1"));
    try testing.expectEqual(@as(?f64, null), parseRetryAfterSeconds("invalid"));
}
