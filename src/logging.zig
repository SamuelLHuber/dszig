//! Native logging controls mirroring `dspy/utils/logging_utils.py`
//! (`enable_logging`, `disable_logging`, `DSPY_LOGGING_STREAM`) and explicit
//! `UnsupportedFeature` stubs for LiteLLM logging (DSZig has zero LiteLLM
//! dependency).
const std = @import("std");
const errors = @import("errors.zig");

var logging_enabled: std.atomic.Value(bool) = .init(true);

/// Native equivalent of `dspy.enable_logging()`.
/// Enables DSZig event logging output (reverses `disableLogging()`).
pub fn enableLogging() void {
    logging_enabled.store(true, .release);
}

/// Native equivalent of `dspy.disable_logging()`.
/// Silences DSZig event logging output through `Stream`.
pub fn disableLogging() void {
    logging_enabled.store(false, .release);
}

/// Returns whether DSZig event logging is currently enabled (default: `true`).
pub fn isLoggingEnabled() bool {
    return logging_enabled.load(.acquire);
}

/// Native equivalent of `dspy.enable_litellm_logging()`.
/// DSZig uses native zero-dependency HTTP clients instead of LiteLLM, so
/// LiteLLM logger configuration is explicitly unsupported.
pub fn enableLitellmLogging() errors.LMUnsupportedFeatureError!void {
    return error.UnsupportedFeature;
}

/// Native equivalent of `dspy.disable_litellm_logging()`.
pub fn disableLitellmLogging() errors.LMUnsupportedFeatureError!void {
    return error.UnsupportedFeature;
}

/// Native equivalent of `DSPyLoggingStream`: forwards writes to `target`
/// when logging is enabled and drops them when disabled.
pub const Stream = struct {
    target: *std.Io.Writer,

    pub fn writeAll(self: Stream, bytes: []const u8) std.Io.Writer.Error!void {
        if (!isLoggingEnabled()) return;
        try self.target.writeAll(bytes);
    }

    pub fn print(self: Stream, comptime fmt: []const u8, args: anytype) std.Io.Writer.Error!void {
        if (!isLoggingEnabled()) return;
        try self.target.print(fmt, args);
    }

    pub fn flush(self: Stream) std.Io.Writer.Error!void {
        if (!isLoggingEnabled()) return;
        try self.target.flush();
    }
};

test "enableLogging and disableLogging gate Stream output" {
    const testing = std.testing;
    defer enableLogging();

    enableLogging();
    try testing.expect(isLoggingEnabled());

    var buf: [128]u8 = undefined;
    var fixed: std.Io.Writer = .fixed(&buf);
    const stream: Stream = .{ .target = &fixed };

    try stream.writeAll("hello ");
    disableLogging();
    try testing.expect(!isLoggingEnabled());
    try stream.writeAll("silenced ");
    try stream.print("ignored {d}", .{42});
    enableLogging();
    try testing.expect(isLoggingEnabled());
    try stream.writeAll("world");

    try testing.expectEqualStrings("hello world", fixed.buffered());
}

test "enableLitellmLogging and disableLitellmLogging fail closed with UnsupportedFeature" {
    const testing = std.testing;
    try testing.expectError(error.UnsupportedFeature, enableLitellmLogging());
    try testing.expectError(error.UnsupportedFeature, disableLitellmLogging());
}
