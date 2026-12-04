//! DSPy `BaseCallback` and `with_callbacks`.
//! Upstream: dspy/utils/callback.py and dspy/utils/callback_context.py
//! (DSPy 3.5.0).
//!
//! `Settings.handlers` is `dspy.configure(callbacks=[...])`: every handler
//! sees every call in registration order. Each call gets a fresh UUID4 hex
//! id; `Call.parent` is Source `ACTIVE_CALL_ID` at entry, and children see
//! this call as active, because `Context` is passed by value. Start handlers
//! run before the body, end handlers after it with exactly one of output or
//! failure. A handler error is logged with Source's warning text and never
//! replaces the wrapped result. Payloads are borrowed for the handler call.
const std = @import("std");
const assert = std.debug.assert;
const lm = @import("lm.zig");
const adapter_mod = @import("adapter.zig");
const status = @import("stream_status.zig");
const value = @import("value.zig");
const Value = @import("runtime_value.zig").Value;

const log = std.log.scoped(.dspy_callback);

pub const CallId = [32]u8;

pub const Kind = enum { module, lm, adapter_format, adapter_parse, tool };

pub const Call = struct {
    id: CallId,
    parent: ?CallId,
    kind: Kind,
    /// Source `instance.__class__.__name__`-style label, e.g. `Predict`.
    name: []const u8,
    /// `std.Io.Clock.real` at entry, nanoseconds since the Unix epoch.
    start_ns: i96,
};

/// A borrowed typed value that can render itself as JSON; scratch bounds
/// any conversion it needs.
pub const Json = struct {
    ptr: *const anyopaque,
    write_fn: *const fn (*const anyopaque, std.mem.Allocator, *std.json.Stringify) anyerror!void,

    pub fn write(self: Json, scratch: std.mem.Allocator, json: *std.json.Stringify) anyerror!void {
        return self.write_fn(self.ptr, scratch, json);
    }
};

pub const ModuleStart = struct { instance: status.View, inputs: status.View, inputs_json: ?Json = null };
pub const ModuleOutput = struct { view: status.View, json: ?Json = null };
pub const LMStart = struct { instance: lm.LM, request: *const lm.Request };
pub const FormatStart = struct {
    signature: *const adapter_mod.View,
    demos: []const value.Record,
    inputs: *const value.Record,
};
pub const ParseStart = struct { signature: *const adapter_mod.View, completion: []const u8 };
pub const ToolStart = struct { name: []const u8, args: *const value.Record };

pub fn Outcome(comptime T: type) type {
    return union(enum) { output: T, failure: anyerror };
}

pub const ModuleEnd = Outcome(ModuleOutput);
pub const LMEnd = Outcome([]const lm.Completion);
pub const FormatEnd = Outcome([]const adapter_mod.Message);
pub const ParseEnd = Outcome(*const value.Record);
pub const ToolEnd = Outcome(*const Value);

/// Native `BaseCallback`: a null hook is Source's no-op default method.
pub const BaseCallback = struct {
    ptr: *anyopaque,
    /// Shown in warnings for handler errors (Source prints the object).
    name: []const u8 = "callback",
    on_module_start: ?*const fn (*anyopaque, *const Call, ModuleStart) anyerror!void = null,
    on_module_end: ?*const fn (*anyopaque, *const Call, ModuleEnd) anyerror!void = null,
    on_lm_start: ?*const fn (*anyopaque, *const Call, LMStart) anyerror!void = null,
    on_lm_end: ?*const fn (*anyopaque, *const Call, LMEnd) anyerror!void = null,
    on_adapter_format_start: ?*const fn (*anyopaque, *const Call, FormatStart) anyerror!void = null,
    on_adapter_format_end: ?*const fn (*anyopaque, *const Call, FormatEnd) anyerror!void = null,
    on_adapter_parse_start: ?*const fn (*anyopaque, *const Call, ParseStart) anyerror!void = null,
    on_adapter_parse_end: ?*const fn (*anyopaque, *const Call, ParseEnd) anyerror!void = null,
    on_tool_start: ?*const fn (*anyopaque, *const Call, ToolStart) anyerror!void = null,
    on_tool_end: ?*const fn (*anyopaque, *const Call, ToolEnd) anyerror!void = null,
};

/// `dspy.configure(callbacks=...)`. Borrowed by every Context that uses it;
/// handlers must be safe for the threads that run those contexts.
pub const Settings = struct {
    handlers: []const BaseCallback,
    io: std.Io,
};

pub fn StartOf(comptime kind: Kind) type {
    return switch (kind) {
        .module => ModuleStart,
        .lm => LMStart,
        .adapter_format => FormatStart,
        .adapter_parse => ParseStart,
        .tool => ToolStart,
    };
}

pub fn EndOf(comptime kind: Kind) type {
    return switch (kind) {
        .module => ModuleEnd,
        .lm => LMEnd,
        .adapter_format => FormatEnd,
        .adapter_parse => ParseEnd,
        .tool => ToolEnd,
    };
}

fn startHook(comptime kind: Kind) []const u8 {
    return "on_" ++ @tagName(kind) ++ "_start";
}

fn endHook(comptime kind: Kind) []const u8 {
    return "on_" ++ @tagName(kind) ++ "_end";
}

/// Source `_wrap_callback` function names used in end-handler warnings.
fn sourceFunction(comptime kind: Kind) []const u8 {
    return switch (kind) {
        .module, .lm, .tool => "__call__",
        .adapter_format => "format",
        .adapter_parse => "parse",
    };
}

/// One active wrapped call.
pub const Frame = struct {
    call: Call,
};

/// Source `__class__.__name__`: a module's `dspy_class_name` when its Zig
/// type name differs, else the unqualified declaration name.
pub fn shortName(comptime T: type) []const u8 {
    if (@typeInfo(T) == .@"struct" and @hasDecl(T, "dspy_class_name")) return T.dspy_class_name;
    const full = @typeName(T);
    const generic = std.mem.indexOfScalar(u8, full, '(') orelse full.len;
    const dot = std.mem.lastIndexOfScalar(u8, full[0..generic], '.') orelse return full[0..generic];
    return full[dot + 1 .. generic];
}

/// Runs every start hook. Null without handlers, so the uninstrumented path
/// costs one branch. Entropy failure skips instrumentation for the call with a
/// warning rather than failing the program.
pub fn begin(
    settings: ?*const Settings,
    parent: ?CallId,
    comptime kind: Kind,
    name: []const u8,
    payload: StartOf(kind),
) ?Frame {
    const configured = settings orelse return null;
    if (configured.handlers.len == 0) return null;
    var bytes: [16]u8 = undefined;
    configured.io.randomSecure(&bytes) catch {
        log.warn("Callback call id entropy unavailable; skipping callbacks for {s}", .{name});
        return null;
    };
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const frame: Frame = .{ .call = .{
        .id = std.fmt.bytesToHex(bytes, .lower),
        .parent = parent,
        .kind = kind,
        .name = name,
        .start_ns = std.Io.Clock.real.now(configured.io).nanoseconds,
    } };
    for (configured.handlers) |handler| {
        const hook = @field(handler, startHook(kind)) orelse continue;
        hook(handler.ptr, &frame.call, payload) catch |err| {
            log.warn("Error when calling callback {s}: {s}", .{ handler.name, @errorName(err) });
        };
    }
    return frame;
}

/// Runs every end hook with exactly one of output or failure.
pub fn end(settings: ?*const Settings, frame: ?Frame, comptime kind: Kind, outcome: EndOf(kind)) void {
    const open = frame orelse return;
    const configured = settings.?;
    assert(open.call.kind == kind);
    for (configured.handlers) |handler| {
        const hook = @field(handler, endHook(kind)) orelse continue;
        hook(handler.ptr, &open.call, outcome) catch |err| {
            log.warn("Error when applying callback {s}'s end handler on function {s}: {s}.", .{
                handler.name, sourceFunction(kind), @errorName(err),
            });
        };
    }
}

/// The id a wrapped body's children see as `ACTIVE_CALL_ID`.
pub fn active(frame: ?Frame, parent: ?CallId) ?CallId {
    return if (frame) |f| f.call.id else parent;
}
