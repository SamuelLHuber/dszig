//! Shared standard-library HTTP transport for generation and retrieval.
//!
//! Upstream (DSPy 3.5.0): dspy/clients/lm.py, dspy/utils/exceptions.py
const std = @import("std");
const Allocator = std.mem.Allocator;
const TimedIo = @import("timed_io.zig");
const unicode = @import("unicode.zig");
const errors = @import("errors.zig");

/// Request-arena-owned headers are refreshed before each retry attempt.
pub const HeaderProvider = struct {
    context: *anyopaque,
    prepare: *const fn (*anyopaque, Allocator, []const std.http.Header) anyerror![]const std.http.Header,
};

/// Payload preparation follows credential refresh on every attempt. The
/// context and returned bytes must survive until that attempt completes.
/// A provider with stream/write never materializes the body: content_length
/// measures one serialization and write repeats the same serialization into
/// the transport. Retries therefore re-stream from the provider's source.
pub const BodyProvider = struct {
    context: *anyopaque,
    prepare: *const fn (*anyopaque, Allocator) anyerror![]const u8,
    content_length: ?*const fn (*anyopaque) anyerror!usize = null,
    write: ?*const fn (*anyopaque, *std.Io.Writer) anyerror!void = null,
};

/// A successful response can be consumed incrementally without retaining its
/// wire body. Returning early closes the unread connection during request
/// cleanup. The consumer must enforce the supplied decompressed byte limit.
pub const ResponseConsumer = struct {
    context: *anyopaque,
    consume: *const fn (*anyopaque, Allocator, *std.Io.Reader, usize) anyerror!void,
    /// Called for the accepted response before reading its body. Copy any
    /// header bytes that must survive into body consumption.
    on_head: ?*const fn (*anyopaque, Allocator, *const std.http.Client.Response.Head) Allocator.Error!void = null,
    failure: ?anyerror = null,
};

pub const Response = struct {
    status: std.http.Status,
    /// Owned by the underlying HTTP client's allocator.
    body: []u8,
    /// First nonempty `x-typesafe-request-id` response header, owned by the
    /// request arena; null when the server sent none.
    request_id: ?[]const u8 = null,
    /// Request-arena-owned Content-Type, populated only when requested.
    content_type: ?[]const u8 = null,
    /// Numeric HTTP Retry-After delta seconds when the response supplied one.
    retry_after: ?f64 = null,
};

pub const FailureDecision = union(enum) {
    retry,
    retry_with: anyerror,
    terminal: anyerror,
};

pub const Request = struct {
    url: []const u8,
    method: std.http.Method = .GET,
    body: ?[]const u8 = null,
    body_provider: ?BodyProvider = null,
    response_consumer: ?*ResponseConsumer = null,
    /// Classifies a rejected status after the bounded body has been read.
    /// Null leaves the decision to the default transport retry policy.
    classify_failure: ?*const fn (Allocator, std.http.Status, []const u8) ?FailureDecision = null,
    capture_content_type: bool = false,
    content_type: ?[]const u8 = null,
    authorization: ?[]const u8 = null,
    headers: []const std.http.Header = &.{},

    /// Both discarded preparation and actual attempts observe credentials
    /// before serialization, without opening a connection.
    pub fn prepare(self: *const Request, arena: Allocator, headers: ?HeaderProvider) anyerror!Request {
        var prepared = self.*;
        if (headers) |provider|
            prepared.headers = try provider.prepare(provider.context, arena, self.headers);
        if (self.body_provider) |provider| {
            std.debug.assert((provider.content_length == null) == (provider.write == null));
            prepared.body = if (provider.write == null)
                try provider.prepare(provider.context, arena)
            else
                null;
        }
        return prepared;
    }
};

/// Preserve configured TLS trust while keeping scoped I/O out of the caller's pool.
pub fn isolatedClient(client: *std.http.Client, io: std.Io) !std.http.Client {
    var isolated: std.http.Client = .{
        .allocator = client.allocator,
        .io = io,
        .tls_buffer_size = client.tls_buffer_size,
        .ssl_key_log = client.ssl_key_log,
        .read_buffer_size = client.read_buffer_size,
        .write_buffer_size = client.write_buffer_size,
        .http_proxy = client.http_proxy,
        .https_proxy = client.https_proxy,
    };
    errdefer isolated.deinit();
    if (std.http.Client.disable_tls) return isolated;
    try client.ca_bundle_lock.lockShared(client.io);
    defer client.ca_bundle_lock.unlockShared(client.io);
    isolated.now = client.now;
    if (client.now == null) return isolated;
    try isolated.ca_bundle.bytes.appendSlice(isolated.allocator, client.ca_bundle.bytes.items);
    try isolated.ca_bundle.map.ensureTotalCapacityContext(
        isolated.allocator,
        client.ca_bundle.map.count(),
        .{ .cb = &isolated.ca_bundle },
    );
    var entries = client.ca_bundle.map.iterator();
    while (entries.next()) |entry| {
        isolated.ca_bundle.map.putAssumeCapacityContext(
            entry.key_ptr.*,
            entry.value_ptr.*,
            .{ .cb = &isolated.ca_bundle },
        );
    }
    return isolated;
}

pub const Transport = struct {
    client: *std.http.Client,
    max_response_bytes: usize = 4 * 1024 * 1024,
    max_retries: u8 = 0,
    retry_base_ms: u32 = 1000,
    timeout_ns: ?u64 = null,
    connect_timeout_ns: ?u64 = null,
    header_provider: ?HeaderProvider = null,
    success: Success = .any,
    failure_error: anyerror = error.HttpFailure,
    response_limit_error: anyerror = error.ResponseTooLarge,
    max_redirects: u8 = 0,
    normalize_url: bool = false,

    pub const Success = enum {
        ok,
        below_400,
        any,

        fn accepts(policy: Success, status: std.http.Status) bool {
            return switch (policy) {
                .ok => status == .ok,
                .below_400 => @backingInt(status) < 400,
                .any => true,
            };
        }
    };

    const WireResponse = struct { response: Response, location: ?[]const u8 };

    fn retryDelayMilliseconds(attempt: u8, retry_after: ?f64, retry_base_ms: u32) i64 {
        // DSPy caps only its exponential fallback at 60 seconds. An explicit
        // provider `Retry-After` hint is authoritative even when longer.
        if (retry_after) |seconds| {
            const milliseconds = seconds * 1000.0;
            if (milliseconds >= @as(f64, @floatFromInt(std.math.maxInt(i64)))) return std.math.maxInt(i64);
            return @max(1, @as(i64, @intFromFloat(@ceil(milliseconds))));
        }
        const exponent = @as(u6, @intCast(@min(attempt, 6)));
        return @min(@as(i64, retry_base_ms) << exponent, 60_000);
    }

    pub fn send(self: *const Transport, arena: Allocator, input: Request) anyerror!Response {
        if (self.timeout_ns == null and self.connect_timeout_ns == null)
            return self.sendRetried(arena, input, null);
        var timed: TimedIo = .{
            .inner = self.client.io,
            .timeout_ns = self.timeout_ns,
            .connect_timeout_ns = self.connect_timeout_ns orelse self.timeout_ns,
        };
        // Connections retain their Io. The isolated client closes before this
        // stack adapter expires, without changing the caller's connection pool.
        var isolated = try isolatedClient(self.client, timed.io());
        defer isolated.deinit();
        var scoped = self.*;
        scoped.client = &isolated;
        return scoped.sendRetried(arena, input, &timed);
    }

    fn sendRetried(self: *const Transport, arena: Allocator, input: Request, timed: ?*TimedIo) anyerror!Response {
        var attempt: u8 = 0;
        while (true) : (attempt += 1) {
            const prepared = try input.prepare(arena, self.header_provider);
            if (timed) |timer| timer.resetFailure();
            var last_error = self.failure_error;
            const response: ?Response = self.fetch(arena, prepared) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.StreamTooLong => return self.response_limit_error,
                else => failed: {
                    const cause = if (timed) |timer| timer.failure() else null;
                    if (cause) |failure| {
                        if (failure == error.Canceled) return error.Canceled;
                    } else if (err == error.Canceled) return error.Canceled;
                    // Parsing has already consumed a successful response.
                    // It is not an opening failure and must not replay a POST.
                    if (err == error.ResponseConsumerFailed) {
                        const failure = input.response_consumer.?.failure.?;
                        return cause orelse if (failure == error.StreamTooLong)
                            self.response_limit_error
                        else
                            failure;
                    }
                    last_error = if (cause != null and cause.? == error.RequestTimedOut)
                        cause.?
                    else
                        self.failure_error;
                    break :failed null;
                },
            };
            var should_retry = true; // Transport failures reaching this point are retryable.
            var retry_after: ?f64 = null;
            if (response) |r| {
                if (self.success.accepts(r.status)) return r;
                retry_after = r.retry_after;
                defer self.client.allocator.free(r.body);
                should_retry = retryable(r.status);
                if (prepared.classify_failure) |classify| {
                    if (classify(self.client.allocator, r.status, r.body)) |decision| switch (decision) {
                        .retry => should_retry = true,
                        .retry_with => |err| {
                            should_retry = true;
                            last_error = err;
                        },
                        .terminal => |err| return err,
                    };
                }
            }
            if (!should_retry or attempt >= self.max_retries) return last_error;
            const delay_ms = retryDelayMilliseconds(attempt, retry_after, self.retry_base_ms);
            try std.Io.sleep(self.client.io, .fromMilliseconds(delay_ms), .awake);
        }
    }

    fn fetch(self: *const Transport, arena: Allocator, input: Request) !Response {
        var current = input;
        if (self.normalize_url) current.url = try requoteUri(arena, current.url);
        var redirects: u8 = 0;
        while (true) {
            const wire = try self.fetchOnce(arena, current);
            const location = wire.location orelse return wire.response;
            // The body has been consumed before opening another request.
            defer self.client.allocator.free(wire.response.body);
            if (redirects >= self.max_redirects) return error.TooManyHttpRedirects;
            const base = try std.Uri.parse(current.url);
            const target = if (self.normalize_url) try requoteUri(arena, location) else location;
            const auxiliary = try arena.alloc(u8, current.url.len + 2 * target.len + 1);
            @memcpy(auxiliary[0..target.len], target);
            var remaining = auxiliary;
            var resolved = try base.resolveInPlace(target.len, &remaining);
            if (resolved.fragment == null or componentBytes(resolved.fragment.?).len == 0)
                resolved.fragment = base.fragment;
            const remove_auth = stripAuth(base, resolved);
            const remove_body = wire.response.status != .temporary_redirect and
                wire.response.status != .permanent_redirect;
            current.headers = try redirectedHeaders(arena, current.headers, remove_auth, remove_body);
            if (remove_auth) current.authorization = null;
            if ((wire.response.status == .see_other or wire.response.status == .found) and current.method != .HEAD or
                wire.response.status == .moved_permanently and current.method == .POST)
                current.method = .GET;
            if (remove_body) {
                current.body = null;
                current.body_provider = null;
                current.content_type = null;
            }
            current.url = try std.fmt.allocPrint(arena, "{f}", .{resolved});
            redirects += 1;
        }
    }

    fn fetchOnce(self: *const Transport, arena: Allocator, input: Request) !WireResponse {
        var selected_headers: std.http.Client.Request.Headers = .{
            .content_type = if (input.content_type) |kind| .{ .override = kind } else .default,
            .authorization = if (input.authorization) |token| .{ .override = token } else .default,
        };
        for (input.headers) |header| {
            if (std.ascii.eqlIgnoreCase(header.name, "content-type")) {
                selected_headers.content_type = .omit;
            } else if (std.ascii.eqlIgnoreCase(header.name, "authorization")) {
                selected_headers.authorization = .omit;
            } else if (std.ascii.eqlIgnoreCase(header.name, "host")) {
                selected_headers.host = .omit;
            } else if (std.ascii.eqlIgnoreCase(header.name, "user-agent")) {
                selected_headers.user_agent = .omit;
            } else if (std.ascii.eqlIgnoreCase(header.name, "accept-encoding")) {
                selected_headers.accept_encoding = .omit;
            } else if (std.ascii.eqlIgnoreCase(header.name, "connection")) {
                selected_headers.connection = .omit;
            }
        }
        var request = try self.client.request(input.method, try std.Uri.parse(input.url), .{
            .redirect_behavior = .unhandled,
            .extra_headers = input.headers,
            .headers = selected_headers,
        });
        defer request.deinit();
        return self.transferRequest(arena, &request, &input) catch |err| {
            if (request.connection) |connection| {
                if (connection.stream_reader.err) |read_error| {
                    if (read_error == error.Canceled) return error.Canceled;
                }
                if (connection.stream_writer.err) |write_error| {
                    if (write_error == error.Canceled) return error.Canceled;
                }
            }
            return err;
        };
    }

    fn transferRequest(self: *const Transport, arena: Allocator, request: *std.http.Client.Request, input: *const Request) !WireResponse {
        if (input.body != null or input.body_provider != null or request.method.requestHasBody()) {
            if (input.body_provider) |provider| {
                if (provider.write) |write_body| {
                    const length = try provider.content_length.?(provider.context);
                    request.transfer_encoding = .{ .content_length = length };
                    var payload = try request.sendBodyUnflushed(&.{});
                    try write_body(provider.context, &payload.writer);
                    try payload.end();
                    try request.connection.?.flush();
                } else {
                    const bytes = input.body orelse "";
                    request.transfer_encoding = .{ .content_length = bytes.len };
                    var payload = try request.sendBodyUnflushed(&.{});
                    try payload.writer.writeAll(bytes);
                    try payload.end();
                    try request.connection.?.flush();
                }
            } else {
                const bytes = input.body orelse "";
                request.transfer_encoding = .{ .content_length = bytes.len };
                var payload = try request.sendBodyUnflushed(&.{});
                try payload.writer.writeAll(bytes);
                try payload.end();
                try request.connection.?.flush();
            }
        } else {
            try request.sendBodiless();
        }
        var response = try request.receiveHead(&.{});
        const status = response.head.status;
        // Head bytes are invalidated once the body is read, so copy now.
        var request_id: ?[]const u8 = null;
        // lm15 takes only the first occurrence of each advice header. Even an
        // invalid first `Retry-After` blocks later duplicates; fallback then
        // proceeds to the first millisecond header of each supported name.
        var retry_after_header: ?[]const u8 = null;
        var retry_after_ms_header: ?[]const u8 = null;
        var x_ms_retry_after_header: ?[]const u8 = null;
        const now_unix = @divTrunc(std.Io.Clock.real.now(self.client.io).nanoseconds, std.time.ns_per_s);
        var response_headers = response.head.iterateHeaders();
        while (response_headers.next()) |header| {
            if (std.ascii.eqlIgnoreCase(header.name, "x-typesafe-request-id")) {
                if (request_id == null and header.value.len != 0) request_id = try arena.dupe(u8, header.value);
            } else if (std.ascii.eqlIgnoreCase(header.name, "retry-after")) {
                if (retry_after_header == null) retry_after_header = header.value;
            } else if (std.ascii.eqlIgnoreCase(header.name, "retry-after-ms")) {
                if (retry_after_ms_header == null) retry_after_ms_header = header.value;
            } else if (std.ascii.eqlIgnoreCase(header.name, "x-ms-retry-after-ms")) {
                if (x_ms_retry_after_header == null) x_ms_retry_after_header = header.value;
            }
        }
        var retry_after: ?f64 = null;
        if (retry_after_header) |value| retry_after = errors.parseRetryAfterSecondsAt(value, @intCast(now_unix));
        if (retry_after == null) {
            if (retry_after_ms_header) |value| retry_after = errors.parseRetryAfterMilliseconds(value);
        }
        if (retry_after == null) {
            if (x_ms_retry_after_header) |value| retry_after = errors.parseRetryAfterMilliseconds(value);
        }
        const location = if (self.max_redirects > 0 and isRedirect(status))
            if (response.head.location) |text| if (text.len > 0) try arena.dupe(u8, text) else null else null
        else
            null;
        const content_type = if (input.capture_content_type and location == null)
            if (response.head.content_type) |text| try arena.dupe(u8, text) else null
        else
            null;
        const decompress_buffer: []u8 = switch (response.head.content_encoding) {
            .identity => &.{},
            .zstd => try self.client.allocator.alloc(u8, std.compress.zstd.default_window_len),
            .deflate, .gzip => try self.client.allocator.alloc(u8, std.compress.flate.max_window_len),
            .compress => return error.UnsupportedCompressionMethod,
        };
        defer self.client.allocator.free(decompress_buffer);
        var transfer_buffer: [64]u8 = undefined;
        var decompress: std.http.Decompress = undefined;
        if (location == null and self.success.accepts(status)) {
            if (input.response_consumer) |consumer| {
                consumer.failure = null;
                if (consumer.on_head) |on_head| try on_head(consumer.context, arena, &response.head);
                const reader = response.readerDecompressing(&transfer_buffer, &decompress, decompress_buffer);
                consumer.consume(consumer.context, arena, reader, self.max_response_bytes) catch |err| {
                    consumer.failure = err;
                    return error.ResponseConsumerFailed;
                };
                return .{
                    .response = .{
                        .status = status,
                        .body = &.{},
                        .request_id = request_id,
                        .content_type = content_type,
                        .retry_after = retry_after,
                    },
                    .location = null,
                };
            }
        }
        const reader = response.readerDecompressing(&transfer_buffer, &decompress, decompress_buffer);
        const body = if (response.head.content_encoding == .identity and response.head.content_length != null) body: {
            const length = response.head.content_length.?;
            if (length > self.max_response_bytes) return error.StreamTooLong;
            break :body try reader.readAllocAll(self.client.allocator, @intCast(length));
        } else try reader.allocRemaining(self.client.allocator, .limited(self.max_response_bytes));
        return .{
            .response = .{
                .status = status,
                .body = body,
                .request_id = request_id,
                .content_type = content_type,
                .retry_after = retry_after,
            },
            .location = location,
        };
    }
};

/// Requests-compatible URI quoting, including Unicode decimal percent pairs.
/// Unchanged input is borrowed; changed text belongs to `arena`.
pub fn requoteUri(arena: Allocator, input: []const u8) (Allocator.Error || error{InvalidUtf8})![]const u8 {
    if (!std.unicode.utf8ValidateSlice(input)) return error.InvalidUtf8;
    var allow_percent = true;
    for (input, 0..) |byte, i| {
        if (byte != '%') continue;
        const pair = percentPair(input[i + 1 ..]) orelse continue;
        if (alphaNumeric(pair.first) and alphaNumeric(pair.second) and
            (hexValue(pair.first) == null or hexValue(pair.second) == null))
        {
            allow_percent = false;
            break;
        }
    }

    var size: usize = 0;
    var changed = false;
    var i: usize = 0;
    while (i < input.len) {
        if (allow_percent and input[i] == '%') {
            if (unreservedEscape(input[i + 1 ..])) |decoded| {
                size += 1;
                i += 1 + decoded.bytes;
                changed = true;
                continue;
            }
        }
        const safe = safeUriByte(input[i], allow_percent);
        size += if (safe) @as(usize, 1) else 3;
        changed = changed or !safe;
        i += 1;
    }
    if (!changed) return input;
    const out = try arena.alloc(u8, size);
    const hex = "0123456789ABCDEF";
    i = 0;
    var written: usize = 0;
    while (i < input.len) {
        if (allow_percent and input[i] == '%') {
            if (unreservedEscape(input[i + 1 ..])) |decoded| {
                out[written] = decoded.byte;
                written += 1;
                i += 1 + decoded.bytes;
                continue;
            }
        }
        const byte = input[i];
        if (safeUriByte(byte, allow_percent)) {
            out[written] = byte;
            written += 1;
        } else {
            out[written..][0..3].* = .{ '%', hex[byte >> 4], hex[byte & 15] };
            written += 3;
        }
        i += 1;
    }
    return out;
}

const PercentPair = struct { first: u21, second: u21, bytes: usize };
fn percentPair(text: []const u8) ?PercentPair {
    var iterator = std.unicode.Utf8View.initUnchecked(text).iterator();
    const first = iterator.nextCodepoint() orelse return null;
    const second = iterator.nextCodepoint() orelse return null;
    return .{ .first = first, .second = second, .bytes = iterator.i };
}

const DecodedEscape = struct { byte: u8, bytes: usize };
fn unreservedEscape(text: []const u8) ?DecodedEscape {
    const pair = percentPair(text) orelse return null;
    const high = hexValue(pair.first) orelse return null;
    const low = hexValue(pair.second) orelse return null;
    const byte = high * 16 + low;
    if (!unreserved(byte)) return null;
    return .{ .byte = byte, .bytes = pair.bytes };
}

fn alphaNumeric(cp: u21) bool {
    return cp != '_' and unicode.isWord(cp);
}

fn hexValue(cp: u21) ?u8 {
    if (cp >= 'a' and cp <= 'f') return @intCast(cp - 'a' + 10);
    if (cp >= 'A' and cp <= 'F') return @intCast(cp - 'A' + 10);
    return unicode.decimalDigit(cp);
}

fn unreserved(byte: u8) bool {
    return std.ascii.isAlphanumeric(byte) or std.mem.indexOfScalar(u8, "-._~", byte) != null;
}

fn safeUriByte(byte: u8, allow_percent: bool) bool {
    return unreserved(byte) or (allow_percent and byte == '%') or
        std.mem.indexOfScalar(u8, "!#$&'()*+,/:;=?@[]", byte) != null;
}

fn isRedirect(status: std.http.Status) bool {
    return switch (status) {
        .moved_permanently, .found, .see_other, .temporary_redirect, .permanent_redirect => true,
        else => false,
    };
}

fn componentBytes(component: std.Uri.Component) []const u8 {
    return switch (component) {
        .raw, .percent_encoded => |text| text,
    };
}

/// Match requests' origin/port rules without carrying credentials to a new
/// host or a downgrade. The conventional HTTP-to-HTTPS upgrade keeps auth.
fn stripAuth(old: std.Uri, new: std.Uri) bool {
    const old_host = if (old.host) |host| componentBytes(host) else "";
    const new_host = if (new.host) |host| componentBytes(host) else "";
    if (!std.ascii.eqlIgnoreCase(old_host, new_host)) return true;
    const old_http = std.ascii.eqlIgnoreCase(old.scheme, "http");
    const new_https = std.ascii.eqlIgnoreCase(new.scheme, "https");
    if (old_http and (old.port == null or old.port == 80) and new_https and
        (new.port == null or new.port == 443)) return false;
    if (!std.ascii.eqlIgnoreCase(old.scheme, new.scheme)) return true;
    const default_port: ?u16 = if (old_http) 80 else if (new_https) 443 else null;
    if ((old.port == null or old.port == default_port) and
        (new.port == null or new.port == default_port)) return false;
    return old.port != new.port;
}

fn redirectedHeaders(arena: Allocator, headers: []const std.http.Header, remove_auth: bool, remove_body: bool) Allocator.Error![]const std.http.Header {
    var count: usize = 0;
    for (headers) |header| {
        if (!dropRedirectHeader(header.name, remove_auth, remove_body)) count += 1;
    }
    if (count == headers.len) return headers;
    const filtered = try arena.alloc(std.http.Header, count);
    var index: usize = 0;
    for (headers) |header| {
        if (dropRedirectHeader(header.name, remove_auth, remove_body)) continue;
        filtered[index] = header;
        index += 1;
    }
    return filtered;
}

fn dropRedirectHeader(name: []const u8, remove_auth: bool, remove_body: bool) bool {
    return std.ascii.eqlIgnoreCase(name, "cookie") or
        (remove_auth and std.ascii.eqlIgnoreCase(name, "authorization")) or
        (remove_body and (std.ascii.eqlIgnoreCase(name, "content-type") or
            std.ascii.eqlIgnoreCase(name, "content-length") or
            std.ascii.eqlIgnoreCase(name, "transfer-encoding")));
}

/// Transport failures, HTTP 408/429 and server errors are retryable.
pub fn retryable(status: ?std.http.Status) bool {
    const s = status orelse return true;
    return s == .request_timeout or s == .too_many_requests or @backingInt(s) >= 500;
}

test "URI quoting preserves requests Unicode and invalid percent rules" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const cases = .{
        .{ "http://x/%7e/%2f/a b?x=ä#🙂", "http://x/~/%2f/a%20b?x=%C3%A4#%F0%9F%99%82" },
        .{ "http://x/%GG/a%7E", "http://x/%25GG/a%257E" },
        .{ "http://x/%４１/%١f", "http://x/A/%%D9%A1f" },
        .{ "http://x/%éA/%7E", "http://x/%25%C3%A9A/%257E" },
        .{ "http://x/%_A/%", "http://x/%_A/%" },
        .{ "http://x/%A%41/%1/%%", "http://x/%AA/%1/%%" },
        .{ "http://x/\x00\x1f\x7f[]~!", "http://x/%00%1F%7F[]~!" },
    };
    inline for (cases) |case|
        try std.testing.expectEqualStrings(case[1], try requoteUri(arena.allocator(), case[0]));
}

test "redirect authorization follows host and default-port boundaries" {
    const cases = .{
        .{ "http://example.org/a", "https://example.org/b", false },
        .{ "http://example.org:80/a", "https://example.org:443/b", false },
        .{ "https://example.org/a", "https://EXAMPLE.ORG:443/b", false },
        .{ "http://example.org:8080/a", "http://example.org:8080/b", false },
        .{ "https://example.org/a", "http://example.org/b", true },
        .{ "http://example.org/a", "http://example.org:8080/b", true },
        .{ "https://example.org/a", "https://other.example.org/b", true },
    };
    inline for (cases) |case|
        try std.testing.expectEqual(case[2], stripAuth(try std.Uri.parse(case[0]), try std.Uri.parse(case[1])));
}

test "HTTP retry classification preserves terminal client errors" {
    try std.testing.expect(retryable(null));
    try std.testing.expect(retryable(.too_many_requests));
    try std.testing.expect(retryable(.service_unavailable));
    try std.testing.expect(!retryable(.unauthorized));
    try std.testing.expect(!retryable(.bad_request));
}

test "transport honors numeric Retry-After instead of exponential fallback" {
    const Io = std.Io;
    const Fixture = struct {
        fn serve(io: Io, listener: *Io.net.Server) !void {
            for (0..2) |attempt| {
                const stream = try listener.accept(io);
                defer stream.close(io);
                var read_buffer: [1024]u8 = undefined;
                var write_buffer: [512]u8 = undefined;
                var input = stream.reader(io, &read_buffer);
                var output = stream.writer(io, &write_buffer);
                var server = std.http.Server.init(&input.interface, &output.interface);
                var request = try server.receiveHead();
                try std.testing.expectEqual(.GET, request.head.method);
                if (attempt == 0) {
                    try request.respond("rate limited", .{
                        .status = .too_many_requests,
                        .keep_alive = false,
                        .extra_headers = &.{.{ .name = "retry-after", .value = "0.025" }},
                    });
                } else {
                    try request.respond("ok", .{ .status = .ok, .keep_alive = false });
                }
            }
        }
    };

    const io = std.testing.io;
    var listener = try (try Io.net.IpAddress.parse("127.0.0.1", 0)).listen(io, .{});
    defer listener.deinit(io);
    var serving = try io.concurrent(Fixture.serve, .{ io, &listener });
    defer serving.cancel(io) catch {};
    var client: std.http.Client = .{ .allocator = std.testing.allocator, .io = io };
    defer client.deinit();
    var scratch: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer scratch.deinit();
    const transport: Transport = .{
        .client = &client,
        .success = .ok,
        .max_retries = 1,
        .retry_base_ms = 400,
        .failure_error = error.TestTransportFailure,
    };
    const url = try std.fmt.allocPrint(scratch.allocator(), "http://127.0.0.1:{d}/", .{listener.socket.address.getPort()});
    const started = std.Io.Clock.awake.now(io);
    const response = try transport.send(scratch.allocator(), .{ .url = url });
    defer client.allocator.free(response.body);
    const elapsed_ns = std.Io.Clock.awake.now(io).nanoseconds - started.nanoseconds;
    try std.testing.expectEqual(.ok, response.status);
    try std.testing.expectEqualStrings("ok", response.body);
    try std.testing.expect(elapsed_ns < 300 * std.time.ns_per_ms);
    try serving.await(io);
}

test "transport retry delay matches DSPy hint and fallback caps" {
    try std.testing.expectEqual(@as(i64, 25), Transport.retryDelayMilliseconds(0, 0.025, 1000));
    try std.testing.expectEqual(@as(i64, 120_000), Transport.retryDelayMilliseconds(0, 120.0, 1000));
    try std.testing.expectEqual(@as(i64, 1_000), Transport.retryDelayMilliseconds(0, null, 1000));
    try std.testing.expectEqual(@as(i64, 60_000), Transport.retryDelayMilliseconds(6, null, 1000));
    try std.testing.expectEqual(@as(i64, 60_000), Transport.retryDelayMilliseconds(7, null, 1000));
}
