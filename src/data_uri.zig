//! Internal lazy JSON string for provider data URIs. The object borrows its
//! media type and either an already encoded payload or caller-owned raw bytes;
//! serialization writes `data:<mime>;base64,<payload>` directly to the output.
const std = @import("std");
const runtime = @import("runtime_value.zig");
const pyjson = @import("pyjson.zig");
const file = @import("file.zig");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const Value = runtime.Value;

pub const DataUri = struct {
    media_type: []const u8,
    payload: ?[]const u8 = null,
    bytes: ?[]const u8 = null,

    pub fn custom(arena: Allocator, media_type: []const u8, payload: []const u8) Allocator.Error!runtime.Custom {
        const box = try arena.create(DataUri);
        box.* = .{ .media_type = media_type, .payload = payload };
        return .{ .ptr = box, .vtable = &vtable, .owns_data = false };
    }

    pub fn customBytes(arena: Allocator, media_type: []const u8, bytes: []const u8) Allocator.Error!runtime.Custom {
        const box = try arena.create(DataUri);
        box.* = .{ .media_type = media_type, .bytes = bytes };
        return .{ .ptr = box, .vtable = &vtable, .owns_data = false };
    }

    pub fn is(handle: runtime.Custom) bool {
        return handle.vtable == &vtable;
    }

    fn actual(ptr: *const anyopaque) *const DataUri {
        return @ptrCast(@alignCast(ptr));
    }

    fn writeUri(ptr: *const anyopaque, writer: *Writer) Writer.Error!void {
        const self = actual(ptr);
        try writer.writeAll("data:");
        try writer.writeAll(self.media_type);
        try writer.writeAll(";base64,");
        if (self.payload) |payload| {
            try writer.writeAll(payload);
        } else if (self.bytes) |bytes| {
            try file.writeBase64Payload(writer, bytes);
        }
    }

    fn writeJsonString(ptr: *const anyopaque, writer: *Writer) Writer.Error!void {
        try writer.writeByte('"');
        try writer.writeAll("data:");
        var escaped: pyjson.StringContentsWriter = .{ .destination = writer };
        try escaped.writer.writeAll(actual(ptr).media_type);
        try writer.writeAll(";base64,");
        if (actual(ptr).payload) |payload| {
            try escaped.writer.writeAll(payload);
        } else if (actual(ptr).bytes) |bytes| {
            try file.writeBase64Payload(writer, bytes);
        }
        try writer.writeByte('"');
    }

    fn materialize(arena: Allocator, ptr: *const anyopaque) Allocator.Error![]const u8 {
        const self = actual(ptr);
        if (self.payload) |payload| {
            const size = 5 + self.media_type.len + 8 + payload.len;
            const out = try arena.alloc(u8, size);
            @memcpy(out[0..5], "data:");
            @memcpy(out[5..][0..self.media_type.len], self.media_type);
            const suffix = 5 + self.media_type.len;
            @memcpy(out[suffix..][0..8], ";base64,");
            @memcpy(out[suffix + 8 ..], payload);
            return out;
        }
        return file.dataUriFromBytes(arena, self.media_type, self.bytes orelse "");
    }

    fn rawValue(arena: Allocator, ptr: *const anyopaque) Allocator.Error!Value {
        return .{ .string = try materialize(arena, ptr) };
    }

    fn serializedValue(arena: Allocator, ptr: *const anyopaque, _: u32) runtime.SerializationError!Value {
        return .{ .string = try materialize(arena, ptr) };
    }

    fn writeStr(writer: *Writer, ptr: *const anyopaque) runtime.CustomWriteError!void {
        try writeUri(ptr, writer);
    }

    fn writeRepr(writer: *Writer, ptr: *const anyopaque, _: u32) runtime.CustomWriteError!void {
        try writeUri(ptr, writer);
    }

    fn writeJson(stream: *std.json.Stringify, ptr: *const anyopaque) Writer.Error!void {
        try stream.beginWriteRaw();
        try writeJsonString(ptr, stream.writer);
        stream.endWriteRaw();
    }

    fn writeSerializedJson(writer: *Writer, ptr: *const anyopaque, _: runtime.JsonStyle, _: usize) runtime.CustomWriteError!void {
        try writeJsonString(ptr, writer);
    }

    fn clone(context: *runtime.CloneContext, ptr: *const anyopaque) Allocator.Error!runtime.Custom {
        const source = actual(ptr);
        const box = try context.allocator.create(DataUri);
        box.* = .{
            .media_type = try context.allocator.dupe(u8, source.media_type),
            .payload = if (source.payload) |payload| try context.allocator.dupe(u8, payload) else null,
            .bytes = if (source.bytes) |bytes| try context.allocator.dupe(u8, bytes) else null,
        };
        return .{ .ptr = box, .vtable = &vtable, .owns_data = true };
    }

    fn deinit(allocator: Allocator, ptr: *const anyopaque, owns_data: bool) void {
        const self: *DataUri = @ptrCast(@alignCast(@constCast(ptr)));
        if (owns_data) {
            allocator.free(self.media_type);
            if (self.payload) |payload| allocator.free(payload);
            if (self.bytes) |bytes| allocator.free(bytes);
        }
        allocator.destroy(self);
    }

    fn equal(left: *const anyopaque, right: *const anyopaque) runtime.CustomError!bool {
        const a = actual(left);
        const b = actual(right);
        if (!std.mem.eql(u8, a.media_type, b.media_type)) return false;
        if ((a.payload == null) != (b.payload == null) or (a.bytes == null) != (b.bytes == null)) return false;
        if (a.payload != null and !std.mem.eql(u8, a.payload.?, b.payload.?)) return false;
        if (a.bytes != null and !std.mem.eql(u8, a.bytes.?, b.bytes.?)) return false;
        return true;
    }

    fn equalValue(ptr: *const anyopaque, other: Value) runtime.CustomError!bool {
        if (other != .string) return false;
        const self = actual(ptr);
        const text = other.string;
        const prefix_len = 5 + self.media_type.len + 8;
        if (text.len < prefix_len or !std.mem.eql(u8, text[0..5], "data:") or
            !std.mem.eql(u8, text[5..][0..self.media_type.len], self.media_type) or
            !std.mem.eql(u8, text[5 + self.media_type.len ..][0..8], ";base64,")) return false;
        const payload = text[prefix_len..];
        if (self.payload) |encoded| return std.mem.eql(u8, encoded, payload);
        return encodedEquals(self.bytes orelse "", payload);
    }
};

const vtable: runtime.CustomVTable = .{
    .type_name = "dszig.internal.DataUri",
    .type_identity = runtime.typeIdentity(DataUri),
    .model_name = "DataUri",
    .raw_value = DataUri.rawValue,
    .serialized = DataUri.serializedValue,
    .write_str = DataUri.writeStr,
    .write_repr = DataUri.writeRepr,
    .write_json = DataUri.writeJson,
    .write_serialized_json = DataUri.writeSerializedJson,
    .clone = DataUri.clone,
    .deinit = DataUri.deinit,
    .eql = DataUri.equal,
    .eql_value = DataUri.equalValue,
};

/// Internal lazy base64 JSON string. Unlike DataUri this is the bare payload
/// used by canonical lm15 media parts; it borrows caller-owned raw bytes until
/// an owning SDK boundary materializes them exactly once.
pub const EncodedBytes = struct {
    bytes: []const u8,

    pub fn custom(arena: Allocator, bytes: []const u8) Allocator.Error!runtime.Custom {
        const box = try arena.create(EncodedBytes);
        box.* = .{ .bytes = bytes };
        return .{ .ptr = box, .vtable = &encoded_vtable, .owns_data = false };
    }

    pub fn is(handle: runtime.Custom) bool {
        return handle.vtable == &encoded_vtable;
    }

    pub fn rawBytes(handle: runtime.Custom) []const u8 {
        return actual(handle.ptr).bytes;
    }

    pub fn materialize(arena: Allocator, handle: runtime.Custom) Allocator.Error![]const u8 {
        const self: *const EncodedBytes = @ptrCast(@alignCast(handle.ptr));
        const out = try arena.alloc(u8, std.base64.standard.Encoder.calcSize(self.bytes.len));
        _ = std.base64.standard.Encoder.encode(out, self.bytes);
        return out;
    }

    fn actual(ptr: *const anyopaque) *const EncodedBytes {
        return @ptrCast(@alignCast(ptr));
    }

    fn writePayload(ptr: *const anyopaque, writer: *Writer) Writer.Error!void {
        try file.writeBase64Payload(writer, actual(ptr).bytes);
    }

    fn writeJsonString(ptr: *const anyopaque, writer: *Writer) Writer.Error!void {
        try writer.writeByte('"');
        try writePayload(ptr, writer);
        try writer.writeByte('"');
    }

    fn rawValue(arena: Allocator, ptr: *const anyopaque) Allocator.Error!Value {
        return .{ .string = try materialize(arena, .{ .ptr = ptr, .vtable = &encoded_vtable }) };
    }

    fn serializedValue(arena: Allocator, ptr: *const anyopaque, _: u32) runtime.SerializationError!Value {
        return .{ .string = try materialize(arena, .{ .ptr = ptr, .vtable = &encoded_vtable }) };
    }

    fn writeStr(writer: *Writer, ptr: *const anyopaque) runtime.CustomWriteError!void {
        try writePayload(ptr, writer);
    }

    fn writeRepr(writer: *Writer, ptr: *const anyopaque, _: u32) runtime.CustomWriteError!void {
        try writePayload(ptr, writer);
    }

    fn writeJson(stream: *std.json.Stringify, ptr: *const anyopaque) Writer.Error!void {
        try stream.beginWriteRaw();
        try writeJsonString(ptr, stream.writer);
        stream.endWriteRaw();
    }

    fn writeSerializedJson(writer: *Writer, ptr: *const anyopaque, _: runtime.JsonStyle, _: usize) runtime.CustomWriteError!void {
        try writeJsonString(ptr, writer);
    }

    fn clone(context: *runtime.CloneContext, ptr: *const anyopaque) Allocator.Error!runtime.Custom {
        const box = try context.allocator.create(EncodedBytes);
        box.* = .{ .bytes = try context.allocator.dupe(u8, actual(ptr).bytes) };
        return .{ .ptr = box, .vtable = &encoded_vtable, .owns_data = true };
    }

    fn deinit(allocator: Allocator, ptr: *const anyopaque, owns_data: bool) void {
        const self: *EncodedBytes = @ptrCast(@alignCast(@constCast(ptr)));
        if (owns_data) allocator.free(self.bytes);
        allocator.destroy(self);
    }

    fn equal(left: *const anyopaque, right: *const anyopaque) runtime.CustomError!bool {
        return std.mem.eql(u8, actual(left).bytes, actual(right).bytes);
    }

    fn equalValue(ptr: *const anyopaque, other: Value) runtime.CustomError!bool {
        if (other != .string) return false;
        return encodedEquals(actual(ptr).bytes, other.string);
    }
};

fn encodedEquals(bytes: []const u8, encoded: []const u8) bool {
    if (encoded.len != std.base64.standard.Encoder.calcSize(bytes.len)) return false;
    const encoder = std.base64.standard.Encoder;
    var block: [4 * 1024]u8 = undefined;
    var offset: usize = 0;
    while (offset < bytes.len) {
        const chunk = bytes[offset..@min(bytes.len, offset + 3 * 1024)];
        const size = encoder.calcSize(chunk.len);
        _ = encoder.encode(block[0..size], chunk);
        const encoded_offset = offset / 3 * 4;
        if (!std.mem.eql(u8, encoded[encoded_offset..][0..size], block[0..size])) return false;
        offset += chunk.len;
    }
    return true;
}

const encoded_vtable: runtime.CustomVTable = .{
    .type_name = "dszig.internal.EncodedBytes",
    .type_identity = runtime.typeIdentity(EncodedBytes),
    .model_name = "EncodedBytes",
    .raw_value = EncodedBytes.rawValue,
    .serialized = EncodedBytes.serializedValue,
    .write_str = EncodedBytes.writeStr,
    .write_repr = EncodedBytes.writeRepr,
    .write_json = EncodedBytes.writeJson,
    .write_serialized_json = EncodedBytes.writeSerializedJson,
    .clone = EncodedBytes.clone,
    .deinit = EncodedBytes.deinit,
    .eql = EncodedBytes.equal,
    .eql_value = EncodedBytes.equalValue,
};

pub fn isLazyString(handle: runtime.Custom) bool {
    return DataUri.is(handle) or EncodedBytes.is(handle);
}

test "lazy data URI streams without materializing a concatenated string" {
    var memory: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const custom = try DataUri.customBytes(arena, "image/png", "abcde");
    var out: std.Io.Writer.Allocating = .init(arena);
    try custom.writeSerializedJson(&out.writer, .minified, 0);
    try std.testing.expectEqualStrings("\"data:image/png;base64,YWJjZGU=\"", out.written());
}
