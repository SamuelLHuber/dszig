//! Small unbuffered Writer adapters used to measure or digest streamed bytes.
const std = @import("std");

pub const CountingWriter = struct {
    count: usize = 0,
    writer: std.Io.Writer = .{ .vtable = &.{ .drain = drain }, .buffer = &.{} },

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *CountingWriter = @fieldParentPtr("writer", w);
        std.debug.assert(w.end == 0);
        std.debug.assert(data.len > 0);
        var written: usize = 0;
        for (data[0 .. data.len - 1]) |bytes| written += bytes.len;
        written += data[data.len - 1].len * splat;
        self.count += written;
        return written;
    }
};

pub const Sha256Writer = struct {
    hasher: *std.crypto.hash.sha2.Sha256,
    writer: std.Io.Writer = .{ .vtable = &.{ .drain = drain }, .buffer = &.{} },

    pub fn init(hasher: *std.crypto.hash.sha2.Sha256) Sha256Writer {
        return .{ .hasher = hasher };
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *Sha256Writer = @fieldParentPtr("writer", w);
        std.debug.assert(w.end == 0);
        std.debug.assert(data.len > 0);
        var written: usize = 0;
        for (data[0 .. data.len - 1]) |bytes| {
            self.hasher.update(bytes);
            written += bytes.len;
        }
        const last = data[data.len - 1];
        for (0..splat) |_| self.hasher.update(last);
        written += last.len * splat;
        return written;
    }
};

test "counting and hash writers see every streamed byte" {
    var counting: CountingWriter = .{};
    try counting.writer.writeAll("abcdef");
    try std.testing.expectEqual(@as(usize, 6), counting.count);

    var digest: [32]u8 = undefined;
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    var hashed: Sha256Writer = .init(&hasher);
    try hashed.writer.writeAll("abc");
    hasher.final(&digest);
    var expected: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("abc", &expected, .{});
    try std.testing.expectEqualSlices(u8, &expected, &digest);
}
