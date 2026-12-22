//! Newline-delimited JSON driver for cross-language replays.
const std = @import("std");
const python = @import("dszig_python");
const Io = std.Io;

const Relay = struct {
    io: Io,
    input: *Io.Reader,

    fn reply(ptr: *anyopaque, event: python.Event, data: []const u8, writer: *Io.Writer) !void {
        const self: *Relay = @ptrCast(@alignCast(ptr));
        try frame(self.io, @tagName(event), data);
        try writer.writeAll(try self.input.takeSentinel('\n'));
    }
};

fn frame(io: Io, name: []const u8, value: []const u8) !void {
    const out = Io.File.stdout();
    try out.writeStreamingAll(io, name);
    try out.writeStreamingAll(io, "\t");
    try out.writeStreamingAll(io, value);
    try out.writeStreamingAll(io, "\n");
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2 or args.len > 4) return error.ExpectedBundlePath;
    var stdin = Io.File.stdin().readerStreaming(init.io, try init.arena.allocator().alloc(u8, python.frame_max));
    var relay = Relay{ .io = init.io, .input = &stdin.interface };
    const client: python.Client = .{
        .io = init.io,
        .bundle = args[1],
        .send = try init.arena.allocator().alloc(u8, python.frame_max),
        .receive = try init.arena.allocator().alloc(u8, python.frame_max),
        .host = .{ .ptr = &relay, .reply = Relay.reply },
        .timeout_seconds = if (args.len > 2) try std.fmt.parseInt(u32, args[2], 10) else 120,
        .memory_mib = if (args.len > 3) try std.fmt.parseInt(u32, args[3], 10) else 2048,
    };
    switch (try client.runJson(try stdin.interface.takeSentinel('\n'))) {
        .success => |data| try frame(init.io, "result", data),
        .failure => |data| try frame(init.io, "error", data),
    }
}
