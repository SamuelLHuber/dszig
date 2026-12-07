//! Measures one borrowed-image Chat Completions call against a local
//! OpenAI-compatible server. The Python counterpart is
//! tools/dspy_reference/media_bench.py, which owns the server and combines
//! bytes-on-wire with these allocation/time measurements.
const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

const Meter = struct { live: usize = 0, peak: usize = 0 };
const Counting = struct {
    child: Allocator,
    meter: *Meter,

    fn allocator(self: *Counting) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn grow(self: *Counting, n: usize) void {
        self.meter.live += n;
        self.meter.peak = @max(self.meter.peak, self.meter.live);
    }
    fn alloc(ctx: *anyopaque, len: usize, alignment: Alignment, ret_addr: usize) ?[*]u8 {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        const p = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.grow(len);
        return p;
    }
    fn resize(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.meter.live -= memory.len;
        self.grow(new_len);
        return true;
    }
    fn remap(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        const p = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.meter.live -= memory.len;
        self.grow(new_len);
        return p;
    }
    fn free(ctx: *anyopaque, memory: []u8, alignment: Alignment, ret_addr: usize) void {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
        self.meter.live -= memory.len;
    }
};

const Vision = dszig.Signature(struct {
    pub const Input = struct {
        question: []const u8,
        photo: dszig.Image,
    };
    pub const Output = struct { answer: []const u8 };
});

fn elapsedNs(io: std.Io, start: std.Io.Timestamp) u64 {
    return @intCast(start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3 or args.len > 4) {
        std.log.err("usage: media_bench <base-url> <bytes> [reps]", .{});
        return error.InvalidArguments;
    }
    const size = try std.fmt.parseInt(usize, args[2], 10);
    const reps = if (args.len == 4) try std.fmt.parseInt(usize, args[3], 10) else 3;
    if (size == 0 or reps == 0 or reps > 20) return error.InvalidArguments;

    const raw = try init.gpa.alloc(u8, size);
    defer init.gpa.free(raw);
    for (raw, 0..) |*byte, index| byte.* = @truncate(index * 131 + 17);

    var meter: Meter = .{};
    var counting: Counting = .{ .child = init.gpa, .meter = &meter };
    var client: std.http.Client = .{ .allocator = counting.allocator(), .io = io };
    defer client.deinit();
    var openai: dszig.lm.OpenAI = .{
        .client = &client,
        .base_url = args[1],
        .model = "bench-vision",
        .api_key = "bench",
        .max_retries = 0,
        .max_media_bytes = 64 * 1024 * 1024,
        .max_response_bytes = 1024 * 1024,
    };
    const totals = try init.arena.allocator().alloc(u64, reps);
    const peaks = try init.arena.allocator().alloc(usize, reps);
    // The first call warms persistent HTTP/client state. Measured peaks are
    // incremental bytes above the live baseline at that rep, so warmup and
    // connection-pool storage are neither attributed to one call nor underflowed
    // when the persistent client is destroyed after measurement.
    for (0..reps + 1) |rep| {
        const baseline = meter.live;
        meter.peak = meter.live;
        var arena_state: std.heap.ArenaAllocator = .init(counting.allocator());
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const start = std.Io.Clock.awake.now(io);
        const image = try dszig.Image.fromBorrowedEncodedBytes(raw, "image/png", raw.len);
        const boxed = try image.toRuntime(arena);
        var inputs: dszig.ObjectMap = .empty;
        try inputs.put(arena, "question", .{ .string = "what is shown?" });
        try inputs.put(arena, "photo", boxed);
        const view: dszig.adapter.View = .{
            .instructions = "Answer briefly.",
            .inputs = Vision.input_fields_list,
            .outputs = Vision.output_fields_list,
        };
        const messages = try dszig.Adapter.chat.format(arena, view, &.{}, &inputs);
        const completions = try openai.lm().completeResponses(arena, .{ .messages = messages });
        if (completions.len != 1) return error.UnexpectedCompletionCount;
        if (rep == 0) continue;
        totals[rep - 1] = elapsedNs(io, start);
        peaks[rep - 1] = meter.peak - baseline;
    }
    var buf: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buf);
    const w = &stdout.interface;
    try w.print("{{\"runtime\":\"dszig\",\"bytes\":{d},\"reps\":{d},\"total_seconds\":[", .{ size, reps });
    for (totals, 0..) |total, i| try w.print("{s}{e}", .{ if (i == 0) "" else ", ", @as(f64, @floatFromInt(total)) / std.time.ns_per_s });
    try w.writeAll("],\"heap_peak_bytes\":[");
    for (peaks, 0..) |peak, i| try w.print("{s}{d}", .{ if (i == 0) "" else ", ", peak });
    try w.writeAll("]}\n");
    try w.flush();
}
