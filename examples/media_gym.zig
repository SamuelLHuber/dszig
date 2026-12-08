//! Concurrent multimodal pipeline stress harness.
//!
//! A local OpenAI-compatible server supplies trivial responses; the measured
//! work is prompt construction, media canonicalization, provider serialization,
//! HTTP transfer, response parsing, and per-call allocation. Media bytes are
//! loaded before measurement to model caller-owned production inputs.
const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

const workers = 16;
const wave_size = 32;
const max_media_bytes = 256 * 1024 * 1024;

const Meter = struct {
    live: std.atomic.Value(usize) = .init(0),
    peak: std.atomic.Value(usize) = .init(0),
};

const Counting = struct {
    child: Allocator,
    meter: *Meter,

    fn allocator(self: *Counting) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn grow(self: *Counting, n: usize) void {
        if (n == 0) return;
        const live = self.meter.live.fetchAdd(n, .acq_rel) + n;
        var peak = self.meter.peak.load(.acquire);
        while (live > peak) {
            peak = self.meter.peak.cmpxchgWeak(peak, live, .acq_rel, .acquire) orelse break;
        }
    }

    fn shrink(self: *Counting, n: usize) void {
        if (n != 0) _ = self.meter.live.fetchSub(n, .acq_rel);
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
        if (new_len > memory.len) self.grow(new_len - memory.len) else self.shrink(memory.len - new_len);
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        const p = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        if (new_len > memory.len) self.grow(new_len - memory.len) else self.shrink(memory.len - new_len);
        return p;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: Alignment, ret_addr: usize) void {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
        self.shrink(memory.len);
    }
};

const Mode = enum { vision, document, mixed };

const Vision = dszig.Signature(struct {
    pub const instructions = "Answer with exactly ok.";
    pub const Input = struct { question: []const u8, photo: dszig.Image };
    pub const Output = struct { answer: []const u8 };
});
const DocumentQA = dszig.Signature(struct {
    pub const instructions = "Answer with exactly ok.";
    pub const Input = struct { question: []const u8, document: dszig.File };
    pub const Output = struct { answer: []const u8 };
});
const MixedQA = dszig.Signature(struct {
    pub const instructions = "Answer with exactly ok.";
    pub const Input = struct {
        question: []const u8,
        photo: dszig.Image,
        clip: dszig.Audio,
        document: dszig.File,
    };
    pub const Output = struct { answer: []const u8 };
});

const Result = struct {
    answer_len: usize = 0,
};
const Pool = dszig.Parallel(Result, .{
    .workers = workers,
    .tasks = wave_size,
    .attempts = wave_size,
    .failures = wave_size,
});

const MediaSet = struct {
    bytes: []const []const u8,
    media_types: []const []const u8,
    total_bytes: usize,

    fn pick(self: *const MediaSet, index: usize) usize {
        return index % self.bytes.len;
    }

    fn cycledBytes(self: *const MediaSet, start: usize, count: usize) usize {
        const cycles = count / self.bytes.len;
        var total = cycles * self.total_bytes;
        for (0..count % self.bytes.len) |index| total += self.bytes[(start + index) % self.bytes.len].len;
        return total;
    }
};

const State = struct {
    io: std.Io,
    counting: *Counting,
    mode: Mode,
    images: MediaSet,
    documents: MediaSet,
    audio: dszig.Audio,
    clients: [wave_size]std.http.Client = undefined,
    models: [wave_size]dszig.lm.OpenAI = undefined,
    base_url: []const u8,
};

const Job = struct {
    state: *State,
    ordinal: usize = 0,

    fn task(self: *Job) Pool.Task {
        return .{ .ptr = self, .invoke = invoke };
    }

    fn invoke(ptr: *anyopaque, attempt: dszig.parallel.Attempt, result: *Result) anyerror!void {
        const job: *Job = @ptrCast(@alignCast(ptr));
        const state = job.state;
        var memory: std.heap.ArenaAllocator = .init(state.counting.allocator());
        defer memory.deinit();
        const arena = memory.allocator();
        const ctx: dszig.Context = .{
            .arena = arena,
            .lm = state.models[attempt.index].lm(),
            .adapter = .chat,
            .json_fallback = false,
        };
        switch (state.mode) {
            .vision => {
                const index = state.images.pick(job.ordinal);
                const image = try dszig.Image.fromBorrowedEncodedBytes(state.images.bytes[index], state.images.media_types[index], max_media_bytes);
                const predict: dszig.Predict(Vision) = .{};
                const out = try predict.forward(ctx, .{ .question = "Reply ok.", .photo = image });
                result.answer_len = out.answer.len;
            },
            .document => {
                const index = state.documents.pick(job.ordinal);
                const document = try dszig.File.fromBorrowedBytes(state.documents.bytes[index], .{
                    .filename = "input.bin",
                    .mime_type = state.documents.media_types[index],
                });
                const predict: dszig.Predict(DocumentQA) = .{};
                const out = try predict.forward(ctx, .{ .question = "Reply ok.", .document = document });
                result.answer_len = out.answer.len;
            },
            .mixed => {
                const image_index = state.images.pick(job.ordinal);
                const document_index = state.documents.pick(job.ordinal + 1);
                const image = try dszig.Image.fromBorrowedEncodedBytes(state.images.bytes[image_index], state.images.media_types[image_index], max_media_bytes);
                const document = try dszig.File.fromBorrowedBytes(state.documents.bytes[document_index], .{
                    .filename = "input.bin",
                    .mime_type = state.documents.media_types[document_index],
                });
                const predict: dszig.Predict(MixedQA) = .{};
                const out = try predict.forward(ctx, .{
                    .question = "Reply ok.",
                    .photo = image,
                    .clip = state.audio,
                    .document = document,
                });
                result.answer_len = out.answer.len;
            },
        }
    }
};

fn parseMode(text: []const u8) !Mode {
    if (std.mem.eql(u8, text, "vision")) return .vision;
    if (std.mem.eql(u8, text, "document")) return .document;
    if (std.mem.eql(u8, text, "mixed")) return .mixed;
    return error.InvalidArguments;
}

fn loadSet(
    arena: Allocator,
    io: std.Io,
    manifest: []const u8,
    kind: []const u8,
    size_class: []const u8,
) !MediaSet {
    var paths: std.ArrayList([]const u8) = .empty;
    var types: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, manifest, '\n');
    _ = lines.next(); // header
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, '\t');
        const entry_kind = fields.next() orelse continue;
        const entry_size = fields.next() orelse continue;
        _ = fields.next(); // fidelity
        const media_type = fields.next() orelse continue;
        _ = fields.next(); // bytes
        const path = fields.next() orelse continue;
        if (!std.mem.eql(u8, entry_kind, kind) or !std.mem.eql(u8, entry_size, size_class)) continue;
        try paths.append(arena, try arena.dupe(u8, path));
        try types.append(arena, try arena.dupe(u8, media_type));
        if (paths.items.len == 4) break;
    }
    if (paths.items.len == 0) return error.MissingMediaKind;
    const bytes = try arena.alloc([]const u8, paths.items.len);
    var total: usize = 0;
    for (paths.items, bytes) |path, *out| {
        out.* = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(max_media_bytes));
        total += out.len;
    }
    return .{ .bytes = bytes, .media_types = try types.toOwnedSlice(arena), .total_bytes = total };
}

fn parseCounts(arena: Allocator, text: []const u8) ![]usize {
    var counts: std.ArrayList(usize) = .empty;
    var parts = std.mem.splitScalar(u8, text, ',');
    while (parts.next()) |part| {
        if (part.len == 0) continue;
        const count = try std.fmt.parseInt(usize, part, 10);
        if (count == 0) return error.InvalidArguments;
        try counts.append(arena, count);
    }
    if (counts.items.len == 0) return error.InvalidArguments;
    return counts.items;
}

fn elapsedNs(io: std.Io, start: std.Io.Timestamp) u64 {
    return @intCast(start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds);
}

fn resetPeak(meter: *Meter) usize {
    const live = meter.live.load(.seq_cst);
    meter.peak.store(live, .seq_cst);
    return live;
}

fn runWaves(pool: *Pool, jobs: []Job, tasks: []Pool.Task, count: usize) !void {
    var completed: usize = 0;
    while (completed < count) {
        const wave = @min(wave_size, count - completed);
        for (jobs[0..wave], tasks[0..wave], 0..) |*job, *task, index| {
            job.ordinal = completed + index;
            task.* = job.task();
        }
        const report = try pool.forward(tasks[0..wave], .{ .straggler_timeout_ns = 0, .max_errors = std.math.maxInt(u32), .return_failed_tasks = true });
        for (report.failures.items()) |failure| std.log.err("task failed: {s}", .{@errorName(failure.err)});
        for (report.results) |slot| {
            if (slot != .value or slot.value.answer_len != 2) return error.UnexpectedCompletion;
        }
        completed += wave;
    }
}

fn runCount(state: *State, pool: *Pool, jobs: []Job, tasks: []Pool.Task, count: usize, reps: usize, times: []f64, peaks: []usize) !void {
    for (0..reps) |rep| {
        const baseline = resetPeak(state.counting.meter);
        const start = std.Io.Clock.awake.now(state.io);
        try runWaves(pool, jobs, tasks, count);
        times[rep] = @as(f64, @floatFromInt(elapsedNs(state.io, start))) / std.time.ns_per_s;
        peaks[rep] = state.counting.meter.peak.load(.seq_cst) - baseline;
    }
}

fn printListF64(w: anytype, values: []const f64) !void {
    for (values, 0..) |value, index| try w.print("{s}{e}", .{ if (index == 0) "" else ", ", value });
}
fn printListUsize(w: anytype, values: []const usize) !void {
    for (values, 0..) |value, index| try w.print("{s}{d}", .{ if (index == 0) "" else ", ", value });
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 7 and args.len != 8) {
        std.log.err("usage: media_gym <base-url> <manifest.tsv> <vision|document|mixed> <small|large|huge> <counts-csv> <reps>", .{});
        return error.InvalidArguments;
    }
    const reps = try std.fmt.parseInt(usize, args[6], 10);
    if (reps == 0 or reps > 100) return error.InvalidArguments;
    const mode = try parseMode(args[3]);
    const arena = init.arena.allocator();
    const manifest = try std.Io.Dir.cwd().readFileAlloc(io, args[2], arena, .limited(16 * 1024 * 1024));
    const counts = try parseCounts(arena, args[5]);

    const images = try loadSet(arena, io, manifest, "image", args[4]);
    const documents = try loadSet(arena, io, manifest, "document", args[4]);
    const audios = try loadSet(arena, io, manifest, "audio", if (std.mem.eql(u8, args[4], "huge") or std.mem.eql(u8, args[4], "large")) "large" else "small");
    const audio = try dszig.Audio.fromBytes(arena, audios.bytes[0], .{});

    var meter: Meter = .{};
    var counting: Counting = .{ .child = init.gpa, .meter = &meter };
    var state: State = .{
        .io = io,
        .counting = &counting,
        .mode = mode,
        .images = images,
        .documents = documents,
        .audio = audio,
        .base_url = args[1],
    };
    for (0..wave_size) |index| {
        state.clients[index] = .{ .allocator = counting.allocator(), .io = io };
        state.models[index] = .{
            .client = &state.clients[index],
            .base_url = state.base_url,
            .model = "media-gym",
            .api = if (mode == .vision) .chat_completions else .responses,
            .api_key = "bench",
            .max_retries = 0,
            .max_media_bytes = max_media_bytes,
            .max_response_bytes = 1024 * 1024,
        };
    }
    defer for (0..wave_size) |index| state.clients[index].deinit();

    var pool: Pool = undefined;
    try pool.init(io, .{});
    defer pool.deinit();
    var jobs: [wave_size]Job = undefined;
    var tasks: [wave_size]Pool.Task = undefined;
    for (&jobs) |*job| job.* = .{ .state = &state };

    // Warm every worker/client once before any measured wave. This mirrors the
    // existing media benchmark: persistent HTTP state is not attributed to the
    // first measured request.
    try runWaves(&pool, &jobs, &tasks, wave_size);

    var buffer: [16 * 1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buffer);
    const w = &stdout.interface;
    try w.print("{{\"mode\":\"{s}\",\"size_class\":\"{s}\",\"wave\":{d},\"workers\":{d},\"results\":[", .{ args[3], args[4], wave_size, workers });
    const times = try arena.alloc(f64, reps);
    const peaks = try arena.alloc(usize, reps);
    for (counts, 0..) |count, count_index| {
        try runCount(&state, &pool, &jobs, &tasks, count, reps, times, peaks);
        const media_bytes = switch (mode) {
            .vision => images.cycledBytes(0, count),
            .document => documents.cycledBytes(0, count),
            .mixed => images.cycledBytes(0, count) + documents.cycledBytes(1, count) + audios.bytes[0].len * count,
        };
        const per_call_media = @as(f64, @floatFromInt(media_bytes)) / @as(f64, @floatFromInt(count));
        if (count_index != 0) try w.writeAll(",");
        try w.print("{{\"count\":{d},\"calls\":{d},\"media_bytes_per_call\":{e},\"total_seconds\":[", .{ count, count * reps, per_call_media });
        try printListF64(w, times);
        try w.writeAll("],\"heap_peak_bytes\":[");
        try printListUsize(w, peaks);
        try w.writeAll("]}");
    }
    try w.writeAll("]}\n");
    try w.flush();
}
