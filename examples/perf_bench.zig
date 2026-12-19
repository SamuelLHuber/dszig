//! Longitudinal adapter, cache, parallel, persistence and loopback-wire microbenchmarks.
//! Coordinated by tools/dspy_reference/perf_bench.py; emits raw repetition
//! arrays so reports can calculate p50/p99/p100 without losing evidence.
const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const Field = dszig.signature.Field;
const View = dszig.adapter.View;
const Record = dszig.ObjectMap;
const Message = dszig.adapter.Message;
const Request = dszig.lm.Request;

const Meter = struct {
    live: usize = 0,
    peak: usize = 0,
    allocation_count: usize = 0,
    allocation_bytes: usize = 0,
};

const Counting = struct {
    child: Allocator,
    meter: *Meter,

    fn allocator(self: *Counting) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn grow(self: *Counting, n: usize) void {
        self.meter.live += n;
        self.meter.peak = @max(self.meter.peak, self.meter.live);
        self.meter.allocation_count += 1;
        self.meter.allocation_bytes += n;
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

const ShaWriter = struct {
    hasher: *std.crypto.hash.sha2.Sha256,
    writer: std.Io.Writer = .{ .vtable = &.{ .drain = drain }, .buffer = &.{} },

    fn init(hasher: *std.crypto.hash.sha2.Sha256) ShaWriter {
        return .{ .hasher = hasher };
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *ShaWriter = @fieldParentPtr("writer", w);
        std.debug.assert(w.end == 0);
        std.debug.assert(data.len > 0);
        var written: usize = 0;
        for (data[0 .. data.len - 1]) |bytes| {
            self.hasher.update(bytes);
            written += bytes.len;
        }
        for (0..splat) |_| self.hasher.update(data[data.len - 1]);
        written += data[data.len - 1].len * splat;
        return written;
    }
};

const Measurement = struct {
    io: std.Io,
    meter: *Meter,
    base_live: usize,
    base_count: usize,
    base_bytes: usize,
    seconds: f64 = 0,
    heap_peak_bytes: usize = 0,
    allocation_count: usize = 0,
    allocation_bytes: usize = 0,
    finished: bool = false,

    fn init(io: std.Io, meter: *Meter) Measurement {
        return .{
            .io = io,
            .meter = meter,
            .base_live = meter.live,
            .base_count = meter.allocation_count,
            .base_bytes = meter.allocation_bytes,
        };
    }

    /// End the measured operation before result fingerprinting. Verification
    /// work still uses the same arena, but is outside both latency and memory.
    fn finish(self: *Measurement, start: std.Io.Timestamp) void {
        std.debug.assert(!self.finished);
        self.finished = true;
        self.seconds = elapsedSeconds(self.io, start);
        self.heap_peak_bytes = self.meter.peak - self.base_live;
        self.allocation_count = self.meter.allocation_count - self.base_count;
        self.allocation_bytes = self.meter.allocation_bytes - self.base_bytes;
    }
};

const RunFn = *const fn (*anyopaque, Allocator, *Measurement) anyerror![32]u8;

const CaseResult = struct {
    name: []const u8,
    digest_hex: []const u8,
    seconds: []f64,
    heap_peak_bytes: []usize,
    allocation_counts: []usize,
    allocation_bytes: []usize,
};

fn elapsedSeconds(io: std.Io, start: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
}

fn hexDigest(arena: Allocator, digest: [32]u8) ![]const u8 {
    const hex = std.fmt.bytesToHex(digest, .lower);
    return arena.dupe(u8, &hex);
}

fn digestUsize(hasher: *std.crypto.hash.sha2.Sha256, value: usize) void {
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, @intCast(value), .little);
    hasher.update(&bytes);
}

/// Same workload with the arena reused across repetitions via
/// reset(.retain_capacity): pages stay warm, so this measures the steady-state
/// cost a long-running server actually pays rather than first-touch faults.
fn measureWarm(parent: Allocator, gpa: Allocator, io: std.Io, name: []const u8, reps: usize, context: *anyopaque, run: RunFn) !CaseResult {
    var meter: Meter = .{};
    var counting: Counting = .{ .child = gpa, .meter = &meter };
    const seconds = try parent.alloc(f64, reps);
    const peaks = try parent.alloc(usize, reps);
    const counts = try parent.alloc(usize, reps);
    const bytes = try parent.alloc(usize, reps);
    var arena_state: std.heap.ArenaAllocator = .init(counting.allocator());
    defer arena_state.deinit();
    var measurement = Measurement.init(io, &meter);
    const expected = try run(context, arena_state.allocator(), &measurement);
    _ = arena_state.reset(.retain_capacity);
    for (0..reps) |index| {
        meter.peak = meter.live;
        measurement = Measurement.init(io, &meter);
        const digest = try run(context, arena_state.allocator(), &measurement);
        std.debug.assert(measurement.finished);
        seconds[index] = measurement.seconds;
        peaks[index] = measurement.heap_peak_bytes;
        counts[index] = measurement.allocation_count;
        bytes[index] = measurement.allocation_bytes;
        _ = arena_state.reset(.retain_capacity);
        if (!std.mem.eql(u8, &expected, &digest)) return error.NonReproducibleDigest;
    }
    return .{
        .name = name,
        .digest_hex = try hexDigest(parent, expected),
        .seconds = seconds,
        .heap_peak_bytes = peaks,
        .allocation_counts = counts,
        .allocation_bytes = bytes,
    };
}

fn measure(parent: Allocator, gpa: Allocator, io: std.Io, name: []const u8, reps: usize, context: *anyopaque, run: RunFn) !CaseResult {
    var meter: Meter = .{};
    var counting: Counting = .{ .child = gpa, .meter = &meter };
    const seconds = try parent.alloc(f64, reps);
    const peaks = try parent.alloc(usize, reps);
    const counts = try parent.alloc(usize, reps);
    const bytes = try parent.alloc(usize, reps);
    var warmup_arena: std.heap.ArenaAllocator = .init(counting.allocator());
    var warmup_measurement = Measurement.init(io, &meter);
    const expected = try run(context, warmup_arena.allocator(), &warmup_measurement);
    warmup_arena.deinit();
    for (0..reps) |index| {
        meter.peak = meter.live;
        var arena_state: std.heap.ArenaAllocator = .init(counting.allocator());
        const arena = arena_state.allocator();
        var measurement = Measurement.init(io, &meter);
        const digest = try run(context, arena, &measurement);
        std.debug.assert(measurement.finished);
        seconds[index] = measurement.seconds;
        peaks[index] = measurement.heap_peak_bytes;
        counts[index] = measurement.allocation_count;
        bytes[index] = measurement.allocation_bytes;
        arena_state.deinit();
        if (!std.mem.eql(u8, &expected, &digest)) return error.NonReproducibleDigest;
    }
    return .{
        .name = name,
        .digest_hex = try hexDigest(parent, expected),
        .seconds = seconds,
        .heap_peak_bytes = peaks,
        .allocation_counts = counts,
        .allocation_bytes = bytes,
    };
}

fn writeResults(out: anytype, benchmark: []const u8, cases: []const CaseResult) !void {
    try out.print("{{\"benchmark\":\"{s}\",\"cases\":[", .{benchmark});
    for (cases, 0..) |case, case_index| {
        if (case_index != 0) try out.writeAll(",");
        try out.print("{{\"name\":\"{s}\",\"correctness_sha256\":\"{s}\",\"seconds\":[", .{ case.name, case.digest_hex });
        for (case.seconds, 0..) |value, index| {
            if (index != 0) try out.writeAll(",");
            try out.print("{e}", .{value});
        }
        try out.writeAll("],\"heap_peak_bytes\":[");
        for (case.heap_peak_bytes, 0..) |value, index| {
            if (index != 0) try out.writeAll(",");
            try out.print("{d}", .{value});
        }
        try out.writeAll("],\"allocation_counts\":[");
        for (case.allocation_counts, 0..) |value, index| {
            if (index != 0) try out.writeAll(",");
            try out.print("{d}", .{value});
        }
        try out.writeAll("],\"allocation_bytes\":[");
        for (case.allocation_bytes, 0..) |value, index| {
            if (index != 0) try out.writeAll(",");
            try out.print("{d}", .{value});
        }
        try out.writeAll("]}");
    }
    try out.writeAll("]}\n");
}

fn field(comptime name: []const u8, kind: dszig.signature.Kind, type_name: []const u8) Field {
    return .{
        .name = name,
        .kind = kind,
        .type_name = type_name,
        .desc = name,
        .prefix = std.fmt.comptimePrint("{s}:", .{name}),
    };
}

const JsonCase = struct {
    text: []const u8,
    response: []const u8,
};

fn runJsonSerialize(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *JsonCase = @ptrCast(@alignCast(context));
    const output = try arena.alloc(u8, case.text.len + 2);
    const start = std.Io.Clock.awake.now(measurement.io);
    var writer: std.Io.Writer = .fixed(output);
    try dszig.pyjson.writeJson(&writer, .{ .string = case.text }, .compact);
    measurement.finish(start);
    try std.testing.expectEqual(output.len, writer.end);
    return hashTextWithLength(output);
}

fn runJsonParse(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *JsonCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    const completions = try dszig.lm.OpenAI.parseCompletions(arena, case.response);
    measurement.finish(start);
    try std.testing.expectEqual(@as(usize, 1), completions.len);
    return hashTextWithLength(completions[0].text orelse "");
}

fn makeJsonCase(arena: Allocator, size: usize) !JsonCase {
    const text = try repeatedText(arena, size);
    const prefix =
        \\{"id":"chatcmpl-perf","object":"chat.completion","created":0,"model":"json-bench","choices":[{"index":0,"message":{"role":"assistant","content":"
    ;
    const suffix =
        \\"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}
    ;
    const response = try std.fmt.allocPrint(arena, "{s}{s}{s}", .{ prefix, text, suffix });
    return .{ .text = text, .response = response };
}

fn jsonBenchmark(arena: Allocator, gpa: Allocator, io: std.Io, reps: usize, out: anytype) !void {
    var results: std.ArrayList(CaseResult) = .empty;
    var case = try makeJsonCase(arena, 1024 * 1024);
    try results.append(arena, try measure(arena, gpa, io, "json_serialize_1048576B", reps, &case, runJsonSerialize));
    try results.append(arena, try measure(arena, gpa, io, "json_parse_chat_out_1048576B", reps, &case, runJsonParse));
    // Warm-arena variants prove what reuse is worth: same workload, memory
    // recycled instead of returned to the OS, so first-touch page faults
    // disappear the way they do in a long-running server.
    try results.append(arena, try measureWarm(arena, gpa, io, "json_serialize_1048576B_warm", reps, &case, runJsonSerialize));
    try results.append(arena, try measureWarm(arena, gpa, io, "json_parse_chat_out_1048576B_warm", reps, &case, runJsonParse));
    try writeResults(out, "json", results.items);
}

const AdapterCase = struct {
    adapter: dszig.Adapter,
    view: View,
    demos: []const Record,
    inputs: Record,
    completion: []const u8,
};

fn hashMessagesAndParsed(messages: []const Message, parsed: Record) ![32]u8 {
    var digest: [32]u8 = undefined;
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    var hashed: ShaWriter = .init(&hasher);
    try std.json.Stringify.value(messages, .{}, &hashed.writer);
    if (parsed.get("answer")) |value| {
        switch (value) {
            .string => |text| {
                digestUsize(&hasher, text.len);
                hasher.update(text);
            },
            else => {},
        }
    }
    hasher.final(&digest);
    return digest;
}

fn runAdapter(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *AdapterCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    const messages = try case.adapter.format(arena, case.view, case.demos, &case.inputs);
    const parsed = try case.adapter.parse(arena, case.view, case.completion);
    measurement.finish(start);
    return hashMessagesAndParsed(messages, parsed);
}

fn makeAdapterCase(arena: Allocator, adapter: dszig.Adapter, history: usize, nested: bool) !AdapterCase {
    var input_fields: std.ArrayList(Field) = .empty;
    try input_fields.append(arena, field("question", .str, "str"));
    if (nested) try input_fields.append(arena, field("context", .json_object, "dict[str, Any]"));
    const output_fields = try arena.alloc(Field, 1);
    output_fields[0] = field("answer", .str, "str");
    const view: View = .{
        .instructions = "Answer questions.",
        .inputs = input_fields.items,
        .outputs = output_fields,
    };

    var inputs: Record = .empty;
    try inputs.put(arena, "question", .{ .string = "what color is the sky?" });
    if (nested) {
        var context: Record = .empty;
        var facts: dszig.Array = .init(arena);
        try facts.append(.{ .string = "the sky is blue" });
        try facts.append(.{ .string = "water is wet" });
        try context.put(arena, "facts", .{ .array = facts });
        try context.put(arena, "depth", .{ .integer = 3 });
        try inputs.put(arena, "context", .{ .object = context });
    }

    const demos = try arena.alloc(Record, history);
    for (demos, 0..) |*demo, index| {
        demo.* = .empty;
        const question = try std.fmt.allocPrint(arena, "demo question {d}", .{index});
        const answer = try std.fmt.allocPrint(arena, "demo answer {d}", .{index});
        try demo.put(arena, "question", .{ .string = question });
        try demo.put(arena, "answer", .{ .string = answer });
    }

    var outputs: Record = .empty;
    try outputs.put(arena, "answer", .{ .string = "blue" });
    const completion = try dszig.adapter.formatAssistant(adapter, arena, view, &outputs);
    return .{
        .adapter = adapter,
        .view = view,
        .demos = demos,
        .inputs = inputs,
        .completion = completion,
    };
}

fn repeatedText(arena: Allocator, size: usize) ![]const u8 {
    const text = try arena.alloc(u8, size);
    for (text, 0..) |*byte, index| byte.* = @intCast('a' + (index % 26));
    return text;
}

fn textRequest(arena: Allocator, text: []const u8) !Request {
    const messages = try arena.alloc(Message, 1);
    messages[0] = .{ .role = .user, .content = .{ .text = text } };
    return .{ .messages = messages };
}

const KeyCase = struct { request: Request };

fn runCacheKey(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *KeyCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    const digest = try dszig.cache.key(arena, case.request);
    measurement.finish(start);
    return digest;
}

const HitCase = struct {
    cache: *dszig.cache.CachedLM,
    request: Request,
};

const HitSweepCase = struct {
    cache: *dszig.cache.CachedLM,
    requests: []const Request,
};

fn hashTextWithLength(text: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    digestUsize(&hasher, text.len);
    hasher.update(text);
    hasher.final(&digest);
    return digest;
}

fn runCacheHit(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *HitCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    const completions = try case.cache.lm().completeResponses(arena, case.request);
    measurement.finish(start);
    try std.testing.expectEqual(@as(usize, 1), completions.len);
    return hashTextWithLength(completions[0].text orelse "");
}

fn runCacheHitSweep(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *HitSweepCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    const initial_hits = case.cache.hits;
    const initial_misses = case.cache.misses;
    var bytes: usize = 0;
    for (case.requests) |request| {
        const completions = try case.cache.lm().completeResponses(arena, request);
        try std.testing.expectEqual(@as(usize, 1), completions.len);
        const text = completions[0].text orelse "";
        bytes += text.len;
    }
    measurement.finish(start);
    return hashStoreResult(case.cache.entries.count(), case.cache.hits - initial_hits, case.cache.misses - initial_misses, bytes);
}

const StoreCase = struct {
    requests: []const Request,
    responses: []const []const u8,
    capacity: usize,
};

fn hashStoreResult(count: usize, hits: u64, misses: u64, bytes: usize) [32]u8 {
    var digest: [32]u8 = undefined;
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    digestUsize(&hasher, count);
    digestUsize(&hasher, @intCast(hits));
    digestUsize(&hasher, @intCast(misses));
    digestUsize(&hasher, bytes);
    hasher.final(&digest);
    return digest;
}

fn runCacheEvict(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *StoreCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    var scripted: dszig.lm.ScriptedLM = .{ .responses = case.responses };
    var cache: dszig.cache.CachedLM = .{ .gpa = arena, .inner = scripted.lm(), .max_entries = case.capacity };
    defer cache.deinit();
    for (case.requests) |request| {
        _ = try cache.lm().completeResponses(arena, request);
    }
    measurement.finish(start);
    return hashStoreResult(cache.entries.count(), cache.hits, cache.misses, 0);
}

fn runCacheDumpLoad(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *StoreCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    var scripted: dszig.lm.ScriptedLM = .{ .responses = case.responses };
    var cache: dszig.cache.CachedLM = .{ .gpa = arena, .inner = scripted.lm(), .max_entries = case.capacity };
    defer cache.deinit();
    for (case.requests) |request| {
        _ = try cache.lm().completeResponses(arena, request);
    }
    var bytes: std.Io.Writer.Allocating = .init(arena);
    try cache.dump(&bytes.writer);
    var loaded: dszig.cache.CachedLM = .{ .gpa = arena, .inner = scripted.lm(), .max_entries = case.capacity };
    defer loaded.deinit();
    try loaded.load(bytes.written());
    measurement.finish(start);
    var roundtrip: std.Io.Writer.Allocating = .init(arena);
    try loaded.dump(&roundtrip.writer);
    var digest: [32]u8 = undefined;
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    digestUsize(&hasher, loaded.entries.count());
    digestUsize(&hasher, @intCast(cache.hits));
    digestUsize(&hasher, @intCast(cache.misses));
    digestUsize(&hasher, bytes.written().len);
    hasher.update(bytes.written());
    digestUsize(&hasher, roundtrip.written().len);
    hasher.update(roundtrip.written());
    hasher.final(&digest);
    return digest;
}

fn makeStoreCase(arena: Allocator, count: usize, capacity: usize) !StoreCase {
    const requests = try arena.alloc(Request, count);
    const responses = try arena.alloc([]const u8, count);
    for (0..count) |index| {
        const text = try std.fmt.allocPrint(arena, "cache input {d}", .{index});
        requests[index] = try textRequest(arena, text);
        responses[index] = try std.fmt.allocPrint(arena, "cache output {d}", .{index});
    }
    return .{ .requests = requests, .responses = responses, .capacity = capacity };
}

const PersistSignature = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});
const PersistProgram = dszig.Predict(PersistSignature);

const PersistCase = struct {
    demos: []const Record,
};

fn runProgramPersist(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *PersistCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    var program: PersistProgram = .{};
    program.state.demos = case.demos;
    program.compiled = true;
    const artifact = try dszig.state.saveAlloc(arena, &program);
    var reloaded: PersistProgram = .{};
    try dszig.state.load(arena, &reloaded, artifact, .{});
    measurement.finish(start);
    const roundtrip = try dszig.state.saveAlloc(arena, &reloaded);
    var digest: [32]u8 = undefined;
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    digestUsize(&hasher, artifact.len);
    hasher.update(artifact);
    digestUsize(&hasher, roundtrip.len);
    hasher.update(roundtrip);
    digestUsize(&hasher, @intFromBool(reloaded.compiled));
    hasher.final(&digest);
    return digest;
}

fn makePersistCase(arena: Allocator, count: usize) !PersistCase {
    const demos = try arena.alloc(Record, count);
    for (demos, 0..) |*demo, index| {
        demo.* = .empty;
        try demo.put(arena, "question", .{ .string = try std.fmt.allocPrint(arena, "saved question {d}", .{index}) });
        try demo.put(arena, "answer", .{ .string = try std.fmt.allocPrint(arena, "saved answer {d}", .{index}) });
    }
    return .{ .demos = demos };
}

fn persistenceBenchmark(arena: Allocator, gpa: Allocator, io: std.Io, reps: usize, out: anytype) !void {
    var results: std.ArrayList(CaseResult) = .empty;
    for ([_]usize{ 0, 10, 100 }) |count| {
        var case = try makePersistCase(arena, count);
        const name = try std.fmt.allocPrint(arena, "program_save_load_d{d}", .{count});
        try results.append(arena, try measure(arena, gpa, io, name, reps, &case, runProgramPersist));
    }
    try writeResults(out, "persistence", results.items);
}

const parallel_count = 128;
const parallel_iterations = 65536;

const ParallelCompute = struct {
    pub const Input = struct { value: u64 };
    pub const Output = u64;

    pub fn forward(_: *const ParallelCompute, _: dszig.Context, input: Input) !Output {
        var value = input.value;
        for (0..parallel_iterations) |_| value = std.math.rotl(u64, value *% 0x9e3779b97f4a7c15 +% 17, 13);
        return value;
    }
};

fn digestU64(value: u64) [32]u8 {
    var digest: [32]u8 = undefined;
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, value, .little);
    hasher.update(&bytes);
    hasher.final(&digest);
    return digest;
}

fn ParallelBench(comptime workers: u16) type {
    return struct {
        const Pool = dszig.Parallel(u64, .{
            .workers = workers,
            .tasks = parallel_count,
            .attempts = parallel_count,
            .failures = parallel_count,
        });

        const State = struct {
            pool: Pool,
            scratch: [parallel_count]std.heap.FixedBufferAllocator,
            buffers: [parallel_count][0]u8,
            models: [parallel_count]dszig.lm.ScriptedLM,
            contexts: [parallel_count]dszig.Context,
            calls: [parallel_count]Pool.Program(ParallelCompute),
            tasks: [parallel_count]Pool.Task,
            program: ParallelCompute,
        };

        fn setup(arena: Allocator, io: std.Io) !*State {
            const state = try arena.create(State);
            try state.pool.init(io, .{});
            state.program = .{};
            for (0..parallel_count) |index| {
                state.scratch[index] = .init(&state.buffers[index]);
                state.models[index] = .{ .responses = &.{} };
                state.contexts[index] = .{ .arena = state.scratch[index].allocator(), .lm = state.models[index].lm() };
                state.calls[index] = .{
                    .program = &state.program,
                    .arguments = .{ .input = .{ .value = index } },
                    .contexts = &state.contexts,
                };
                state.tasks[index] = state.calls[index].task();
            }
            return state;
        }

        fn run(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
            _ = arena;
            const state: *State = @ptrCast(@alignCast(context));
            const start = std.Io.Clock.awake.now(measurement.io);
            const report = try state.pool.forward(&state.tasks, .{ .straggler_timeout_ns = 0 });
            measurement.finish(start);
            var checksum: u64 = 0;
            for (report.results) |slot| {
                if (slot != .value) return error.NativeParallelMismatch;
                checksum +%= slot.value.*;
            }
            return digestU64(checksum);
        }
    };
}

const SerialCase = struct {
    program: ParallelCompute = .{},
    contexts: [parallel_count]dszig.Context,
    scratch: [parallel_count]std.heap.FixedBufferAllocator,
    buffers: [parallel_count][0]u8,
    models: [parallel_count]dszig.lm.ScriptedLM,

    fn setup(arena: Allocator) !*SerialCase {
        const state = try arena.create(SerialCase);
        state.program = .{};
        for (0..parallel_count) |index| {
            state.scratch[index] = .init(&state.buffers[index]);
            state.models[index] = .{ .responses = &.{} };
            state.contexts[index] = .{ .arena = state.scratch[index].allocator(), .lm = state.models[index].lm() };
        }
        return state;
    }
};

fn runParallelSerial(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    _ = arena;
    const state: *SerialCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    var checksum: u64 = 0;
    for (0..parallel_count) |index| {
        checksum +%= try state.program.forward(state.contexts[index], .{ .value = index });
    }
    measurement.finish(start);
    return digestU64(checksum);
}

fn parallelBenchmark(arena: Allocator, gpa: Allocator, io: std.Io, reps: usize, out: anytype) !void {
    var results: std.ArrayList(CaseResult) = .empty;
    const serial = try SerialCase.setup(arena);
    try results.append(arena, try measure(arena, gpa, io, "parallel_serial", reps, serial, runParallelSerial));

    const One = ParallelBench(1);
    const Four = ParallelBench(4);
    const Sixteen = ParallelBench(16);
    const one = try One.setup(arena, io);
    defer one.pool.deinit();
    const four = try Four.setup(arena, io);
    defer four.pool.deinit();
    const sixteen = try Sixteen.setup(arena, io);
    defer sixteen.pool.deinit();
    try results.append(arena, try measure(arena, gpa, io, "parallel_workers_1", reps, one, One.run));
    try results.append(arena, try measure(arena, gpa, io, "parallel_workers_4", reps, four, Four.run));
    try results.append(arena, try measure(arena, gpa, io, "parallel_workers_16", reps, sixteen, Sixteen.run));
    try writeResults(out, "parallel", results.items);
}

const WireCase = struct {
    base_url: []const u8,
    model: []const u8,
    request: Request,
    io: std.Io,
};

fn runWire(context: *anyopaque, arena: Allocator, measurement: *Measurement) anyerror![32]u8 {
    const case: *WireCase = @ptrCast(@alignCast(context));
    const start = std.Io.Clock.awake.now(measurement.io);
    var client: std.http.Client = .{ .allocator = arena, .io = case.io };
    defer client.deinit();
    var openai: dszig.lm.OpenAI = .{
        .client = &client,
        .base_url = case.base_url,
        .api_key = "bench-key",
        .model = case.model,
        .max_response_bytes = 4 * 1024 * 1024,
    };
    const completions = try openai.lm().completeResponses(arena, case.request);
    measurement.finish(start);
    try std.testing.expectEqual(@as(usize, 1), completions.len);
    return hashTextWithLength(completions[0].text orelse "");
}

fn adapterBenchmark(arena: Allocator, gpa: Allocator, io: std.Io, reps: usize, out: anytype) !void {
    var results: std.ArrayList(CaseResult) = .empty;
    const adapters = [_]struct { name: []const u8, adapter: dszig.Adapter }{
        .{ .name = "chat", .adapter = .chat },
        .{ .name = "json", .adapter = .json },
        .{ .name = "xml", .adapter = .xml },
    };
    for (adapters) |spec| {
        for ([_]usize{ 0, 10, 100 }) |history| {
            var case = try makeAdapterCase(arena, spec.adapter, history, false);
            const name = try std.fmt.allocPrint(arena, "{s}_simple_h{d}", .{ spec.name, history });
            try results.append(arena, try measure(arena, gpa, io, name, reps, &case, runAdapter));
        }
        var case = try makeAdapterCase(arena, spec.adapter, 10, true);
        const name = try std.fmt.allocPrint(arena, "{s}_nested_h10", .{spec.name});
        try results.append(arena, try measure(arena, gpa, io, name, reps, &case, runAdapter));
    }
    try writeResults(out, "adapter", results.items);
}

fn cacheBenchmark(arena: Allocator, gpa: Allocator, io: std.Io, reps: usize, out: anytype) !void {
    var results: std.ArrayList(CaseResult) = .empty;
    for ([_]usize{ 1024, 1024 * 1024, 8 * 1024 * 1024 }) |size| {
        var case: KeyCase = .{ .request = try textRequest(arena, try repeatedText(arena, size)) };
        const name = try std.fmt.allocPrint(arena, "cache_key_{d}B", .{size});
        try results.append(arena, try measure(arena, gpa, io, name, reps, &case, runCacheKey));
    }

    const hit_request = try textRequest(arena, "steady-state hit");
    const scripted = try arena.create(dszig.lm.ScriptedLM);
    scripted.* = .{ .responses = &.{"cache hit"} };
    const hit_cache = try arena.create(dszig.cache.CachedLM);
    hit_cache.* = .{ .gpa = gpa, .inner = scripted.lm(), .max_entries = 16 };
    defer hit_cache.deinit();
    var hit_setup: std.heap.ArenaAllocator = .init(gpa);
    _ = try hit_cache.lm().completeResponses(hit_setup.allocator(), hit_request);
    hit_setup.deinit();
    var hit_case: HitCase = .{ .cache = hit_cache, .request = hit_request };
    try results.append(arena, try measure(arena, gpa, io, "cache_hit", reps, &hit_case, runCacheHit));

    const sweep_size = 4096;
    const sweep_hits = 256;
    var sweep_store = try makeStoreCase(arena, sweep_size, sweep_size);
    const sweep_scripted = try arena.create(dszig.lm.ScriptedLM);
    sweep_scripted.* = .{ .responses = sweep_store.responses };
    const sweep_cache = try arena.create(dszig.cache.CachedLM);
    sweep_cache.* = .{ .gpa = gpa, .inner = sweep_scripted.lm(), .max_entries = sweep_size };
    defer sweep_cache.deinit();
    var sweep_setup: std.heap.ArenaAllocator = .init(gpa);
    for (sweep_store.requests) |request| {
        _ = try sweep_cache.lm().completeResponses(sweep_setup.allocator(), request);
    }
    sweep_setup.deinit();
    var sweep_case: HitSweepCase = .{ .cache = sweep_cache, .requests = sweep_store.requests[0..sweep_hits] };
    try results.append(arena, try measure(arena, gpa, io, "cache_hit_sweep_4096x256", reps, &sweep_case, runCacheHitSweep));

    var evict_case = try makeStoreCase(arena, 128, 64);
    try results.append(arena, try measure(arena, gpa, io, "cache_eviction_128_to_64", reps, &evict_case, runCacheEvict));
    var dump_case = try makeStoreCase(arena, 32, 64);
    try results.append(arena, try measure(arena, gpa, io, "cache_dump_load_32", reps, &dump_case, runCacheDumpLoad));
    try writeResults(out, "cache", results.items);
}

fn wireBenchmark(arena: Allocator, gpa: Allocator, io: std.Io, base_url: []const u8, reps: usize, out: anytype) !void {
    var results: std.ArrayList(CaseResult) = .empty;
    const specs = [_]struct { input: usize, output: usize }{
        .{ .input = 1024, .output = 1024 },
        .{ .input = 8 * 1024 * 1024, .output = 1024 },
        .{ .input = 1024, .output = 1024 * 1024 },
    };
    for (specs) |spec| {
        const model = try std.fmt.allocPrint(arena, "wire-in-{d}-out-{d}", .{ spec.input, spec.output });
        var case: WireCase = .{
            .base_url = base_url,
            .model = model,
            .request = try textRequest(arena, try repeatedText(arena, spec.input)),
            .io = io,
        };
        try results.append(arena, try measure(arena, gpa, io, model, reps, &case, runWire));
        const warm_model = try std.fmt.allocPrint(arena, "{s}-warm", .{model});
        var warm_case: WireCase = .{
            .base_url = base_url,
            .model = warm_model,
            .request = case.request,
            .io = io,
        };
        try results.append(arena, try measureWarm(arena, gpa, io, warm_model, reps, &warm_case, runWire));
    }
    try writeResults(out, "wire", results.items);
}


/// Serving proof: the same adapter workload once per repetition, allocated
/// from a fresh page_allocator arena (cold: deinit returns pages to the OS,
/// so every repetition pays first-touch faults) versus a lease from a
/// statically sized `dszig.ArenaPool` (warm: slots are mapped once at
/// startup and reused). Correctness digests must match across both modes.
fn servingBenchmark(parent: Allocator, gpa: Allocator, io: std.Io, reps: usize, out: anytype) !void {
    _ = gpa;
    var results: std.ArrayList(CaseResult) = .empty;
    var case = try makeAdapterCase(parent, .chat, 10, false);

    const cold_seconds = try parent.alloc(f64, reps);
    const cold_peaks = try parent.alloc(usize, reps);
    const cold_counts = try parent.alloc(usize, reps);
    const cold_bytes = try parent.alloc(usize, reps);
    const pooled_seconds = try parent.alloc(f64, reps);
    const pooled_peaks = try parent.alloc(usize, reps);
    const pooled_counts = try parent.alloc(usize, reps);
    const pooled_bytes = try parent.alloc(usize, reps);

    var cold_meter: Meter = .{};
    var cold_counting: Counting = .{ .child = std.heap.page_allocator, .meter = &cold_meter };
    var pooled_meter: Meter = .{};
    var pool = try dszig.ArenaPool.init(std.heap.page_allocator, 16 * 1024 * 1024, 4);
    defer pool.deinit();

    var expected: [32]u8 = undefined;
    {
        var warmup_arena: std.heap.ArenaAllocator = .init(cold_counting.allocator());
        var measurement = Measurement.init(io, &cold_meter);
        expected = try runAdapter(@ptrCast(&case), warmup_arena.allocator(), &measurement);
        warmup_arena.deinit();
    }
    for (0..reps) |index| {
        cold_meter.peak = cold_meter.live;
        var arena_state: std.heap.ArenaAllocator = .init(cold_counting.allocator());
        var measurement = Measurement.init(io, &cold_meter);
        const digest = try runAdapter(@ptrCast(&case), arena_state.allocator(), &measurement);
        cold_seconds[index] = measurement.seconds;
        cold_peaks[index] = measurement.heap_peak_bytes;
        cold_counts[index] = measurement.allocation_count;
        cold_bytes[index] = measurement.allocation_bytes;
        arena_state.deinit();
        if (!std.mem.eql(u8, &expected, &digest)) return error.NonReproducibleDigest;
    }
    for (0..reps) |index| {
        pooled_meter.peak = pooled_meter.live;
        var lease = try pool.acquire(io);
        var measurement = Measurement.init(io, &pooled_meter);
        const digest = try runAdapter(@ptrCast(&case), lease.allocator(), &measurement);
        pooled_seconds[index] = measurement.seconds;
        pooled_peaks[index] = measurement.heap_peak_bytes;
        pooled_counts[index] = measurement.allocation_count;
        pooled_bytes[index] = measurement.allocation_bytes;
        lease.release(io);
        if (!std.mem.eql(u8, &expected, &digest)) return error.NonReproducibleDigest;
    }
    try results.append(parent, .{
        .name = "chat_h10_fresh_arena",
        .digest_hex = try hexDigest(parent, expected),
        .seconds = cold_seconds,
        .heap_peak_bytes = cold_peaks,
        .allocation_counts = cold_counts,
        .allocation_bytes = cold_bytes,
    });
    try results.append(parent, .{
        .name = "chat_h10_pooled_lease",
        .digest_hex = try hexDigest(parent, expected),
        .seconds = pooled_seconds,
        .heap_peak_bytes = pooled_peaks,
        .allocation_counts = pooled_counts,
        .allocation_bytes = pooled_bytes,
    });
    try writeResults(out, "serving", results.items);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 3) {
        std.log.err("usage: perf_bench adapter|cache|json|parallel|persistence|serving <reps> | perf_bench wire <base-url> <reps>", .{});
        return error.InvalidArguments;
    }
    const reps_index: usize = if (std.mem.eql(u8, args[1], "wire")) 3 else 2;
    if (args.len <= reps_index) return error.InvalidArguments;
    const reps = try std.fmt.parseInt(usize, args[reps_index], 10);
    if (reps == 0 or reps > 100) return error.InvalidArguments;
    var stdout = std.Io.File.stdout().writer(io, &.{});
    const out = &stdout.interface;
    if (std.mem.eql(u8, args[1], "adapter")) {
        try adapterBenchmark(arena, init.gpa, io, reps, out);
    } else if (std.mem.eql(u8, args[1], "cache")) {
        try cacheBenchmark(arena, init.gpa, io, reps, out);
    } else if (std.mem.eql(u8, args[1], "json")) {
        try jsonBenchmark(arena, init.gpa, io, reps, out);
    } else if (std.mem.eql(u8, args[1], "parallel")) {
        try parallelBenchmark(arena, init.gpa, io, reps, out);
    } else if (std.mem.eql(u8, args[1], "persistence")) {
        try persistenceBenchmark(arena, init.gpa, io, reps, out);
    } else if (std.mem.eql(u8, args[1], "serving")) {
        try servingBenchmark(arena, init.gpa, io, reps, out);
    } else if (std.mem.eql(u8, args[1], "wire")) {
        if (args.len != 4) return error.InvalidArguments;
        try wireBenchmark(arena, init.gpa, io, args[2], reps, out);
    } else {
        return error.InvalidArguments;
    }
}
