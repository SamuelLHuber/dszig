//! Opt-in DSPy 3.5 compatibility. A Client borrows two disjoint, caller-owned
//! buffers. One request runs in one supervised process tree. Responses borrow
//! the receive buffer until the next invocation. Callbacks are synchronous.
const std = @import("std");
const dszig = @import("dszig");
const Io = std.Io;

pub const frame_max = 16 * 1024 * 1024;
pub const Event = enum { lm, tool, metric, history, propose };
const cb = dszig.callback;
const View = dszig.stream_status.View;
pub const Result = union(enum) { success: []const u8, failure: []const u8 };

pub const Host = struct {
    ptr: *anyopaque,
    /// Write one JSON value. An error cancels the entire invocation.
    reply: *const fn (*anyopaque, Event, []const u8, *Io.Writer) anyerror!void,
};

const supported_platform = switch (@import("builtin").os.tag) {
    .linux, .macos => true,
    else => false,
};

fn currentPid() i32 {
    return switch (@import("builtin").os.tag) {
        .linux => std.os.linux.getpid(),
        .macos => std.c.getpid(),
        else => unreachable,
    };
}

pub const Client = struct {
    io: Io,
    bundle: []const u8,
    receive: []u8,
    send: []u8,
    host: ?Host = null,
    timeout_seconds: u32 = 120,
    memory_mib: u32 = 2048,
    max_callbacks: u32 = 1024,
    callbacks: []const cb.Callback = &.{},
    parent_call_id: ?cb.CallId = null,

    pub fn run(self: Client, request: anytype) !Result {
        var writer = Io.Writer.fixed(self.send);
        try std.json.Stringify.value(request, .{ .emit_null_optional_fields = false }, &writer);
        if (@hasField(@TypeOf(request), "compile")) {
            if (request.compile) |config| {
                const name = @tagName(config.optimizer);
                const started = cb.start(self.callbacks, &.{}, self.parent_call_id, .{ .compile = .{
                    .instance = View.borrow(Compile, &config),
                    .student = View.borrow(@TypeOf(request), &request),
                    .trainset = View.borrow([]const dszig.Value, &config.trainset),
                    .trainset_len = config.trainset.len,
                    .name = name,
                    .class_name = name,
                } }) orelse return self.runJson(writer.buffered());
                var nested = self;
                nested.parent_call_id = started.id;
                const result = nested.runJson(writer.buffered()) catch |err| {
                    started.end(.{ .compile = .{ .failure = err } });
                    return err;
                };
                started.end(.{ .compile = switch (result) {
                    .success => |data| .{ .output = View.borrow([]const u8, &data) },
                    .failure => .{ .failure = error.CompileFailed },
                } });
                return result;
            }
        }
        return self.runJson(writer.buffered());
    }

    pub fn runJson(self: Client, request: []const u8) !Result {
        if (!supported_platform) return error.UnsupportedPlatform;
        try validate(request);
        if (self.timeout_seconds == 0 or self.timeout_seconds > 86400 or
            self.memory_mib < 128 or self.memory_mib > 65536) return error.InvalidLimits;
        var python: [std.fs.max_path_bytes]u8 = undefined;
        var supervisor: [std.fs.max_path_bytes]u8 = undefined;
        var seconds: [10]u8 = undefined;
        var memory: [10]u8 = undefined;
        var parent_pid: [11]u8 = undefined;
        var empty = std.heap.FixedBufferAllocator.init(&.{});
        const env = std.process.Environ.Map.init(empty.allocator());
        const io = self.io;
        var child = try std.process.spawn(io, .{
            .argv = &.{
                try std.fmt.bufPrint(&python, "{s}/bin/python3", .{self.bundle}),
                "-I",
                "-B",
                try std.fmt.bufPrint(&supervisor, "{s}/run.py", .{self.bundle}),
                try std.fmt.bufPrint(&seconds, "{d}", .{self.timeout_seconds}),
                try std.fmt.bufPrint(&memory, "{d}", .{self.memory_mib}),
                try std.fmt.bufPrint(&parent_pid, "{d}", .{currentPid()}),
            },
            .environ_map = &env,
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .ignore,
        });
        defer if (child.id) |pid| {
            // Give the supervisor a chance to join all interpreters.
            std.posix.kill(pid, .TERM) catch {};
            _ = child.wait(io) catch child.kill(io);
        };
        const input = child.stdin.?;
        try writeFrame(input, io, request);
        var reader = child.stdout.?.readerStreaming(io, self.receive[0..@min(frame_max, self.receive.len)]);
        var remaining = self.max_callbacks;
        var candidate: ?cb.Call = null;
        var evaluating = false;
        defer if (candidate) |call| call.end(.{ .compile = .{ .failure = error.CompileFailed } });
        while (true) {
            const line = reader.interface.takeSentinel('\n') catch |err| switch (err) {
                error.EndOfStream => {
                    try finish(&child, io);
                    return error.MissingResponse;
                },
                else => return err,
            };
            const split = std.mem.indexOfScalar(u8, line, '\t') orelse return error.InvalidFrame;
            const kind = line[0..split];
            const data = line[split + 1 ..];
            try validate(data);
            const ok = std.mem.eql(u8, kind, "result");
            if (ok or std.mem.eql(u8, kind, "error")) {
                if (ok and evaluating) return error.InvalidFrame;
                try finish(&child, io);
                return if (ok) .{ .success = data } else .{ .failure = data };
            }
            if (std.mem.eql(u8, kind, "scores")) {
                if (!evaluating) return error.InvalidFrame;
                if (candidate) |call| call.end(.{ .compile = .{ .output = View.borrow([]const u8, &data) } });
                candidate = null;
                evaluating = false;
                continue;
            }
            if (remaining == 0) return error.CallbackLimit;
            remaining -= 1;
            if (std.mem.eql(u8, kind, "candidate")) {
                if (evaluating) return error.InvalidFrame;
                evaluating = true;
                var buf: [4096]u8 = undefined;
                var scratch = std.heap.FixedBufferAllocator.init(&buf);
                const batch = try std.json.parseFromSliceLeaky(struct { count: usize }, scratch.allocator(), data, .{ .ignore_unknown_fields = true });
                const view = View.borrow([]const u8, &data);
                candidate = cb.start(self.callbacks, &.{}, self.parent_call_id, .{ .compile = .{
                    .instance = view,
                    .student = view,
                    .trainset = view,
                    .trainset_len = batch.count,
                    .name = "GEPA candidate",
                    .class_name = "GEPA",
                } });
                continue;
            }
            const event = std.meta.stringToEnum(Event, kind) orelse return error.InvalidFrame;
            const host = self.host orelse return error.MissingCallback;
            var writer = Io.Writer.fixed(self.send);
            const parent = if (candidate) |call| call.id else self.parent_call_id;
            const evaluation = if (event == .metric) cb.start(self.callbacks, &.{}, parent, .{ .evaluate = .{ .instance = View.borrow([]const u8, &data) } }) else null;
            errdefer if (evaluation) |call| call.end(.{ .evaluate = .{ .failure = error.CallbackFailed } });
            try host.reply(host.ptr, event, data, &writer);
            const response: []const u8 = writer.buffered();
            try validate(response);
            try writeFrame(input, io, response);
            if (evaluation) |call| call.end(.{ .evaluate = .{ .output = View.borrow([]const u8, &response) } });
        }
    }
};

/// Persistent warm worker: spawn once, serve many requests. The worker forks an
/// isolated child per request, so sequential calls pay no python import cost and
/// no state leaks. The worker ends itself after a per-request timeout (framing
/// becomes unknowable); the next call respawns transparently. Only a request
/// that never reached the worker is retried — one in flight is never duplicated.
pub const Session = struct {
    io: Io,
    bundle: []const u8,
    receive: []u8,
    send: []u8,
    host: ?Host = null,
    timeout_seconds: u32 = 300,
    memory_mib: u32 = 2048,
    max_callbacks: u32 = 1024,
    callbacks: []const cb.Callback = &.{},
    parent_call_id: ?cb.CallId = null,
    child: ?std.process.Child = null,

    pub fn close(self: *Session) void {
        const io = self.io;
        if (self.child) |*child| {
            if (child.stdin) |input| {
                input.close(io);
                child.stdin = null;
            }
            if (child.id) |pid| {
                std.posix.kill(pid, .TERM) catch {};
                _ = child.wait(io) catch child.kill(io);
            }
        }
        self.child = null;
    }

    fn spawn(self: *Session) !void {
        const io = self.io;
        var python: [std.fs.max_path_bytes]u8 = undefined;
        var supervisor: [std.fs.max_path_bytes]u8 = undefined;
        var memory: [10]u8 = undefined;
        var parent_pid: [11]u8 = undefined;
        var empty = std.heap.FixedBufferAllocator.init(&.{});
        const env = std.process.Environ.Map.init(empty.allocator());
        // The supervisor deadline covers the whole warm lifetime; per-request
        // deadlines are enforced inside the worker (see the timeout field the
        // protocol carries in each request).
        self.child = try std.process.spawn(io, .{
            .argv = &.{
                try std.fmt.bufPrint(&python, "{s}/bin/python3", .{self.bundle}),
                "-I",
                "-B",
                try std.fmt.bufPrint(&supervisor, "{s}/run.py", .{self.bundle}),
                "86400",
                try std.fmt.bufPrint(&memory, "{d}", .{self.memory_mib}),
                try std.fmt.bufPrint(&parent_pid, "{d}", .{currentPid()}),
                "warm",
            },
            .environ_map = &env,
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .ignore,
        });
    }

    /// Serve one JSON request over the warm worker. On worker death before the
    /// request bytes were accepted the worker is respawned and retried once; a
    /// request already in flight is never duplicated.
    pub fn runJson(self: *Session, request: []const u8) !Result {
        if (!supported_platform) return error.UnsupportedPlatform;
        try validate(request);
        if (self.timeout_seconds == 0 or self.timeout_seconds > 86400 or
            self.memory_mib < 128 or self.memory_mib > 65536) return error.InvalidLimits;
        if (self.child == null) try self.spawn();
        const io = self.io;
        const input = self.child.?.stdin.?;
        writeFrame(input, io, request) catch {
            // The worker never accepted this request: safe to restart once.
            self.close();
            try self.spawn();
            try writeFrame(self.child.?.stdin.?, io, request);
        };
        return self.converse();
    }

    fn converse(self: *Session) !Result {
        const io = self.io;
        const input = self.child.?.stdin.?;
        var reader = self.child.?.stdout.?.readerStreaming(io, self.receive[0..@min(frame_max, self.receive.len)]);
        var remaining = self.max_callbacks;
        var candidate: ?cb.Call = null;
        var evaluating = false;
        defer if (candidate) |call| call.end(.{ .compile = .{ .failure = error.CompileFailed } });
        while (true) {
            const line = reader.interface.takeSentinel('\n') catch |err| switch (err) {
                error.EndOfStream => {
                    // Worker ended without answering: framing is lost with it.
                    self.close();
                    return error.MissingResponse;
                },
                else => return err,
            };
            const split = std.mem.indexOfScalar(u8, line, '\t') orelse return error.InvalidFrame;
            const kind = line[0..split];
            const data = line[split + 1 ..];
            try validate(data);
            const ok = std.mem.eql(u8, kind, "result");
            if (ok or std.mem.eql(u8, kind, "error")) {
                if (ok and evaluating) return error.InvalidFrame;
                return if (ok) .{ .success = data } else .{ .failure = data };
            }
            if (std.mem.eql(u8, kind, "scores")) {
                if (!evaluating) return error.InvalidFrame;
                if (candidate) |call| call.end(.{ .compile = .{ .output = View.borrow([]const u8, &data) } });
                candidate = null;
                evaluating = false;
                continue;
            }
            if (remaining == 0) return error.CallbackLimit;
            remaining -= 1;
            if (std.mem.eql(u8, kind, "candidate")) {
                if (evaluating) return error.InvalidFrame;
                evaluating = true;
                var buf: [4096]u8 = undefined;
                var scratch = std.heap.FixedBufferAllocator.init(&buf);
                const batch = try std.json.parseFromSliceLeaky(struct { count: usize }, scratch.allocator(), data, .{ .ignore_unknown_fields = true });
                const view = View.borrow([]const u8, &data);
                candidate = cb.start(self.callbacks, &.{}, self.parent_call_id, .{ .compile = .{
                    .instance = view,
                    .student = view,
                    .trainset = view,
                    .trainset_len = batch.count,
                    .name = "GEPA candidate",
                    .class_name = "GEPA",
                } });
                continue;
            }
            const event = std.meta.stringToEnum(Event, kind) orelse return error.InvalidFrame;
            const host = self.host orelse return error.MissingCallback;
            var writer = Io.Writer.fixed(self.send);
            const parent = if (candidate) |call| call.id else self.parent_call_id;
            const evaluation = if (event == .metric) cb.start(self.callbacks, &.{}, parent, .{ .evaluate = .{ .instance = View.borrow([]const u8, &data) } }) else null;
            errdefer if (evaluation) |call| call.end(.{ .evaluate = .{ .failure = error.CallbackFailed } });
            try host.reply(host.ptr, event, data, &writer);
            const response: []const u8 = writer.buffered();
            try validate(response);
            try writeFrame(input, io, response);
            if (evaluation) |call| call.end(.{ .evaluate = .{ .output = View.borrow([]const u8, &response) } });
        }
    }
};

/// Statically sized pool of warm sessions: fixed at startup, never grows.
/// The total memory budget is `sessions` x each session's `memory_mib`,
/// enforced per worker by the supervisor. Exhaustion is explicit.
pub const Pool = struct {
    io: Io,
    bundle: []const u8,
    receive_size: usize,
    send_size: usize,
    memory_mib: u32,
    max_callbacks: u32,
    callbacks: []const cb.Callback,
    host: ?Host,
    sessions: []Session,
    buffers: []u8,
    busy: []bool,
    mutex: std.Io.Mutex = .init,

    /// `backing` must have room for `count` sessions, `count` busy flags and
    /// `count * (receive_size + send_size)` buffer bytes; nothing is
    /// allocated after init returns.
    pub fn init(
        backing: std.mem.Allocator,
        io: Io,
        bundle: []const u8,
        count: usize,
        receive_size: usize,
        send_size: usize,
        memory_mib: u32,
        max_callbacks: u32,
        callbacks: []const cb.Callback,
        host: ?Host,
    ) !Pool {
        const sessions = try backing.alloc(Session, count);
        const busy = try backing.alloc(bool, count);
        const buffers = try backing.alloc(u8, count * (receive_size + send_size));
        for (sessions, busy, 0..) |*session, *used, i| {
            session.* = .{
                .io = io,
                .bundle = bundle,
                .receive = buffers[i * (receive_size + send_size) ..][0..receive_size],
                .send = buffers[i * (receive_size + send_size) + receive_size ..][0..send_size],
                .host = host,
                .memory_mib = memory_mib,
                .max_callbacks = max_callbacks,
                .callbacks = callbacks,
            };
            used.* = false;
        }
        return .{
            .io = io,
            .bundle = bundle,
            .receive_size = receive_size,
            .send_size = send_size,
            .memory_mib = memory_mib,
            .max_callbacks = max_callbacks,
            .callbacks = callbacks,
            .host = host,
            .sessions = sessions,
            .buffers = buffers,
            .busy = busy,
        };
    }

    /// First free session, or error.PoolExhausted: the pool never grows.
    pub fn acquire(self: *Pool) error{PoolExhausted}!*Session {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (self.sessions, self.busy) |*session, *used| {
            if (!used.*) {
                used.* = true;
                return session;
            }
        }
        return error.PoolExhausted;
    }

    pub fn release(self: *Pool, session: *Session) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (self.sessions, self.busy) |*owned, *used| {
            if (owned == session) {
                used.* = false;
                return;
            }
        }
        unreachable;
    }

    /// Close every worker; call once at shutdown.
    pub fn close(self: *Pool) void {
        for (self.sessions) |*session| session.close();
    }
};

fn finish(child: *std.process.Child, io: Io) !void {
    const term = try child.wait(io);
    if (term != .exited) return error.WorkerFailed;
    switch (term.exited) {
        0 => {},
        123 => return error.MemoryLimit,
        124 => return error.Timeout,
        else => return error.WorkerFailed,
    }
}

fn validate(bytes: []const u8) !void {
    if (bytes.len == 0 or bytes.len >= frame_max or std.mem.indexOfScalar(u8, bytes, '\n') != null)
        return error.InvalidFrame;
    var buf: [4096]u8 = undefined;
    var scratch = std.heap.FixedBufferAllocator.init(&buf);
    var scanner = std.json.Scanner.initCompleteInput(scratch.allocator(), bytes);
    defer scanner.deinit();
    while (true) {
        const token = scanner.next() catch return error.InvalidFrame;
        if (token == .end_of_document) break;
        if (scanner.stackHeight() > 512) return error.InvalidFrame;
    }
}

fn writeFrame(file: Io.File, io: Io, bytes: []const u8) !void {
    try file.writeStreamingAll(io, bytes);
    try file.writeStreamingAll(io, "\n");
}

pub const Model = struct {
    model: []const u8,
    temperature: f64 = 0,
    max_tokens: u32 = 1000,
};

pub const Adapter = enum { chat, xml, json };
pub const Compile = struct {
    optimizer: enum { GEPA, BootstrapFewShot, LabeledFewShot, BootstrapFewShotWithRandomSearch, COPRO, SIMBA, MIPROv2 } = .GEPA,
    trainset: []const dszig.Value,
    valset: ?[]const dszig.Value = null,
    options: dszig.Value,
    code_proposer: bool = false,
    /// Score an explicit component map with GEPA's candidate evaluator.
    candidate: ?dszig.Value = null,
};

pub const RLM = struct {
    kind: enum { rlm } = .rlm,
    signature: []const u8,
    signature_name: ?[]const u8 = null,
    descriptions: ?dszig.Value = null,
    sandbox_types: []const []const u8 = &.{},
    instructions: ?[]const u8 = null,
    types: ?dszig.Value = null,
    history_processor: bool = false,
    acall: bool = false,
    verbose: bool = false,
    set_lm: bool = false,
    inputs: []const dszig.Value = &.{},
    tools: []const dszig.Value = &.{},
    adapter: Adapter = .chat,
    lm: ?Model = null,
    sub_lm: ?Model = null,
    reflection_lm: ?Model = null,
    max_iters: u32 = 20,
    max_llm_calls: u32 = 50,
    max_output_chars: i64 = 10000,
    state: ?dszig.Value = null,
    compile: ?Compile = null,
};

pub const Flex = struct {
    kind: enum { flex } = .flex,
    signature: []const u8,
    signature_name: ?[]const u8 = null,
    descriptions: ?dszig.Value = null,
    sandbox_types: []const []const u8 = &.{},
    instructions: ?[]const u8 = null,
    types: ?dszig.Value = null,
    set_lm: bool = false,
    reset: bool = false,
    inputs: []const dszig.Value = &.{},
    tools: []const dszig.Value = &.{},
    adapter: Adapter = .chat,
    lm: ?Model = null,
    reflection_lm: ?Model = null,
    module_src: ?[]const u8 = null,
    max_predictor_calls: u32 = 100,
    unlimited_predictors: bool = false,
    state: ?dszig.Value = null,
    compile: ?Compile = null,
};

pub const Pipeline = struct {
    kind: enum { pipeline } = .pipeline,
    signature: []const u8,
    stages: []const dszig.Value,
    inputs: []const dszig.Value = &.{},
    tools: []const dszig.Value = &.{},
    adapter: Adapter = .chat,
    lm: ?Model = null,
    reflection_lm: ?Model = null,
    state: ?dszig.Value = null,
    compile: ?Compile = null,
};

pub const PythonInterpreter = struct {
    pub const Step = struct { code: []const u8, variables: ?dszig.Value = null };
    kind: enum { interpreter } = .interpreter,
    steps: []const Step,
    tools: []const dszig.Value = &.{},
    output_fields: ?[]const dszig.Value = null,
};

/// Convenience handler for text models. Custom hosts can instead respond
/// with a serialized lm15 Response, including tool calls and media.
pub const TextHost = struct {
    task: dszig.LM,
    sub: ?dszig.LM = null,
    reflection: ?dszig.LM = null,
    scratch: []u8,
    usage_tracker: ?*dszig.UsageTracker = null,
    other: ?Host = null,

    pub fn host(self: *TextHost) Host {
        return .{ .ptr = self, .reply = reply };
    }

    fn reply(ptr: *anyopaque, event: Event, data: []const u8, writer: *Io.Writer) !void {
        const self: *TextHost = @ptrCast(@alignCast(ptr));
        if (event != .lm) {
            const delegate = self.other orelse return error.MissingCallback;
            return delegate.reply(delegate.ptr, event, data, writer);
        }
        var storage: std.heap.FixedBufferAllocator = .init(self.scratch);
        const alloc = storage.allocator();
        const payload = try std.json.parseFromSliceLeaky(dszig.Value, alloc, data, .{});
        if (payload != .object) return error.InvalidFrame;
        const role = payload.object.get("role") orelse return error.InvalidFrame;
        const raw = payload.object.get("request") orelse return error.InvalidFrame;
        if (role != .string or raw != .object) return error.InvalidFrame;
        const Role = enum { task, sub, reflection };
        const lm = switch (std.meta.stringToEnum(Role, role.string) orelse return error.InvalidFrame) {
            .task => self.task,
            .sub => self.sub orelse self.task,
            .reflection => self.reflection orelse self.task,
        };
        var request = try dszig.lm.requestFromValue(alloc, payload);
        request.usage_tracker = self.usage_tracker;
        if (raw.object.get("config")) |options| request.options = try dszig.lm.optionsFromValue(alloc, options);
        if (request.options.n != 1) return error.UnsupportedCompletionCount;
        const answer = try lm.complete(alloc, request);
        try std.json.Stringify.value(answer, .{}, writer);
    }
};

test "typed Zig requests use DSZig models, bounded buffers and balanced callbacks" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const receive = try alloc.alloc(u8, 512 * 1024);
    defer alloc.free(receive);
    const send = try alloc.alloc(u8, 128 * 1024);
    defer alloc.free(send);
    const scratch = try alloc.alloc(u8, 512 * 1024);
    defer alloc.free(scratch);

    const Observer = struct {
        starts: usize = 0,
        ends: usize = 0,

        fn onEvent(ptr: *anyopaque, event: *const cb.Event) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            switch (event.phase) {
                .start => self.starts += 1,
                .end => self.ends += 1,
            }
        }
    };
    var observer = Observer{};
    var scripted = dszig.lm.ScriptedLM{ .responses = &.{
        "[[ ## total ## ]]\n5\n\n[[ ## completed ## ]]",
        "[[ ## plan ## ]]\ncount\n\n[[ ## code ## ]]\nSUBMIT(total=text.count('a'))\n\n[[ ## completed ## ]]",
    }, .metadata = &.{
        .{ .usage = .{ .input_tokens = .{ .integer = 10 } } },
        .{ .usage = .{ .input_tokens = .{ .integer = 17 } } },
    } };
    var storage = std.heap.ArenaAllocator.init(alloc);
    defer storage.deinit();
    var accounting: dszig.usage_tracker.Storage = .{ .arena = storage.allocator(), .io = testing.io };
    var tracker: dszig.UsageTracker = undefined;
    try tracker.init(&accounting, .{ .models = 1, .entries = 2 });
    var host = TextHost{ .task = scripted.lm(), .scratch = scratch, .usage_tracker = &tracker };
    var client = Client{
        .io = testing.io,
        .bundle = "python-compat",
        .receive = receive,
        .send = send,
        .host = host.host(),
        .callbacks = &.{.{ .context = &observer, .on_event = Observer.onEvent }},
    };
    const input = try std.json.parseFromSliceLeaky(dszig.Value, storage.allocator(), "{\"text\":\"abracadabra\",\"total\":5}", .{});
    const fields = try std.json.parseFromSliceLeaky(dszig.Value, storage.allocator(), "{\"text\":\"abracadabra\"}", .{});
    const options = try std.json.parseFromSliceLeaky(dszig.Value, storage.allocator(), "{\"k\":1}", .{});
    const signature = "text -> total: int";
    const flex = try client.run(Flex{ .signature = signature, .inputs = &.{fields} });
    try testing.expect(std.mem.indexOf(u8, flex.success, "\"total\":5") != null);
    const rlm = try client.run(RLM{ .signature = signature, .inputs = &.{fields} });
    try testing.expect(std.mem.indexOf(u8, rlm.success, "\"total\":5") != null);
    try testing.expectEqual(2, scripted.index);
    const totals = try dszig.usage_tracker.Graph.toValue(storage.allocator(), try tracker.getTotalTokens(storage.allocator()));
    try testing.expectEqual(27, totals.object.get("scripted").?.object.get("prompt_tokens").?.integer);

    const repl = try client.run(PythonInterpreter{ .steps = &.{ .{ .code = "x=20" }, .{ .code = "print(x+22)" } } });
    try testing.expect(std.mem.indexOf(u8, repl.success, "42\\n") != null);
    const config = Compile{ .optimizer = .LabeledFewShot, .trainset = &.{input}, .options = options };
    const compiled = try client.run(RLM{ .signature = signature, .compile = config });
    try testing.expect(compiled == .success);
    try testing.expectEqual(1, observer.starts);
    client.max_callbacks = 0;
    try testing.expectError(error.CallbackLimit, client.run(Flex{ .signature = signature, .inputs = &.{fields} }));
    client.receive = receive[0..8];
    try testing.expectError(error.StreamTooLong, client.run(RLM{ .signature = signature, .compile = config }));
    try testing.expectEqual(2, observer.starts);
    try testing.expectEqual(observer.starts, observer.ends);
}

test "warm Session serves sequential requests byte-identical to cold invocations" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const receive = try alloc.alloc(u8, 512 * 1024);
    defer alloc.free(receive);
    const send = try alloc.alloc(u8, 128 * 1024);
    defer alloc.free(send);
    if (!supported_platform) return error.SkipZigTest;

    const Canned = struct {
        fn reply(_: *anyopaque, event: Event, _: []const u8, writer: *Io.Writer) !void {
            if (event != .lm) return error.MissingCallback;
            try writer.writeAll("\"\\n\\n[[ ## answer ## ]]\\nhello\\n\\n[[ ## completed ## ]]\\n\\n\"");
        }
        fn host(self: *@This()) Host {
            return .{ .ptr = self, .reply = reply };
        }
    };
    var canned = Canned{};
    const requests = [_][]const u8{
        "{\"kind\":\"predict\",\"signature\":\"question -> answer\",\"inputs\":[{\"question\":\"hi\"}],\"lm\":{\"model\":\"openai/x\"}}",
        "{\"kind\":\"interpreter\",\"steps\":[{\"code\":\"print(6*7)\"}]}",
    };
    var cold: [requests.len][]const u8 = undefined;
    for (requests, 0..) |request, i| {
        const client = Client{
            .io = testing.io,
            .bundle = "python-compat",
            .receive = receive,
            .send = send,
            .host = canned.host(),
        };
        cold[i] = switch (try client.runJson(request)) {
            .success => |data| try alloc.dupe(u8, data),
            .failure => return error.UnexpectedFailure,
        };
    }
    defer for (cold) |data| alloc.free(data);
    var session = Session{
        .io = testing.io,
        .bundle = "python-compat",
        .receive = receive,
        .send = send,
        .host = canned.host(),
    };
    defer session.close();
    for (requests, 0..) |request, i| {
        switch (try session.runJson(request)) {
            .success => |data| try testing.expectEqualStrings(cold[i], data),
            .failure => return error.UnexpectedFailure,
        }
    }
}

test "Pool hands out fixed sessions and reports exhaustion explicitly" {
    const testing = std.testing;
    if (!supported_platform) return error.SkipZigTest;
    var backing = std.heap.ArenaAllocator.init(testing.allocator);
    defer backing.deinit();
    var pool = try Pool.init(
        backing.allocator(),
        testing.io,
        "python-compat",
        2,
        4096,
        4096,
        256,
        16,
        &.{},
        null,
    );
    defer pool.close();
    const first = try pool.acquire();
    const second = try pool.acquire();
    try testing.expect(first != second);
    try testing.expectError(error.PoolExhausted, pool.acquire());
    pool.release(first);
    const third = try pool.acquire();
    try testing.expectEqual(first, third);
}

test "GEPA validation nests its metric under the candidate and returns the score" {
    const testing = std.testing;
    const Trace = struct {
        ids: [3]cb.CallId = undefined,
        depth: usize = 0,
        events: usize = 0,
        scored: bool = false,

        fn observe(ptr: *anyopaque, event: *const cb.Event) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            switch (event.phase) {
                .start => |start| {
                    if (self.depth == 0) {
                        std.debug.assert(event.parent_call_id == null);
                    } else {
                        std.debug.assert(event.parent_call_id.? == self.ids[self.depth - 1]);
                    }
                    if (self.depth == 1) {
                        std.debug.assert(start.compile.trainset_len == 1);
                        std.debug.assert(std.mem.eql(u8, start.compile.name, "GEPA candidate"));
                    }
                    if (self.depth == 2) std.debug.assert(start == .evaluate);
                    self.ids[self.depth] = event.call_id;
                    self.depth += 1;
                },
                .end => |end| {
                    self.depth -= 1;
                    std.debug.assert(event.call_id == self.ids[self.depth]);
                    if (self.depth == 1 and end.compile == .output) {
                        const data = end.compile.output.as([]const u8).?.*;
                        self.scored = std.mem.indexOf(u8, data, "\"scores\":[1]") != null;
                    }
                },
            }
            self.events += 1;
        }

        fn metric(_: *anyopaque, event: Event, data: []const u8, writer: *Io.Writer) !void {
            try testing.expectEqual(Event.metric, event);
            try testing.expect(std.mem.indexOf(u8, data, "\"program_trace\":") != null);
            try writer.writeAll("1");
        }
    };
    var trace = Trace{};
    var send: [64 * 1024]u8 = undefined;
    var receive: [64 * 1024]u8 = undefined;
    const client = Client{
        .io = testing.io,
        .bundle = "python-compat",
        .send = &send,
        .receive = &receive,
        .host = .{ .ptr = &trace, .reply = Trace.metric },
        .callbacks = &.{.{ .context = &trace, .on_event = Trace.observe }},
    };
    var buffer: [8192]u8 = undefined;
    var scratch = std.heap.FixedBufferAllocator.init(&buffer);
    const input = try std.json.parseFromSliceLeaky(dszig.Value, scratch.allocator(), "{\"text\":\"abc\",\"total\":3}", .{});
    const options = try std.json.parseFromSliceLeaky(dszig.Value, scratch.allocator(), "{\"max_metric_calls\":1}", .{});
    const compiled = try client.run(Flex{
        .signature = "text -> total: int",
        .module_src = "class Length(dspy.Module):\n    def forward(self, text):\n        return dspy.Prediction(total=len(text))",
        .compile = .{ .trainset = &.{input}, .options = options },
    });
    try testing.expect(compiled == .success);
    try testing.expectEqual(6, trace.events);
    try testing.expectEqual(0, trace.depth);
    try testing.expect(trace.scored);
}
