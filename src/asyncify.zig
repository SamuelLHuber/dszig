//! Native Zig equivalent of DSPy's async/sync conversion helpers.
//!
//! DSPy uses Python threads, coroutines and a hidden settings worker limit.
//! DSZig exposes the same capability as explicit `std.Io` concurrency: start
//! a typed program without blocking the caller, then await or cancel the
//! returned work. Contexts used concurrently must have disjoint or externally
//! synchronized mutable resources, exactly like other native parallel calls.
const std = @import("std");
const predict = @import("predict.zig");
const Io = std.Io;

pub const Error = error{ AsyncCallBusy, AsyncCallNotStarted, AsyncCapacityExhausted, StaleAsyncJob } || Io.ConcurrentError;

fn ResultOf(comptime Program: type) type {
    const Input = Program.Input;
    return @typeInfo(@TypeOf(predict.callProgram(
        @as(*const Program, undefined),
        @as(predict.Context, undefined),
        @as(Input, undefined),
    ))).error_union.payload;
}

/// One reusable asynchronous program invocation slot. Keep the object,
/// program, input backing storage and context resources immovable until
/// `wait` or `cancel` completes.
pub fn Asyncified(comptime Program: type) type {
    const Input = Program.Input;
    const Result = ResultOf(Program);
    return struct {
        const Self = @This();
        const Phase = enum { idle, running };

        io: Io = undefined,
        future: Io.Future(anyerror!Result) = undefined,
        phase: Phase = .idle,

        pub fn start(self: *Self, io: Io, program: *Program, ctx: predict.Context, input: Input) Error!void {
            if (self.phase != .idle) return error.AsyncCallBusy;
            self.io = io;
            self.future = io.concurrent(run, .{ program, ctx, input }) catch |err| return err;
            self.phase = .running;
        }

        /// Await completion. The slot becomes reusable whether the program
        /// succeeded or failed; the program error is returned to the caller.
        pub fn wait(self: *Self) anyerror!Result {
            if (self.phase != .running) return error.AsyncCallNotStarted;
            defer self.phase = .idle;
            return self.future.await(self.io);
        }

        /// Request cancellation and join the invocation. User code performing
        /// uncancelable work must return before this does.
        pub fn cancel(self: *Self) void {
            if (self.phase != .running) return;
            defer self.phase = .idle;
            _ = self.future.cancel(self.io) catch {};
        }

        fn run(program: *Program, ctx: predict.Context, input: Input) anyerror!Result {
            return predict.callProgram(program, ctx, input);
        }
    };
}

/// A fixed-capacity pool of asynchronous invocation slots. This is the
/// explicit TigerStyle analogue of DSPy's `async_max_workers`: capacity is
/// visible at compile time and exhaustion is an immediate error rather than a
/// hidden global queue. Keep the pool immovable while jobs are active.
pub fn Runner(comptime Program: type, comptime capacity: usize) type {
    if (capacity == 0) @compileError("dszig: async Runner capacity must be positive");
    const Input = Program.Input;
    const Result = ResultOf(Program);
    return struct {
        const Self = @This();

        const Slot = struct {
            io: Io = undefined,
            future: Io.Future(anyerror!Result) = undefined,
            active: bool = false,
            generation: usize = 0,
        };

        /// A value handle for one invocation generation. If a slot is
        /// reused, this handle becomes stale instead of referring to the new
        /// invocation that happens to occupy the same memory.
        pub const Job = struct {
            slot: *Slot,
            generation: usize,

            pub fn wait(handle: Job) anyerror!Result {
                if (handle.slot.generation != handle.generation) return error.StaleAsyncJob;
                if (!handle.slot.active) return error.AsyncCallNotStarted;
                defer {
                    handle.slot.active = false;
                    handle.slot.generation +%= 1;
                }
                return handle.slot.future.await(handle.slot.io);
            }

            pub fn cancel(handle: Job) Error!void {
                if (handle.slot.generation != handle.generation) return error.StaleAsyncJob;
                if (!handle.slot.active) return error.AsyncCallNotStarted;
                defer {
                    handle.slot.active = false;
                    handle.slot.generation +%= 1;
                }
                _ = handle.slot.future.cancel(handle.slot.io) catch {};
            }
        };

        jobs: [capacity]Slot = undefined,
        initialized: bool = false,

        fn initialize(self: *Self) void {
            if (self.initialized) return;
            for (&self.jobs) |*job| job.* = .{};
            self.initialized = true;
        }

        pub fn start(self: *Self, io: Io, program: *Program, ctx: predict.Context, input: Input) Error!Job {
            self.initialize();
            for (&self.jobs) |*job| {
                if (job.active) continue;
                job.io = io;
                job.future = io.concurrent(run, .{ program, ctx, input }) catch |err| return err;
                job.active = true;
                return .{ .slot = job, .generation = job.generation };
            }
            return error.AsyncCapacityExhausted;
        }

        fn run(program: *Program, ctx: predict.Context, input: Input) anyerror!Result {
            return predict.callProgram(program, ctx, input);
        }
    };
}

/// Synchronous façade over the native asynchronous invocation. Zig programs
/// are not async-colored like Python functions; this helper preserves the
/// semantic mapping of `dspy.syncify` by driving the concurrent unit to
/// completion before returning its ordinary typed result.
pub fn syncify(io: Io, program: anytype, ctx: predict.Context, input: anytype) !@typeInfo(@TypeOf(predict.callProgram(program, ctx, input))).error_union.payload {
    const Program = switch (@typeInfo(@TypeOf(program))) {
        .pointer => |pointer| pointer.child,
        else => @compileError("dszig: syncify expects a program pointer"),
    };
    var task: Asyncified(Program) = .{};
    try task.start(io, program, ctx, input);
    return task.wait();
}

test "asyncified programs overlap and preserve typed results" {
    const Probe = struct {
        pub const Input = u64;
        io: Io,
        active: *std.atomic.Value(u8),
        max_active: *std.atomic.Value(u8),

        pub const Output = struct { value: u64 };

        pub fn forward(self: *const @This(), _: predict.Context, input: Input) !Output {
            const current = self.active.fetchAdd(1, .acq_rel) + 1;
            _ = self.max_active.fetchMax(current, .acq_rel);
            defer _ = self.active.fetchSub(1, .acq_rel);
            var spins: usize = 0;
            while (self.active.load(.acquire) < 2 and spins < 200) : (spins += 1) {
                try std.Io.sleep(self.io, .fromMilliseconds(1), .awake);
            }
            return .{ .value = input * 2 };
        }
    };

    var active: std.atomic.Value(u8) = .init(0);
    var max_active: std.atomic.Value(u8) = .init(0);
    const io = std.testing.io;
    var probe: Probe = .{ .io = io, .active = &active, .max_active = &max_active };

    var first_buffer: [1024]u8 = undefined;
    var second_buffer: [1024]u8 = undefined;
    var first_fixed: std.heap.FixedBufferAllocator = .init(&first_buffer);
    var second_fixed: std.heap.FixedBufferAllocator = .init(&second_buffer);
    const first_ctx: predict.Context = .{ .arena = first_fixed.allocator() };
    const second_ctx: predict.Context = .{ .arena = second_fixed.allocator() };

    var first: Asyncified(Probe) = .{};
    var second: Asyncified(Probe) = .{};
    try first.start(io, &probe, first_ctx, 3);
    try second.start(io, &probe, second_ctx, 4);
    const first_result = try first.wait();
    const second_result = try second.wait();
    try std.testing.expectEqual(@as(u8, 2), max_active.load(.acquire));
    try std.testing.expectEqual(@as(u64, 6), first_result.fields().value);
    try std.testing.expectEqual(@as(u64, 8), second_result.fields().value);
}

test "syncify drives native async execution to a typed result" {
    const Probe = struct {
        pub const Input = u64;
        pub const Output = struct { value: u64 };

        pub fn forward(_: *const @This(), _: predict.Context, input: Input) !Output {
            return .{ .value = input + 1 };
        }
    };
    var probe: Probe = .{};
    var buffer: [1024]u8 = undefined;
    var fixed: std.heap.FixedBufferAllocator = .init(&buffer);
    const result = try syncify(std.testing.io, &probe, .{ .arena = fixed.allocator() }, 41);
    try std.testing.expectEqual(@as(u64, 42), result.fields().value);
}

test "fixed capacity async runner overlaps independent calls and reports exhaustion" {
    const Probe = struct {
        pub const Input = u64;
        pub const Output = struct { value: u64 };
        io: Io,
        active: *std.atomic.Value(u8),
        max_active: *std.atomic.Value(u8),

        pub fn forward(self: *const @This(), _: predict.Context, input: Input) !Output {
            const current = self.active.fetchAdd(1, .acq_rel) + 1;
            _ = self.max_active.fetchMax(current, .acq_rel);
            defer _ = self.active.fetchSub(1, .acq_rel);
            try std.Io.sleep(self.io, .fromMilliseconds(5), .awake);
            return .{ .value = input * 3 };
        }
    };

    const io = std.testing.io;
    var active: std.atomic.Value(u8) = .init(0);
    var max_active: std.atomic.Value(u8) = .init(0);
    var probe: Probe = .{ .io = io, .active = &active, .max_active = &max_active };
    var runner: Runner(Probe, 2) = .{};
    var first_buffer: [1024]u8 = undefined;
    var second_buffer: [1024]u8 = undefined;
    var first_fixed: std.heap.FixedBufferAllocator = .init(&first_buffer);
    var second_fixed: std.heap.FixedBufferAllocator = .init(&second_buffer);
    const first = try runner.start(io, &probe, .{ .arena = first_fixed.allocator() }, 2);
    const second = try runner.start(io, &probe, .{ .arena = second_fixed.allocator() }, 3);
    try std.testing.expectError(error.AsyncCapacityExhausted, runner.start(io, &probe, .{ .arena = first_fixed.allocator() }, 4));
    try std.testing.expectEqual(@as(u64, 6), (try first.wait()).fields().value);
    try std.testing.expectEqual(@as(u64, 9), (try second.wait()).fields().value);
    try std.testing.expectEqual(@as(u8, 2), max_active.load(.acquire));
}

test "reused async runner slots reject stale job handles" {
    const Probe = struct {
        pub const Input = u64;
        pub const Output = struct { value: u64 };
        io: Io,

        pub fn forward(self: *const @This(), _: predict.Context, input: Input) !Output {
            try std.Io.sleep(self.io, .fromMilliseconds(5), .awake);
            return .{ .value = input };
        }
    };

    const io = std.testing.io;
    var probe: Probe = .{ .io = io };
    var runner: Runner(Probe, 1) = .{};
    var first_buffer: [1024]u8 = undefined;
    var second_buffer: [1024]u8 = undefined;
    var first_fixed: std.heap.FixedBufferAllocator = .init(&first_buffer);
    var second_fixed: std.heap.FixedBufferAllocator = .init(&second_buffer);

    const stale = try runner.start(io, &probe, .{ .arena = first_fixed.allocator() }, 2);
    try std.testing.expectEqual(@as(u64, 2), (try stale.wait()).fields().value);
    const replacement = try runner.start(io, &probe, .{ .arena = second_fixed.allocator() }, 3);
    try std.testing.expectError(error.StaleAsyncJob, stale.wait());
    try std.testing.expectError(error.StaleAsyncJob, stale.cancel());
    try replacement.cancel();
}
