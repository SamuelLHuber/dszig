//! Fixed-capacity pre-warmed pool of `CodeInterpreter` instances.
//!
//! Upstream (DSPy 3.5.0): dspy/primitives/interpreter_pool.py
const std = @import("std");
const assert = std.debug.assert;
const ci = @import("code_interpreter.zig");

pub const max_pool_size: usize = 32;

/// Fixed-storage interpreter pool implementing `code_interpreter.Factory`.
/// Pre-warms `size` interpreters via `start()` and hands them out on `acquire()`.
/// When empty, `acquire()` falls back to `underlying.create()` (unstarted or
/// started on demand), matching DSPy's `InterpreterPool.__call__`.
pub const InterpreterPool = struct {
    underlying: ci.Factory,
    size: usize,
    ready: [max_pool_size]?ci.CodeInterpreter = @splat(null),
    ready_count: usize = 0,
    closed: bool = false,
    mutex: std.Io.Mutex = .init,
    io: std.Io,

    pub fn init(
        self: *InterpreterPool,
        io: std.Io,
        underlying: ci.Factory,
        size: usize,
    ) ci.CodeInterpreterError!void {
        if (size == 0 or size > max_pool_size) return error.InterpreterSetupFailed;
        self.* = .{
            .underlying = underlying,
            .size = size,
            .io = io,
        };
        self.refill();
    }

    pub fn factory(self: *InterpreterPool) ci.Factory {
        return .{
            .ptr = self,
            .create_fn = createFromPool,
            .execution_instructions_text = self.underlying.executionInstructions(),
        };
    }

    pub fn executionInstructions(self: *const InterpreterPool) []const u8 {
        return self.underlying.executionInstructions();
    }

    pub fn acquire(self: *InterpreterPool) ci.CodeInterpreterError!ci.CodeInterpreter {
        var popped: ?ci.CodeInterpreter = null;
        self.mutex.lockUncancelable(self.io);
        if (!self.closed and self.ready_count > 0) {
            self.ready_count -= 1;
            popped = self.ready[self.ready_count];
            self.ready[self.ready_count] = null;
        }
        const is_closed = self.closed;
        self.mutex.unlock(self.io);

        if (is_closed) return error.InterpreterClosed;
        self.refill();
        if (popped) |interp| return interp;
        return self.underlying.create();
    }

    pub fn refill(self: *InterpreterPool) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            const need = !self.closed and self.ready_count < self.size;
            self.mutex.unlock(self.io);
            if (!need) return;

            const interp = self.underlying.create() catch return;
            interp.start() catch {
                interp.shutdown();
                return;
            };

            self.mutex.lockUncancelable(self.io);
            if (self.closed or self.ready_count >= self.size) {
                self.mutex.unlock(self.io);
                interp.shutdown();
                return;
            }
            self.ready[self.ready_count] = interp;
            self.ready_count += 1;
            self.mutex.unlock(self.io);
        }
    }

    pub fn close(self: *InterpreterPool) void {
        var to_close: [max_pool_size]?ci.CodeInterpreter = @splat(null);
        var count: usize = 0;

        self.mutex.lockUncancelable(self.io);
        self.closed = true;
        count = self.ready_count;
        for (0..count) |i| {
            to_close[i] = self.ready[i];
            self.ready[i] = null;
        }
        self.ready_count = 0;
        self.mutex.unlock(self.io);

        for (0..count) |i| {
            if (to_close[i]) |interp| interp.shutdown();
        }
    }

    fn createFromPool(ptr: *anyopaque) ci.CodeInterpreterError!ci.CodeInterpreter {
        const self: *InterpreterPool = @ptrCast(@alignCast(ptr));
        return self.acquire();
    }
};

test "InterpreterPool pre-warms, hands out ready interpreters, refills, and closes cleanly" {
    const testing = std.testing;
    const MockFactory = struct {
        created: usize = 0,
        started: usize = 0,
        shut_down: usize = 0,

        fn factory(self: *@This()) ci.Factory {
            return .{
                .ptr = self,
                .create_fn = create,
                .execution_instructions_text = "mock-zig",
            };
        }

        fn create(ptr: *anyopaque) ci.CodeInterpreterError!ci.CodeInterpreter {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.created += 1;
            return .{
                .ptr = self,
                .start_fn = startFn,
                .execute_fn = executeFn,
                .shutdown_fn = shutdownFn,
                .execution_instructions_text = "mock-zig",
            };
        }

        fn startFn(ptr: *anyopaque) ci.CodeInterpreterError!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.started += 1;
        }

        fn executeFn(
            _: *anyopaque,
            _: std.mem.Allocator,
            _: []const u8,
            _: *const @import("value.zig").Record,
            _: ?*ci.SandboxSession,
        ) ci.CodeInterpreterError!ci.ExecuteResult {
            return .none;
        }

        fn shutdownFn(ptr: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.shut_down += 1;
        }
    };

    var mock: MockFactory = .{};
    var pool: InterpreterPool = undefined;
    try pool.init(testing.io, mock.factory(), 2);
    try testing.expectEqual(@as(usize, 2), mock.created);
    try testing.expectEqual(@as(usize, 2), mock.started);
    try testing.expectEqualStrings("mock-zig", pool.executionInstructions());

    const f = pool.factory();
    const interp = try f.create();
    // Refilled immediately after checkout
    try testing.expectEqual(@as(usize, 3), mock.created);
    try testing.expectEqual(@as(usize, 3), mock.started);
    interp.shutdown();
    try testing.expectEqual(@as(usize, 1), mock.shut_down);

    pool.close();
    // Both idle pooled interpreters shut down
    try testing.expectEqual(@as(usize, 3), mock.shut_down);
    try testing.expectError(error.InterpreterClosed, f.create());
}
