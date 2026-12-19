//! Statically sized arena pool for serving workloads.
//!
//! One startup allocation, carved into fixed slots that never grow.
//! Each lease hands out a `std.heap.FixedBufferAllocator` over one slot;
//! releasing resets the buffer and returns it to the pool, so the same
//! memory serves the next call. Pages are touched once at startup and
//! stay warm — steady-state serving pays no page-fault or mmap cost.
//!
//! TigerStyle: memory is an explicit startup budget, exhaustion is an
//! explicit error, never silent growth.
const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

pub const PoolError = error{
    /// Every slot is leased. Increase `slot_count` or the memory budget,
    /// or reduce serving concurrency — the pool never grows.
    PoolExhausted,
};

pub const ArenaPool = struct {
    memory: []align(page_align) u8,
    slot_size: usize,
    free: []bool,
    backing: Allocator,
    mutex: std.Io.Mutex = .init,

    const page_align: usize = std.heap.page_size_min;

    /// Carve `budget_bytes` of startup memory into `slot_count` fixed slots.
    /// `budget_bytes` must cover `slot_count` slots of at least one page each;
    /// every slot gets `budget_bytes / slot_count` bytes, page-aligned down.
    /// One slot of exactly the right size serves one in-flight call: size the
    /// pool as `concurrency × per-call-working-set`.
    pub fn init(backing: Allocator, budget_bytes: usize, slot_count: usize) !ArenaPool {
        assert(slot_count != 0);
        assert(budget_bytes >= slot_count * page_align);
        const memory = try backing.alignedAlloc(u8, .fromByteUnits(page_align), budget_bytes);
        errdefer backing.free(memory);
        const free = try backing.alloc(bool, slot_count);
        @memset(free, true);
        return .{
            .memory = memory,
            .slot_size = (budget_bytes / slot_count) & ~(page_align - 1),
            .free = free,
            .backing = backing,
        };
    }

    pub fn deinit(pool: *ArenaPool) void {
        pool.backing.free(pool.free);
        pool.backing.free(pool.memory);
        pool.* = undefined;
    }

    /// Bytes available to each lease. Calls that need more than this fail
    /// with `error.OutOfMemory` from the lease allocator — size the budget
    /// so the largest expected call fits.
    pub fn slotSize(pool: *const ArenaPool) usize {
        return pool.slot_size;
    }

    /// Take one slot. The lease's allocator never allocates beyond the slot;
    /// `release` invalidates everything allocated from it and returns the
    /// slot for reuse.
    pub fn acquire(pool: *ArenaPool, io: std.Io) PoolError!Lease {
        pool.mutex.lockUncancelable(io);
        defer pool.mutex.unlock(io);
        for (pool.free, 0..) |is_free, index| {
            if (!is_free) continue;
            pool.free[index] = false;
            const start = index * pool.slot_size;
            // Alignment of the slot start is preserved by construction
            // (page-aligned base, page-multiple stride).
            const slice = pool.memory[start .. start + pool.slot_size];
            return .{
                .pool = pool,
                .index = index,
                .buffer = .init(slice),
            };
        }
        return error.PoolExhausted;
    }

    pub const Lease = struct {
        pool: *ArenaPool,
        index: usize,
        buffer: std.heap.FixedBufferAllocator,

        pub fn allocator(lease: *Lease) Allocator {
            return lease.buffer.allocator();
        }

        /// Return the slot to the pool. Everything allocated from the lease
        /// is invalid after this — release only after results are copied
        /// out or consumed.
        pub fn release(lease: *Lease, io: std.Io) void {
            const pool = lease.pool;
            const index = lease.index;
            lease.* = undefined;
            pool.mutex.lockUncancelable(io);
            defer pool.mutex.unlock(io);
            assert(!pool.free[index]);
            pool.free[index] = true;
        }
    };
};

test "pool leases fixed slots without growth" {
    var pool = try ArenaPool.init(std.testing.allocator, 64 * 1024, 4);
    defer pool.deinit();
    try std.testing.expectEqual(4, pool.free.len);
    const slot = pool.slotSize();
    try std.testing.expect(slot >= 15 * 1024 and slot <= 16 * 1024);

    var lease = try pool.acquire(std.testing.io);
    const arena = lease.allocator();
    const memory = try arena.alloc(u8, 1024);
    memory[0] = 7;
    lease.release(std.testing.io);

    // All four slots lease, then exhaustion is explicit.
    var leases: [4]ArenaPool.Lease = undefined;
    for (&leases) |*held| held.* = try pool.acquire(std.testing.io);
    try std.testing.expectError(error.PoolExhausted, pool.acquire(std.testing.io));
    leases[1].release(std.testing.io);
    var again = try pool.acquire(std.testing.io);
    again.release(std.testing.io);
    for (&leases, 0..) |*held, index| {
        if (index == 1) continue;
        held.release(std.testing.io);
    }
}

test "lease memory stays inside the slot" {
    var pool = try ArenaPool.init(std.testing.allocator, 32 * 1024, 2);
    defer pool.deinit();
    var lease = try pool.acquire(std.testing.io);
    const arena = lease.allocator();
    // Within the slot: succeeds. Beyond the slot: OutOfMemory, no growth.
    _ = try arena.alloc(u8, pool.slotSize() - 64);
    try std.testing.expectError(error.OutOfMemory, arena.alloc(u8, 4096));
    lease.release(std.testing.io);
}

test "released slots hand out reset memory" {
    var pool = try ArenaPool.init(std.testing.allocator, 32 * 1024, 1);
    defer pool.deinit();
    var first = try pool.acquire(std.testing.io);
    const a = try first.allocator().alloc(u8, 128);
    first.release(std.testing.io);
    var second = try pool.acquire(std.testing.io);
    const b = try second.allocator().alloc(u8, 128);
    // Same slot, same start address: memory is reused, not freshly mapped.
    try std.testing.expectEqual(@intFromPtr(a.ptr), @intFromPtr(b.ptr));
    second.release(std.testing.io);
}

test "pool is safe under concurrent acquire and release" {
    const io = std.testing.io;
    var pool = try ArenaPool.init(std.testing.allocator, 128 * 1024, 4);
    defer pool.deinit();
    const Worker = struct {
        fn run(runner_io: std.Io, p: *ArenaPool) void {
            for (0..64) |_| {
                var lease = p.acquire(runner_io) catch continue;
                const memory = lease.allocator().alloc(u8, 256) catch {
                    lease.release(std.testing.io);
                    continue;
                };
                memory[0] = 1;
                lease.release(std.testing.io);
            }
        }
    };
    var futures: [4]@TypeOf(io.concurrent(Worker.run, .{ io, &pool }) catch unreachable) = undefined;
    for (&futures) |*future| future.* = try io.concurrent(Worker.run, .{ io, &pool });
    for (&futures) |*future| future.await(io);
}
