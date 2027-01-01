//! Opt-in Qwen4 KV pages: a slot's frame run, claimed whole or not at all and released on its own; unused.
const std = @import("std");
const kv = @import("core").kv_pool;

/// One slot's run: `pages` consecutive pool ids from `start`, held until releaseRun.
pub const Run = struct { start: u32, pages: usize };

/// Every paged slot's run on one pool, behind one lock: no slot sees another's claim or release half done.
pub const Runs = struct {
    pool: *kv.Pool,
    held: []?Run,
    lock: std.atomic.Mutex = .unlocked,

    /// Runs for `slots` slots on `pool`; a pool with owner classes has no run that spans them, so it is refused.
    pub fn init(gpa: std.mem.Allocator, pool: *kv.Pool, slots: usize) !Runs {
        if (pool.classes != 1 or slots == 0) return error.BadQwen4Run;
        const held = try gpa.alloc(?Run, slots);
        @memset(held, null);
        return .{ .pool = pool, .held = held };
    }

    pub fn deinit(r: *Runs, gpa: std.mem.Allocator) void {
        gpa.free(r.held);
        r.* = undefined;
    }

    fn enter(r: *Runs) void {
        while (!r.lock.tryLock()) std.Thread.yield() catch {};
    }

    /// Promise `need` pages to the empty `lease`, then claim `k` in a row; null: none free, the promise undone.
    pub fn claimRun(r: *Runs, slot: usize, lease: *kv.Lease, need: usize, k: usize) error{ BadQwen4Run, Qwen4RunHeld, LaneMemory }!?u32 {
        r.enter();
        defer r.lock.unlock();
        if (slot >= r.held.len or k == 0 or k > need or lease.promised != 0 or lease.ids.items.len != 0) return error.BadQwen4Run;
        if (r.held[slot] != null) return error.Qwen4RunHeld;
        try r.pool.promise(lease, need);
        const start = r.pool.claimRun(lease, k) orelse {
            r.pool.unpromise(lease);
            return null;
        };
        r.held[slot] = .{ .start = start, .pages = k };
        return start;
    }

    /// The slot's run goes back to the free pages; a slot without one is refused and nothing changes.
    pub fn releaseRun(r: *Runs, slot: usize) error{Qwen4RunNotHeld}!void {
        r.enter();
        defer r.lock.unlock();
        if (slot >= r.held.len) return error.Qwen4RunNotHeld;
        const run = r.held[slot] orelse return error.Qwen4RunNotHeld;
        r.pool.releaseRun(run.start, run.pages);
        r.held[slot] = null;
    }

    /// The slot's stream ended: its promise and KV pages go back; its run must be released first.
    pub fn finish(r: *Runs, slot: usize, lease: *kv.Lease) error{Qwen4RunHeld}!void {
        r.enter();
        defer r.lock.unlock();
        if (slot < r.held.len and r.held[slot] != null) return error.Qwen4RunHeld;
        r.pool.finish(lease);
    }

    /// The slot's run now, or null.
    pub fn of(r: *const Runs, slot: usize) ?Run {
        // The lock is synchronization state; reading a run remains logically const.
        const mutable: *Runs = @constCast(r);
        mutable.enter();
        defer mutable.lock.unlock();
        return if (slot < r.held.len) r.held[slot] else null;
    }
};
