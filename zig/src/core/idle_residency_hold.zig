//! Idle residency hold: weight sets stay resident across short idle gaps, inside a bounded window and memory watermark.
const std = @import("std");

/// The longest hold window TF_METAL_IDLE_RESIDENCY_HOLD accepts, in milliseconds.
pub const max_hold_ms: u32 = 600_000;

pub const Options = struct {
    /// How long an idle set stays resident after its last lease returns.
    hold_ms: u32,
    /// Free bytes below this evict every idle set at once; a request must leave at least this much free.
    watermark_bytes: u64,
    /// The most idle bytes held at once; the oldest idle sets go first past it.
    max_held_bytes: u64 = std.math.maxInt(u64),
};

pub const Error = error{
    BadOptions,
    DuplicateSet,
    UnknownSet,
    ShutDown,
    ResidentFailed,
    ReleaseFailed,
    LayoutChanged,
    NotBorrowed,
    Borrowed,
    ClockWentBack,
    Overflow,
    WouldOom,
    OutOfMemory,
};

/// released: not resident. active: leased. held: resident and idle until its deadline. stuck: a release failed.
pub const State = enum { released, active, held, stuck };

pub const Lease = struct { id: u64, set: usize };

pub const Stats = struct {
    hits: usize = 0,
    colds: usize = 0,
    expired: usize = 0,
    pressured: usize = 0,
    capped: usize = 0,
    reclaimed: usize = 0,
    release_failures: usize = 0,
};

/// `B` makes a set resident (`resident`), ends its residency (`release`) and reports its buffers' layout fingerprint.
pub fn Hold(comptime B: type) type {
    return struct {
        gpa: std.mem.Allocator,
        backend: B,
        o: Options,
        entries: std.ArrayList(Entry) = .empty,
        leases: std.AutoHashMapUnmanaged(u64, usize) = .empty,
        next_lease: u64 = 1,
        now: u64 = 0,
        closed: bool = false,
        stats: Stats = .{},
        const Self = @This();

        const Entry = struct {
            set: B.Set,
            bytes: u64,
            layout: u64,
            state: State = .released,
            borrows: usize = 0,
            idle_since: u64 = 0,
            deadline: u64 = 0,
            /// A refused cold request may have committed any part of the set: reclaim credits it nothing.
            partial: bool = false,
        };

        pub fn init(gpa: std.mem.Allocator, backend: B, o: Options) Error!Self {
            if (o.hold_ms == 0 or o.hold_ms > max_hold_ms or o.max_held_bytes == 0) return error.BadOptions;
            return .{ .gpa = gpa, .backend = backend, .o = o };
        }

        /// Frees the books only: `shutdown` must have released every set first.
        pub fn deinit(h: *Self) void {
            h.entries.deinit(h.gpa);
            h.leases.deinit(h.gpa);
            h.* = undefined;
        }

        /// A set the hold tracks from now on, not yet resident; its buffer layout is recorded and never may change.
        pub fn register(h: *Self, set: B.Set, bytes: u64) Error!usize {
            if (h.closed) return error.ShutDown;
            const layout = h.backend.layout(set);
            for (h.entries.items) |e| if (e.layout == layout) return error.DuplicateSet;
            try h.entries.append(h.gpa, .{ .set = set, .bytes = bytes, .layout = layout });
            return h.entries.items.len - 1;
        }

        fn advance(h: *Self, now: u64) Error!void {
            if (now < h.now) return error.ClockWentBack;
            h.now = now;
        }

        /// A lease on a resident set: a held set is reused as it is; a released or stuck one is made resident first.
        pub fn acquire(h: *Self, index: usize, now: u64) Error!Lease {
            if (h.closed) return error.ShutDown;
            if (index >= h.entries.items.len) return error.UnknownSet;
            _ = std.math.add(u64, now, h.o.hold_ms) catch return error.Overflow;
            try h.advance(now);
            const e = &h.entries.items[index];
            if (h.backend.layout(e.set) != e.layout) return error.LayoutChanged;
            const id = h.next_lease;
            try h.leases.ensureUnusedCapacity(h.gpa, 1);
            switch (e.state) {
                .released, .stuck => {
                    if (!h.backend.resident(e.set)) {
                        e.state = .stuck; // owned until a release proves it empty: tick, reclaim and shutdown retry it
                        e.partial = true;
                        h.evict(index) catch {};
                        return error.ResidentFailed;
                    }
                    e.partial = false;
                    h.stats.colds += 1;
                },
                .held => h.stats.hits += 1,
                .active => {},
            }
            h.leases.putAssumeCapacity(id, index);
            h.next_lease += 1;
            e.state = .active;
            e.borrows += 1;
            return .{ .id = id, .set = index };
        }

        /// Returns a lease: the set's last one starts its hold window; past the idle cap the oldest held sets end.
        pub fn giveBack(h: *Self, lease: Lease, now: u64) Error!void {
            const kv = h.leases.fetchRemove(lease.id) orelse return error.NotBorrowed;
            if (kv.value != lease.set) {
                h.leases.putAssumeCapacity(kv.key, kv.value);
                return error.NotBorrowed;
            }
            const e = &h.entries.items[lease.set];
            e.borrows -= 1;
            if (e.borrows > 0) return;
            h.advance(now) catch |err| {
                e.borrows += 1;
                h.leases.putAssumeCapacity(kv.key, kv.value);
                return err;
            };
            const deadline = std.math.add(u64, now, h.o.hold_ms) catch {
                e.borrows += 1;
                h.leases.putAssumeCapacity(kv.key, kv.value);
                return error.Overflow;
            };
            e.state = .held;
            e.idle_since = now;
            e.deadline = deadline;
            while (h.idleBytes() > h.o.max_held_bytes) {
                const oldest = h.oldestHeld() orelse break;
                h.evict(oldest) catch continue; // now stuck: the next tick retries it
                h.stats.capped += 1;
            }
        }

        /// The periodic check: expired holds end, and free memory under the watermark ends every hold at once.
        pub fn tick(h: *Self, now: u64, free_bytes: u64) Error!void {
            try h.advance(now);
            const pressure = free_bytes < h.o.watermark_bytes;
            var failed = false;
            for (h.entries.items, 0..) |e, i| {
                const due = switch (e.state) {
                    .held => pressure or e.deadline <= now,
                    .stuck => true,
                    .released, .active => false,
                };
                if (!due) continue;
                h.evict(i) catch {
                    failed = true;
                    continue;
                };
                if (e.state == .held) {
                    if (pressure) h.stats.pressured += 1 else h.stats.expired += 1;
                }
            }
            if (failed) return error.ReleaseFailed;
        }

        /// Room for a request needing `need` bytes: idle sets end oldest first; none ends unless all of them would do.
        pub fn reclaim(h: *Self, need: u64, free_bytes: u64) Error!void {
            const want = std.math.add(u64, need, h.o.watermark_bytes) catch return error.Overflow;
            if (free_bytes >= want) return;
            var sure: u64 = 0;
            for (h.entries.items) |e| if (e.state == .held or (e.state == .stuck and !e.partial)) {
                sure +|= e.bytes;
            };
            const could = std.math.add(u64, free_bytes, sure) catch std.math.maxInt(u64);
            if (could < want) return error.WouldOom;
            var have = free_bytes;
            for (h.entries.items, 0..) |e, i| if (e.state == .stuck) {
                h.evict(i) catch continue;
                h.stats.reclaimed += 1;
                if (!e.partial) have +|= e.bytes;
            };
            while (have < want) {
                const oldest = h.oldestHeld() orelse return error.WouldOom;
                const bytes = h.entries.items[oldest].bytes;
                h.evict(oldest) catch continue;
                h.stats.reclaimed += 1;
                have +|= bytes;
            }
        }

        /// Ends every residency: refused while any lease is out; a failed release keeps that set owned for a retry.
        pub fn shutdown(h: *Self) Error!void {
            if (h.leases.count() != 0) return error.Borrowed;
            var failed = false;
            for (h.entries.items, 0..) |e, i| {
                if (e.state == .released) continue;
                h.evict(i) catch {
                    failed = true;
                };
            }
            if (failed) return error.ReleaseFailed;
            h.closed = true;
        }

        /// Bytes resident without a lease: held and stuck sets, a partial one at its full size.
        pub fn idleBytes(h: *const Self) u64 {
            var n: u64 = 0;
            for (h.entries.items) |e| if (e.state == .held or e.state == .stuck) {
                n +|= e.bytes;
            };
            return n;
        }

        /// Bytes resident at all, leased or idle.
        pub fn residentBytes(h: *const Self) u64 {
            var n: u64 = 0;
            for (h.entries.items) |e| if (e.state != .released) {
                n +|= e.bytes;
            };
            return n;
        }

        pub fn state(h: *const Self, index: usize) State {
            return h.entries.items[index].state;
        }

        /// The held set that went idle first, the lowest index on a tie: eviction order never depends on timing noise.
        fn oldestHeld(h: *const Self) ?usize {
            var best: ?usize = null;
            for (h.entries.items, 0..) |e, i| {
                if (e.state != .held) continue;
                if (best == null or e.idle_since < h.entries.items[best.?].idle_since) best = i;
            }
            return best;
        }

        /// Ends one idle set's residency; a leased set is never touched, and a failed release leaves it stuck.
        fn evict(h: *Self, index: usize) Error!void {
            const e = &h.entries.items[index];
            if (e.borrows != 0 or e.state == .active) return error.Borrowed;
            if (e.state == .released) return;
            if (!h.backend.release(e.set)) {
                e.state = .stuck;
                h.stats.release_failures += 1;
                return error.ReleaseFailed;
            }
            e.state = .released;
        }
    };
}
