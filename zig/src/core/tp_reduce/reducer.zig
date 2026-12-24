//! The pipelined TP reduce: rank chunks arrive in any order across a window of slots chunks, publish in order.
const std = @import("std");
const schedule = @import("schedule.zig");
const accumulator = @import("accumulator.zig");

pub const Error = error{ InvalidChunk, Backpressure, Published } || accumulator.Error;

pub const Reducer = struct {
    sched: schedule.Schedule,
    accs: []accumulator.Accumulator, // one a slot
    owner: []?u32, // the chunk a slot holds, if any
    out: []u8,
    next: u32 = 0, // the next chunk to publish; every lower one is in out
    held_most: u32 = 0, // the most chunks held at once, for the backpressure bound

    pub fn init(gpa: std.mem.Allocator, sched: schedule.Schedule, out: []u8) !Reducer {
        if (out.len != sched.tensorBytes()) return error.WrongLength;
        const slots = sched.cfg.slots;
        const accs = try gpa.alloc(accumulator.Accumulator, slots);
        errdefer gpa.free(accs);
        var made: usize = 0;
        errdefer for (accs[0..made]) |*a| a.deinit(gpa);
        const cap: usize = @intCast(@min(sched.chunk_elems, sched.cfg.elems));
        const Acc = accumulator.Accumulator;
        while (made < slots) : (made += 1) accs[made] = try Acc.init(gpa, sched.cfg.world, sched.cfg.elem, cap);
        const owner = try gpa.alloc(?u32, slots);
        @memset(owner, null);
        return .{ .sched = sched, .accs = accs, .owner = owner, .out = out };
    }

    pub fn deinit(r: *Reducer, gpa: std.mem.Allocator) void {
        for (r.accs) |*a| a.deinit(gpa);
        gpa.free(r.accs);
        gpa.free(r.owner);
    }

    fn held(r: *const Reducer) u32 {
        var n: u32 = 0;
        for (r.owner) |o| n += @intFromBool(o != null);
        return n;
    }

    /// Rank `rank`'s bytes of chunk `index`; Backpressure when it is slots or more past the next to publish.
    pub fn arrive(r: *Reducer, index: u32, rank: usize, bytes: []const u8) Error!void {
        if (index >= r.sched.chunks) return error.InvalidChunk;
        if (index < r.next) return error.Published;
        if (index - r.next >= r.sched.cfg.slots) return error.Backpressure;
        const slot = r.sched.slotOf(index);
        if (r.owner[slot] != index) {
            std.debug.assert(r.owner[slot] == null); // the window keeps chunks sharing a slot apart
            try r.accs[slot].reset(@intCast(r.sched.chunk(index).elems));
            r.owner[slot] = index;
            r.held_most = @max(r.held_most, r.held());
        }
        try r.accs[slot].arrive(rank, bytes);
    }

    /// Publishes every complete chunk from the next one on, in chunk order; returns how many.
    pub fn publish(r: *Reducer) Error!u32 {
        var n: u32 = 0;
        while (r.next < r.sched.chunks) {
            const slot = r.sched.slotOf(r.next);
            if (r.owner[slot] != r.next or !r.accs[slot].complete()) break;
            const c = r.sched.chunk(r.next);
            try r.accs[slot].commit(r.out[@intCast(c.offset)..][0..@intCast(c.bytes)]);
            r.owner[slot] = null;
            r.next += 1;
            n += 1;
        }
        return n;
    }

    /// Every chunk is published.
    pub fn done(r: *const Reducer) bool {
        return r.next == r.sched.chunks;
    }
};
