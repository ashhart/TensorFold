//! An encoder chunk's command buffers on one queue, and the wait that reports a failed buffer.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");

/// An encoder chunk's command buffers, committed in order on one queue; its open encoder is `e`.
pub const Chunk = struct {
    /// at most metal4.ring (64) buffers may be open at once; cap stays well under it.
    pub const cap = 32;
    cbs: [cap]mtl.CommandBuffer = undefined,
    /// each buffer's commit on the host clock Metal's GPU times use
    at: [cap]f64 = undefined,
    n: usize = 0,
    e: mtl.ComputeEncoder = undefined,
    live: bool = false,
    /// GPU seconds of the buffers already waited out and dropped from `cbs`
    gpu_s: f64 = 0,
    /// seconds those dropped buffers waited to start
    late_s: f64 = 0,
    /// constants the last encoded group added, the next split's size estimate
    last: usize = 0,
    prev_end: f64 = 0,
    has_prev: bool = false,

    pub fn open(ch: *Chunk, q: mtl.Queue) void {
        ch.cbs[ch.n] = q.commandBuffer();
        ch.e = ch.cbs[ch.n].compute(.concurrent);
        ch.n += 1;
        ch.live = true;
        ch.last = 0;
    }

    pub fn close(ch: *Chunk) void {
        ch.e.end();
        ch.at[ch.n - 1] = mtl.clock.seconds();
        ch.cbs[ch.n - 1].commit();
        ch.live = false;
    }

    /// The same chunk owning its buffers: Metal 3 hands them out autoreleased, so a record kept past it retains.
    pub fn keep(ch: *const Chunk) Chunk {
        var held = ch.*;
        for (held.cbs[0..held.n]) |*cb| cb.* = cb.retain();
        return held;
    }

    /// Lets go the buffers `keep` retained, once they are waited out (never one still running).
    pub fn drop(ch: *Chunk) void {
        for (ch.cbs[0..ch.n]) |cb| cb.release();
        ch.n = 0;
    }

    /// Waits out the record `sets[i]` holds, then lets it go (a failed buffer releases its `keep`ed refs too).
    pub fn settle(sets: *[2]?Chunk, i: usize) !void {
        var saved = sets[i] orelse return;
        sets[i] = null;
        defer saved.drop();
        try saved.wait();
    }

    /// Every saved record waited out and let go (an encode that failed leaves what it had running).
    pub fn settleAll(sets: *[2]?Chunk) void {
        for (0..sets.len) |i| settle(sets, i) catch |err| std.log.debug("dsv41 prompt: set {d}'s saved chunk failed ({t})", .{ i, err });
    }

    /// Every saved record let go without a wait: only for a prompt that is closing (its queue drained) or restarting.
    pub fn releaseAll(sets: *[2]?Chunk) void {
        for (sets) |*saved| {
            if (saved.*) |*ch| ch.drop();
            saved.* = null;
        }
    }

    /// Waits out every committed buffer, banks its seconds, and frees the set for reuse.
    pub fn flush(ch: *Chunk) !void {
        if (ch.n == 0) return;
        try ch.wait();
        ch.gpu_s += ch.liveGpu();
        ch.late_s += ch.liveLate();
        ch.prev_end = ch.cbs[ch.n - 1].gpuEnd();
        ch.has_prev = true;
        ch.n = 0;
        ch.last = 0;
    }

    /// The open buffer's constants bytes; 0 off Metal 4.
    pub fn used(ch: *const Chunk) usize {
        return if (ch.n == 0) 0 else ch.cbs[ch.n - 1].constantsBytes();
    }

    /// Reaps the oldest committed buffer when full so pipelined handoffs never drain the GPU.
    fn reapOldest(ch: *Chunk) !void {
        if (ch.n < cap) return;
        const cb0 = ch.cbs[0];
        try submitted(cb0);
        ch.gpu_s += cb0.gpuSeconds();
        const ready = if (ch.has_prev) @max(ch.at[0], ch.prev_end) else ch.at[0];
        ch.late_s += @max(0, cb0.gpuStart() - ready);
        ch.prev_end = cb0.gpuEnd();
        ch.has_prev = true;
        std.mem.copyForwards(mtl.CommandBuffer, ch.cbs[0 .. ch.n - 1], ch.cbs[1..ch.n]);
        std.mem.copyForwards(f64, ch.at[0 .. ch.n - 1], ch.at[1..ch.n]);
        ch.n -= 1;
    }

    /// Closes the open buffer and opens the next one, reaping the oldest when full.
    pub fn reopen(ch: *Chunk, q: mtl.Queue) !void {
        ch.close();
        try ch.reapOldest();
        ch.open(q);
    }

    /// Splits the open buffer when its constants reach the watermark.
    pub fn room(ch: *Chunk, q: mtl.Queue) !void {
        if (!ch.live or ch.n == 0) return;
        if (!crowded(ch.used(), ch.last, ch.cbs[ch.n - 1].constantsBudget())) return;
        try ch.reopen(q);
    }

    /// Records what the group that began at `mark` added, for the next split's estimate.
    pub fn spent(ch: *Chunk, mark: usize) void {
        const u = ch.used();
        // a group that began on a fresh buffer records nothing rather than underflowing
        if (u >= mark) ch.last = @max(ch.last, u - mark);
    }

    /// An encode error: the open buffer is dropped, the committed ones run out before the caller's buffers go.
    pub fn abandon(ch: *Chunk) void {
        if (ch.live) {
            ch.e.end();
            ch.n -= 1;
            ch.live = false;
        }
        for (ch.cbs[0..ch.n]) |cb| cb.wait();
    }

    /// Waits for every buffer, then reports the first failure (none still runs when the caller reuses the set).
    pub fn wait(ch: *const Chunk) !void {
        for (ch.cbs[0..ch.n]) |cb| cb.wait();
        for (ch.cbs[0..ch.n]) |cb| try submitted(cb);
    }

    pub fn gpuSeconds(ch: *const Chunk) f64 {
        return ch.gpu_s + ch.liveGpu();
    }

    /// Seconds the buffers waited to start after both their commit and the previous buffer's end.
    pub fn lateSeconds(ch: *const Chunk) f64 {
        return ch.late_s + ch.liveLate();
    }

    fn liveGpu(ch: *const Chunk) f64 {
        var t: f64 = 0;
        for (ch.cbs[0..ch.n]) |cb| t += cb.gpuSeconds();
        return t;
    }

    fn liveLate(ch: *const Chunk) f64 {
        var t: f64 = 0;
        for (ch.cbs[0..ch.n], ch.at[0..ch.n], 0..) |cb, at, k| {
            const ready = if (k == 0) (if (ch.has_prev) @max(at, ch.prev_end) else at) else @max(at, ch.cbs[k - 1].gpuEnd());
            t += @max(0, cb.gpuStart() - ready);
        }
        return t;
    }
};

/// Runs one host prep task on a background thread while Metal command buffers execute.
pub fn BgJob(comptime Arg: type, comptime work: fn (*Arg) anyerror!void) type {
    return struct {
        const Self = @This();
        arg: Arg,
        err: anyerror!void = {},
        thread: ?std.Thread = null,
        started: bool = false,

        pub fn start(self: *Self) void {
            if (self.started) return;
            self.started = true;
            self.thread = std.Thread.spawn(.{}, run, .{self}) catch {
                self.err = work(&self.arg);
                return;
            };
        }

        fn run(self: *Self) void {
            self.err = work(&self.arg);
        }

        pub fn join(self: *Self) anyerror!void {
            if (self.thread) |t| {
                t.join();
                self.thread = null;
            }
            return self.err;
        }
    };
}

comptime {
    std.debug.assert(Chunk.cap >= 2 + host.engram_host.max_layers);
}

/// Whether a buffer holding `used` constants must split before a group binding `next` more.
pub fn crowded(used: usize, next: usize, budget: usize) bool {
    if (budget == 0 or used == 0) return false;
    return used >= budget / 2 or used +| next >= budget * 7 / 8;
}

test "dsv41 metal prompt chunk: a layer's constants never reach the page cap" {
    // metal4.max_pages (32) * metal4.page_bytes (256 KiB): the cap pageAt panics at
    const budget: usize = 8192 << 10;
    const layer: usize = 1536 << 10; // one layer's constants at the default chunk

    // an empty buffer, or a build without Metal 4, never splits
    try std.testing.expect(!crowded(0, 1 << 30, budget));
    try std.testing.expect(!crowded(1 << 30, 1 << 30, 0));

    // the half-budget backstop: below it a group starts, so it may bind up to half the budget
    try std.testing.expect(!crowded(budget / 2 - 1, 0, budget));
    try std.testing.expect(crowded(budget / 2, 0, budget));
    try std.testing.expect(crowded(budget - 1, 0, budget));

    // the seven-eighths predictor: under half the budget, a group that would cross it splits
    try std.testing.expect(!crowded(budget / 2 - 1, budget * 3 / 8, budget));
    try std.testing.expect(crowded(budget / 2 - 1, budget * 3 / 8 + 1, budget));

    // the add saturates: an absurd `next` cannot wrap back under the budget and skip the split
    try std.testing.expect(crowded(budget / 2 - 1, std.math.maxInt(usize), budget));

    // 40 layers at the widest served chunk: the buffer splits, and no group starts near the cap
    var used: usize = 0;
    var last: usize = 0;
    var splits: usize = 0;
    for (0..40) |_| {
        if (crowded(used, last, budget)) {
            used = 0;
            last = 0;
            splits += 1;
        }
        try std.testing.expect(used + layer < budget);
        used += layer;
        last = layer;
    }
    try std.testing.expect(splits > 0);
}

test "dsv41 metal prompt chunk: empty-chunk totals and spent underflow guard" {
    var ch: Chunk = .{};
    // no buffer is open and none is committed, so the banked totals stand alone
    try std.testing.expectEqual(@as(usize, 0), ch.n);
    try std.testing.expectEqual(@as(f64, 0), ch.gpuSeconds());
    try std.testing.expectEqual(@as(f64, 0), ch.lateSeconds());
    try std.testing.expectEqual(@as(usize, 0), ch.used());
    // a group that began on an empty buffer records nothing rather than underflowing
    ch.spent(4096);
    try std.testing.expectEqual(@as(usize, 0), ch.last);
}

test "dsv41 metal prompt chunk: the decoder's saturated cone splits its buffer" {
    // the decoder's 20 layers at the widest cone any prompt reaches, layer k binding 255 + (19 - k) * 127 rows
    const budget: usize = 8192 << 10;
    var used: usize = 0;
    var last: usize = 0;
    var splits: usize = 0;
    var total: usize = 0;
    for (0..20) |k| {
        const rows = 255 + (19 - k) * 127;
        const group = 18 * 1024 + rows * 460; // a modelled 18 KiB a layer plus 460 bytes a row
        // no group may reach the half-budget backstop, or one could start past it
        try std.testing.expect(group < budget / 2);
        if (crowded(used, last, budget)) {
            used = 0;
            last = 0;
            splits += 1;
        }
        try std.testing.expect(used + group < budget);
        used += group;
        last = group;
        total += group;
    }
    // the cone binds more than one buffer's worth, so the split has to fire
    try std.testing.expect(total > budget);
    try std.testing.expect(splits > 0);
}

/// Waits for a committed command buffer and reports its failure.
fn submitted(cb: mtl.CommandBuffer) !void {
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("prompt command buffer failed: {s}\n", .{msg});
        return error.CommandBufferFailed;
    }
}
