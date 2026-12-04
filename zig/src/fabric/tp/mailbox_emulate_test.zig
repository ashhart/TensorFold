// ! The mailbox protocol on the CPU: threads stand in for 2 to 8 ranks over one region laid out by mailbox_layout.zi...
const std = @import("std");
const layout = @import("mailbox_layout.zig");
const reference = @import("reference.zig");
const Layout = layout.Layout;

test {
    _ = layout;
    _ = reference;
}

/// The kernels' block size: a block owns the grid-stride packs whose place in the stride falls in its threads.
const threads = 512;
/// The kernel's control words: [0] abort, a failure record a rank at 16 + 8 r (failed, seq, seen, block, why, us, fr...
const ctrl_rank = 16;

const Mode = enum { gather, sum_f32, sum_bf16 };

const Region = struct {
    l: Layout,
    mem: []align(4096) u8,

    fn init(gpa: std.mem.Allocator, world: u32, shard_bytes: usize) !Region {
        return initLL(gpa, world, shard_bytes, 0);
    }

    /// With LL slots for calls of at most `ll_max` bytes (two ranks).
    fn initLL(gpa: std.mem.Allocator, world: u32, shard_bytes: usize, ll_max: usize) !Region {
        const l = try Layout.initLL(world, shard_bytes, ll_max);
        const mem = try gpa.alignedAlloc(u8, .fromByteUnits(4096), l.len());
        @memset(mem, 0);
        return .{ .l = l, .mem = mem };
    }

    /// With LL slots (calls of at most `ll_max` bytes) and the copy-engine slot, two ranks.
    fn initFull(gpa: std.mem.Allocator, world: u32, shard_bytes: usize, ll_max: usize) !Region {
        const l = try Layout.initFull(world, shard_bytes, ll_max, true);
        const mem = try gpa.alignedAlloc(u8, .fromByteUnits(4096), l.len());
        @memset(mem, 0);
        return .{ .l = l, .mem = mem };
    }

    fn deinit(r: *Region, gpa: std.mem.Allocator) void {
        gpa.free(r.mem);
    }

    fn word(r: *const Region, byte: usize) *u32 {
        return @ptrCast(@alignCast(r.mem[byte..].ptr));
    }

    fn ctrl(r: *const Region, i: usize) *u32 {
        return r.word(4 * i);
    }

    fn ll(r: *const Region, byte: usize) *u64 {
        return @ptrCast(@alignCast(r.mem[byte..].ptr));
    }
};

/// Whether 16-byte pack `p` is block `b`'s in a grid of `blocks` (the kernel's `index`/`stride` loop).
fn owns(p: usize, b: usize, blocks: usize) bool {
    return (p % (blocks * threads)) / threads == b;
}

const Rank = struct {
    reg: *Region,
    me: u32,
    epoch: u32 = 0,
    poisoned: bool = false,
    max_polls: usize,
    /// The seq of this rank's last completed copy-engine call (the kernel's state word 3).
    last_ce: u32 = 0,
    /// Planted bug: no wait for the peer's ack before writing its slot.
    skip_ack: bool = false,

    /// Thread 0's wait: false on abort or when the poll budget (the timeout) runs out, after the failure record.
    fn wait(k: *Rank, from: u32, seq: u32, block: u32, parity: u1) bool {
        const flag = k.reg.word(k.reg.l.flag(from, k.me, parity, block));
        var polls: usize = 0;
        while (@atomicLoad(u32, flag, .acquire) != seq) : (polls += 1) {
            const aborted = @atomicLoad(u32, k.reg.ctrl(0), .acquire) != 0;
            if (aborted or polls >= k.max_polls) {
                // the first failed wait's record only (the kernel's poison CAS)
                if (!k.poisoned) {
                    const rec = ctrl_rank + 8 * @as(usize, k.me);
                    for ([_]u32{ seq, @atomicLoad(u32, flag, .acquire), block, if (aborted) 1 else 2, 0, from }, 1..) |v, i| @atomicStore(u32, k.reg.ctrl(rec + i), v, .monotonic);
                    @atomicStore(u32, k.reg.ctrl(rec), 1, .release);
                }
                k.poisoned = true;
                return false;
            }
            std.Thread.yield() catch {};
        }
        return true;
    }

    /// One launch over `in` (n bytes, n a multiple of the element size for sums) into `out`.
    fn launch(k: *Rank, mode: Mode, in: []const u8, out: []u8, jitter: ?std.Random) error{Failed}!void {
        if (k.poisoned) return; // a poisoned transport's launches do nothing
        const l = k.reg.l;
        const n = in.len;
        const seq = k.epoch + 1;
        const parity: u1 = @intCast(seq & 1);
        const blocks: usize = layout.blocksFor(n);
        const packs = std.math.divCeil(usize, n, 16) catch unreachable;
        // 1. each block's share into this rank's slot of every peer's inbox, then its flag line there
        for (0..blocks) |b| {
            for (0..l.world) |pi| {
                const p: u32 = @intCast(pi);
                if (p == k.me) continue;
                const slot = k.reg.mem[l.slot(k.me, p, parity)..][0..n];
                for (0..packs) |pk| if (owns(pk, b, blocks)) {
                    const end = @min(16 * pk + 16, n);
                    @memcpy(slot[16 * pk .. end], in[16 * pk .. end]);
                };
                @atomicStore(u32, k.reg.word(l.flag(k.me, p, parity, @intCast(b))), seq, .release);
            }
            if (jitter) |r| if (r.uintLessThan(u8, 4) == 0) std.Thread.yield() catch {};
        }
        if (mode == .gather) @memcpy(out[k.me * n ..][0..n], in);
        // 2. and 3. a block's waits on every peer, then its copy-out or sum
        var ok = true;
        for (0..blocks) |b| {
            for (0..l.world) |pi| {
                const p: u32 = @intCast(pi);
                if (p != k.me and !k.wait(p, seq, @intCast(b), parity)) ok = false;
            }
            if (!ok) continue;
            for (0..packs) |pk| if (owns(pk, b, blocks)) {
                const lo = 16 * pk;
                const hi = @min(lo + 16, n);
                switch (mode) {
                    .gather => for (0..l.world) |ri| {
                        const r: u32 = @intCast(ri);
                        if (r != k.me) @memcpy(out[r * n ..][lo..hi], k.reg.mem[l.slot(r, k.me, parity)..][lo..hi]);
                    },
                    .sum_f32 => k.sum(4, in, out, parity, lo, hi),
                    .sum_bf16 => k.sum(2, in, out, parity, lo, hi),
                }
            };
            if (jitter) |r| if (r.uintLessThan(u8, 8) == 0) std.Thread.yield() catch {};
        }
        if (!ok) return error.Failed;
        k.epoch = seq; // 4. the epoch only after every wait held
    }

    /// Elements in bytes [lo, hi): every rank's in rank order, this rank's from its input; fp32, rounded once.
    fn sum(k: *Rank, comptime size: usize, in: []const u8, out: []u8, parity: u1, lo: usize, hi: usize) void {
        @setFloatMode(.strict);
        const l = k.reg.l;
        var at = lo;
        while (at < hi) : (at += size) {
            var acc: f32 = 0;
            for (0..l.world) |ri| {
                const r: u32 = @intCast(ri);
                const src = if (r == k.me) in else k.reg.mem[l.slot(r, k.me, parity)..];
                const x: f32 = if (size == 2) reference.bf16ToF32(std.mem.readInt(u16, src[at..][0..2], .little)) else @bitCast(std.mem.readInt(u32, src[at..][0..4], .little));
                acc = if (r == 0) x else acc + x;
            }
            if (size == 2) std.mem.writeInt(u16, out[at..][0..2], reference.f32ToBf16(acc), .little) else std.mem.writeInt(u32, out[at..][0..4], @bitCast(acc), .little);
        }
    }

    /// tp_mailbox_ll's steps (two ranks): every 8-byte unit of `in` as two (seq << 32 | word) stores into the peer's...
    fn llLaunch(k: *Rank, mode: Mode, in: []u8, out: []u8, rng: std.Random) error{Failed}!void {
        if (k.poisoned) return;
        const l = k.reg.l;
        std.debug.assert(l.world == 2 and l.ll_bytes >= 2 * in.len and in.len % 8 == 0);
        const n = in.len;
        const units = n / 8;
        const seq = k.epoch + 1;
        const parity: u1 = @intCast(seq & 1);
        const peer: u32 = 1 - k.me;
        const tag = @as(u64, seq) << 32;
        var order: [max_ll / 8]u32 = undefined;
        for (order[0..units], 0..) |*o, i| o.* = @intCast(i);
        rng.shuffle(u32, order[0..units]);
        const to = l.llSlot(k.me, peer, parity);
        for (order[0..units]) |u| for (0..2) |h| {
            const w = std.mem.readInt(u32, in[8 * u + 4 * h ..][0..4], .little);
            @atomicStore(u64, k.reg.ll(to + 16 * u + 8 * h), tag | w, .monotonic);
        };
        if (mode == .gather) @memcpy(out[k.me * n ..][0..n], in);
        rng.shuffle(u32, order[0..units]);
        const from = l.llSlot(peer, k.me, parity);
        for (order[0..units]) |u| {
            var p: [2]u32 = undefined;
            for (0..2) |h| {
                const cell = k.reg.ll(from + 16 * u + 8 * h);
                var polls: usize = 0;
                var v = @atomicLoad(u64, cell, .monotonic);
                while (@as(u32, @truncate(v >> 32)) != seq) : (polls += 1) {
                    if (polls >= k.max_polls or @atomicLoad(u32, k.reg.ctrl(0), .acquire) != 0) {
                        k.poisoned = true;
                        return error.Failed;
                    }
                    std.Thread.yield() catch {};
                    v = @atomicLoad(u64, cell, .monotonic);
                }
                p[h] = @truncate(v);
            }
            var peer_bytes: [8]u8 = undefined;
            std.mem.writeInt(u32, peer_bytes[0..4], p[0], .little);
            std.mem.writeInt(u32, peer_bytes[4..8], p[1], .little);
            switch (mode) {
                .gather => @memcpy(out[peer * n + 8 * u ..][0..8], &peer_bytes),
                .sum_f32, .sum_bf16 => {
                    const mine: [8]u8 = in[8 * u ..][0..8].*;
                    const ranks = if (k.me == 0) [2][8]u8{ mine, peer_bytes } else [2][8]u8{ peer_bytes, mine };
                    reference.reduce(out[8 * u ..][0..8], &.{ &ranks[0], &ranks[1] }, if (mode == .sum_f32) .f32 else .bf16, .sum);
                },
            }
        }
        k.epoch = seq;
    }

    /// The copy-engine protocol (two ranks): wait for the peer's ack of this rank's last CE call (a missing or stale...
    fn ceLaunch(k: *Rank, mode: Mode, in: []u8, out: []u8, rng: std.Random) error{Failed}!void {
        if (k.poisoned) return;
        const l = k.reg.l;
        std.debug.assert(l.world == 2 and l.ce_bytes >= in.len and in.len % 8 == 0);
        const n = in.len;
        const seq = k.epoch + 1;
        const peer: u32 = 1 - k.me;
        const my_flags = l.ceFlags(peer, k.me);
        const peer_flags = l.ceFlags(k.me, peer);
        if (!k.skip_ack and !k.pollFlag(my_flags + layout.line_bytes, k.last_ce)) return error.Failed;
        var order: [max_bytes / 1024]u32 = undefined;
        const pieces = std.math.divCeil(usize, n, 1024) catch unreachable;
        for (order[0..pieces], 0..) |*o, i| o.* = @intCast(i);
        rng.shuffle(u32, order[0..pieces]);
        const to = l.ceSlot(k.me, peer);
        for (order[0..pieces]) |pc| {
            const lo = 1024 * @as(usize, pc);
            const hi = @min(lo + 1024, n);
            @memcpy(k.reg.mem[to + lo .. to + hi], in[lo..hi]);
            if (rng.uintLessThan(u8, 4) == 0) std.Thread.yield() catch {};
        }
        @atomicStore(u32, k.reg.word(peer_flags), seq, .release);
        if (!k.pollFlag(my_flags, seq)) return error.Failed;
        const from = k.reg.mem[l.ceSlot(peer, k.me)..][0..n];
        if (mode == .gather) @memcpy(out[k.me * n ..][0..n], in);
        rng.shuffle(u32, order[0..pieces]);
        for (order[0..pieces]) |pc| {
            const lo = 1024 * @as(usize, pc);
            const hi = @min(lo + 1024, n);
            switch (mode) {
                .gather => @memcpy(out[peer * n + lo ..][0 .. hi - lo], from[lo..hi]),
                .sum_f32, .sum_bf16 => {
                    var at = lo;
                    while (at < hi) : (at += 8) {
                        const mine: [8]u8 = in[at..][0..8].*;
                        const theirs: [8]u8 = from[at..][0..8].*;
                        const ranks = if (k.me == 0) [2][8]u8{ mine, theirs } else [2][8]u8{ theirs, mine };
                        reference.reduce(out[at..][0..8], &.{ &ranks[0], &ranks[1] }, if (mode == .sum_f32) .f32 else .bf16, .sum);
                    }
                },
            }
            if (rng.uintLessThan(u8, 4) == 0) std.Thread.yield() catch {};
        }
        @atomicStore(u32, k.reg.word(peer_flags + layout.line_bytes), seq, .release);
        k.last_ce = seq;
        k.epoch = seq;
    }

    /// A wait on one flag word: false (and poisoned) on abort or an exhausted poll budget.
    fn pollFlag(k: *Rank, byte: usize, want: u32) bool {
        const flag = k.reg.word(byte);
        var polls: usize = 0;
        while (@atomicLoad(u32, flag, .acquire) != want) : (polls += 1) {
            if (polls >= k.max_polls or @atomicLoad(u32, k.reg.ctrl(0), .acquire) != 0) {
                k.poisoned = true;
                return false;
            }
            std.Thread.yield() catch {};
        }
        return true;
    }
};

const max_bytes = 64 * 1024;
const sizes = [_]usize{ 4, 1000, 4096, 16 * 1024 + 16, 40_000, 64 * 1024 };
const launches = 48;
/// The LL calls' limit in these tests (TF_TP_MAILBOX_LL_KB's default).
const max_ll = 40 * 1024;

/// Launch i's mode, size and seed: the same on every rank, as the ranks' streams run the same collectives.
fn plan(i: usize) struct { mode: Mode, n: usize, seed: u64 } {
    return .{ .mode = @fromBackingInt(@intCast(i % 3)), .n = sizes[(i * 5) % sizes.len], .seed = 0x6d62_7800 + i };
}

const Run = struct {
    reg: *Region,
    failures: std.atomic.Value(u32) = .init(0),
    checked: std.atomic.Value(u32) = .init(0),

    fn rank(run: *Run, me: u32) void {
        run.go(me) catch {
            _ = run.failures.fetchAdd(1, .monotonic);
        };
    }

    fn go(run: *Run, me: u32) !void {
        const gpa = std.heap.page_allocator;
        const world = run.reg.l.world;
        const ins = try gpa.alloc(u8, world * max_bytes);
        defer gpa.free(ins);
        const out = try gpa.alloc(u8, world * max_bytes);
        defer gpa.free(out);
        const want = try gpa.alloc(u8, world * max_bytes);
        defer gpa.free(want);
        var prng = std.Random.DefaultPrng.init(0x7261_6e6b + me);
        var k: Rank = .{ .reg = run.reg, .me = me, .max_polls = 50_000_000 };
        for (0..launches) |i| {
            const p = plan(i);
            const t: @import("collective.zig").DType = if (p.mode == .sum_bf16) .bf16 else .f32;
            var views: [layout.max_world][]const u8 = undefined;
            for (0..world) |r| {
                views[r] = ins[r * max_bytes ..][0..p.n];
                reference.fill(ins[r * max_bytes ..][0..p.n], t, @intCast(r), p.seed);
            }
            @memset(out, 0xa5);
            try k.launch(p.mode, views[me], out[0 .. world * p.n], prng.random());
            const got = if (p.mode == .gather) out[0 .. world * p.n] else out[0..p.n];
            if (p.mode == .gather) {
                for (0..world) |r| @memcpy(want[r * p.n ..][0..p.n], views[r]);
            } else reference.reduce(want[0..p.n], views[0..world], t, .sum);
            if (!std.mem.eql(u8, got, want[0..got.len])) return error.WrongBytes;
            _ = run.checked.fetchAdd(1, .monotonic);
        }
    }
};

test "mailbox protocol: 2 to 8 CPU ranks, gathers and rank-order sums over reused slots, every byte as the reference" {
    const gpa = std.testing.allocator;
    for (2..layout.max_world + 1) |w| {
        const world: u32 = @intCast(w);
        var reg = try Region.init(gpa, world, max_bytes);
        defer reg.deinit(gpa);
        var run: Run = .{ .reg = &reg };
        var pool: [layout.max_world]std.Thread = undefined;
        for (0..world) |r| pool[r] = try std.Thread.spawn(.{}, Run.rank, .{ &run, @as(u32, @intCast(r)) });
        for (pool[0..world]) |th| th.join();
        try std.testing.expectEqual(@as(u32, 0), run.failures.load(.monotonic));
        try std.testing.expectEqual(world * launches, run.checked.load(.monotonic));
        // every rank's last seq is on its flag lines in every peer's inbox (the launch count's parity)
        for (0..world) |s| for (0..world) |d| if (s != d) {
            const flag = reg.word(reg.l.flag(@intCast(s), @intCast(d), @intCast(launches & 1), 0));
            try std.testing.expectEqual(@as(u32, launches), flag.*);
        };
    }
}

test "mailbox protocol: a rank that never launches fails the others' waits with a record, and they stay poisoned" {
    const gpa = std.testing.allocator;
    var reg = try Region.init(gpa, 3, 4096);
    defer reg.deinit(gpa);
    const Late = struct {
        fn rank(k: *Rank, result: *?anyerror) void {
            var in: [64]u8 = @splat(@intCast(k.me));
            var out: [3 * 64]u8 = undefined;
            k.launch(.gather, &in, &out, null) catch |e| {
                result.* = e;
            };
        }
    };
    var ks: [2]Rank = .{ .{ .reg = &reg, .me = 0, .max_polls = 200_000 }, .{ .reg = &reg, .me = 1, .max_polls = 200_000 } };
    var results: [2]?anyerror = .{ null, null };
    var pool: [2]std.Thread = undefined;
    for (0..2) |r| pool[r] = try std.Thread.spawn(.{}, Late.rank, .{ &ks[r], &results[r] });
    for (pool) |th| th.join();
    for (0..2) |r| {
        try std.testing.expectEqual(@as(?anyerror, error.Failed), results[r]);
        const rec = ctrl_rank + 8 * r;
        try std.testing.expectEqual(@as(u32, 1), reg.ctrl(rec).*); // failed
        try std.testing.expectEqual(@as(u32, 1), reg.ctrl(rec + 1).*); // seq
        try std.testing.expectEqual(@as(u32, 2), reg.ctrl(rec + 4).*); // timed out
        try std.testing.expectEqual(@as(u32, 2), reg.ctrl(rec + 6).*); // waiting on rank 2
        try std.testing.expectEqual(@as(u32, 0), ks[r].epoch); // no epoch after a failed wait
    }
    // a poisoned rank's next launch writes nothing: rank 2's inbox keeps rank 0's first flag only
    var in: [64]u8 = @splat(9);
    var out: [3 * 64]u8 = undefined;
    try ks[0].launch(.gather, &in, &out, null);
    try std.testing.expectEqual(@as(u32, 1), reg.word(reg.l.flag(0, 2, 1, 0)).*);
    try std.testing.expectEqual(@as(u32, 0), reg.word(reg.l.flag(0, 2, 0, 0)).*);
}

test "mailbox protocol: the shared abort word ends a wait as aborted" {
    const gpa = std.testing.allocator;
    var reg = try Region.init(gpa, 2, 4096);
    defer reg.deinit(gpa);
    @atomicStore(u32, reg.ctrl(0), 1, .release);
    var k: Rank = .{ .reg = &reg, .me = 1, .max_polls = std.math.maxInt(usize) };
    var in: [16]u8 = @splat(1);
    var out: [32]u8 = undefined;
    try std.testing.expectError(error.Failed, k.launch(.gather, &in, &out, null));
    try std.testing.expectEqual(@as(u32, 1), reg.ctrl(ctrl_rank + 8 + 4).*); // aborted
    try std.testing.expectEqual(@as(u32, 0), reg.ctrl(ctrl_rank + 8 + 6).*); // waiting on rank 0
}

/// Two ranks alternating LL launches (sizes up to the LL limit, in place or not) with flag-protocol launches on the...
const LLRun = struct {
    reg: *Region,
    failures: std.atomic.Value(u32) = .init(0),
    checked: std.atomic.Value(u32) = .init(0),

    const ll_sizes = [_]usize{ 8, 16, 10240, 4 * 10240, 6144, 2 * 6144, 4000 };
    const rounds = 96;

    fn rank(run: *LLRun, me: u32) void {
        run.go(me) catch {
            _ = run.failures.fetchAdd(1, .monotonic);
        };
    }

    fn go(run: *LLRun, me: u32) !void {
        const gpa = std.heap.page_allocator;
        const ins = try gpa.alloc(u8, 2 * max_bytes);
        defer gpa.free(ins);
        const out = try gpa.alloc(u8, 2 * max_bytes);
        defer gpa.free(out);
        const want = try gpa.alloc(u8, 2 * max_bytes);
        defer gpa.free(want);
        var prng = std.Random.DefaultPrng.init(0x6c6c_0000 + me);
        var k: Rank = .{ .reg = run.reg, .me = me, .max_polls = 50_000_000 };
        for (0..rounds) |i| {
            const mode: Mode = @fromBackingInt(@intCast(i % 3));
            const flag_call = i % 5 == 4; // the flag protocol between LL calls, on the same epoch
            const n = if (flag_call) sizes[i % sizes.len] else ll_sizes[i % ll_sizes.len];
            const in_place = !flag_call and mode != .gather and i % 2 == 0;
            const t: @import("collective.zig").DType = if (mode == .sum_bf16) .bf16 else .f32;
            var views: [2][]u8 = undefined;
            for (0..2) |r| {
                views[r] = ins[r * max_bytes ..][0..n];
                reference.fill(views[r], t, @intCast(r), 0x6c6c_1000 + i);
            }
            if (mode == .gather) {
                for (0..2) |r| @memcpy(want[r * n ..][0..n], views[r]);
            } else reference.reduce(want[0..n], &.{ views[0], views[1] }, t, .sum);
            @memset(out, 0xa5);
            const dst = if (in_place) views[me] else out[0 .. 2 * n];
            if (flag_call) try k.launch(mode, views[me], out[0 .. 2 * n], prng.random()) else try k.llLaunch(mode, views[me], dst, prng.random());
            const got = if (in_place) views[me] else if (mode == .gather) out[0 .. 2 * n] else out[0..n];
            if (!std.mem.eql(u8, got, want[0..got.len])) return error.WrongBytes;
            _ = run.checked.fetchAdd(1, .monotonic);
        }
    }
};

test "mailbox LL protocol: two CPU ranks, LL calls (in place or not) between flag-protocol calls on one epoch, every byte as the reference" {
    const gpa = std.testing.allocator;
    var reg = try Region.initLL(gpa, 2, max_bytes, max_ll);
    defer reg.deinit(gpa);
    var run: LLRun = .{ .reg = &reg };
    var pool: [2]std.Thread = undefined;
    for (0..2) |r| pool[r] = try std.Thread.spawn(.{}, LLRun.rank, .{ &run, @as(u32, @intCast(r)) });
    for (pool) |th| th.join();
    try std.testing.expectEqual(@as(u32, 0), run.failures.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 2 * LLRun.rounds), run.checked.load(.monotonic));
}

test "mailbox LL protocol: a word left from an earlier launch never passes for the current one, and a missing peer times out" {
    const gpa = std.testing.allocator;
    var reg = try Region.initLL(gpa, 2, 4096, max_ll);
    defer reg.deinit(gpa);
    // rank 0 alone, launch seq 3 (parity 1): rank 1's LL slot for parity 1 holds seq 1's words, as after launch 1
    var k: Rank = .{ .reg = &reg, .me = 0, .max_polls = 10_000, .epoch = 2 };
    const from = reg.l.llSlot(1, 0, 1);
    for (0..4) |w| reg.ll(from + 8 * w).* = (@as(u64, 1) << 32) | 0xdead_beef;
    var prng = std.Random.DefaultPrng.init(1);
    var in: [16]u8 = @splat(7);
    var out: [32]u8 = @splat(0);
    try std.testing.expectError(error.Failed, k.llLaunch(.gather, &in, &out, prng.random()));
    try std.testing.expect(k.poisoned);
    try std.testing.expectEqual(@as(u32, 2), k.epoch); // no epoch after a failed wait
    // the planted control: the same words tagged with the current seq are taken
    for (0..4) |w| reg.ll(from + 8 * w).* = (@as(u64, 3) << 32) | 0xdead_beef;
    var k2: Rank = .{ .reg = &reg, .me = 0, .max_polls = 10_000, .epoch = 2 };
    try k2.llLaunch(.gather, &in, &out, prng.random());
    try std.testing.expectEqual(@as(u32, 0xdead_beef), std.mem.readInt(u32, out[16..20], .little));
    try std.testing.expectEqual(@as(u32, 3), k2.epoch);
}

/// Calls of all three kinds on one epoch: copy-engine calls (every mode, sizes up to the slot, in place or not), bet...
const CeRun = struct {
    reg: *Region,
    failures: std.atomic.Value(u32) = .init(0),
    checked: std.atomic.Value(u32) = .init(0),

    const ce_sizes = [_]usize{ 16, 4096, 16 * 1024 + 16, 40_000, 64 * 1024, 65_520, 8192, 48 };
    const rounds = 120;

    fn rank(run: *CeRun, me: u32) void {
        run.go(me) catch {
            _ = run.failures.fetchAdd(1, .monotonic);
        };
    }

    fn go(run: *CeRun, me: u32) !void {
        const gpa = std.heap.page_allocator;
        const ins = try gpa.alloc(u8, 2 * max_bytes);
        defer gpa.free(ins);
        const out = try gpa.alloc(u8, 2 * max_bytes);
        defer gpa.free(out);
        const want = try gpa.alloc(u8, 2 * max_bytes);
        defer gpa.free(want);
        var prng = std.Random.DefaultPrng.init(0xce00_0000 + me);
        var k: Rank = .{ .reg = run.reg, .me = me, .max_polls = 50_000_000 };
        for (0..rounds) |i| {
            const mode: Mode = @fromBackingInt(@intCast(i % 3));
            const kind = i % 6; // 0..3 copy engine, 4 LL, 5 flag protocol
            const n = switch (kind) {
                4 => LLRun.ll_sizes[i % LLRun.ll_sizes.len] / 8 * 8,
                5 => @max(16, sizes[i % sizes.len] / 16 * 16),
                else => ce_sizes[i % ce_sizes.len],
            };
            const in_place = kind != 5 and mode != .gather and i % 2 == 0;
            const t: @import("collective.zig").DType = if (mode == .sum_bf16) .bf16 else .f32;
            var views: [2][]u8 = undefined;
            for (0..2) |r| {
                views[r] = ins[r * max_bytes ..][0..n];
                reference.fill(views[r], t, @intCast(r), 0xce00_1000 + i);
            }
            if (mode == .gather) {
                for (0..2) |r| @memcpy(want[r * n ..][0..n], views[r]);
            } else reference.reduce(want[0..n], &.{ views[0], views[1] }, t, .sum);
            @memset(out, 0xa5);
            const dst = if (in_place) views[me] else out[0 .. 2 * n];
            switch (kind) {
                4 => try k.llLaunch(mode, views[me], dst, prng.random()),
                5 => try k.launch(mode, views[me], out[0 .. 2 * n], prng.random()),
                else => try k.ceLaunch(mode, views[me], dst, prng.random()),
            }
            const got = if (in_place) views[me] else if (mode == .gather) out[0 .. 2 * n] else out[0..n];
            if (!std.mem.eql(u8, got, want[0..got.len])) return error.WrongBytes;
            _ = run.checked.fetchAdd(1, .monotonic);
        }
    }
};

test "mailbox CE protocol: two CPU ranks, copy-engine calls (in place or not) between LL and flag-protocol calls on one epoch, every byte as the reference" {
    const gpa = std.testing.allocator;
    var reg = try Region.initFull(gpa, 2, max_bytes, max_ll);
    defer reg.deinit(gpa);
    var run: CeRun = .{ .reg = &reg };
    var pool: [2]std.Thread = undefined;
    for (0..2) |r| pool[r] = try std.Thread.spawn(.{}, CeRun.rank, .{ &run, @as(u32, @intCast(r)) });
    for (pool) |th| th.join();
    try std.testing.expectEqual(@as(u32, 0), run.failures.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 2 * CeRun.rounds), run.checked.load(.monotonic));
}

test "mailbox CE protocol: the ack of the previous call keeps a rank from overwriting a slot its peer has not consumed (planted control: without the wait it does)" {
    const gpa = std.testing.allocator;
    var reg = try Region.initFull(gpa, 2, 4096, max_ll);
    defer reg.deinit(gpa);
    const l = reg.l;
    // rank 0 alone at epoch 2 with its CE call 2 done; rank 1 has acked only call 1 and its slot at rank 1 holds cal...
    var in: [64]u8 = @splat(7);
    var out: [128]u8 = @splat(0);
    const peer_slot = reg.mem[l.ceSlot(0, 1)..][0..64];
    @memset(peer_slot, 0x5a);
    reg.word(l.ceFlags(1, 0) + layout.line_bytes).* = 1; // the ack line rank 1 writes into rank 0's inbox
    var prng = std.Random.DefaultPrng.init(2);
    var k: Rank = .{ .reg = &reg, .me = 0, .max_polls = 10_000, .epoch = 2, .last_ce = 2 };
    try std.testing.expectError(error.Failed, k.ceLaunch(.gather, &in, &out, prng.random()));
    try std.testing.expect(k.poisoned);
    try std.testing.expect(std.mem.allEqual(u8, peer_slot, 0x5a)); // the unconsumed shard is intact
    try std.testing.expectEqual(@as(u32, 2), k.epoch);
    // planted control: without the ack wait the same call overwrites it (and then waits for the missing data flag)
    var k2: Rank = .{ .reg = &reg, .me = 0, .max_polls = 10_000, .epoch = 2, .last_ce = 2, .skip_ack = true };
    try std.testing.expectError(error.Failed, k2.ceLaunch(.gather, &in, &out, prng.random()));
    try std.testing.expect(std.mem.allEqual(u8, peer_slot, 7));
    // and with the ack in, the call completes: the peer's data flag and shard as call 3's
    reg.word(l.ceFlags(1, 0) + layout.line_bytes).* = 2;
    reg.word(l.ceFlags(1, 0)).* = 3;
    @memset(reg.mem[l.ceSlot(1, 0)..][0..64], 9);
    var k3: Rank = .{ .reg = &reg, .me = 0, .max_polls = 10_000, .epoch = 2, .last_ce = 2 };
    try k3.ceLaunch(.gather, &in, &out, prng.random());
    try std.testing.expectEqual(@as(u32, 3), k3.epoch);
    try std.testing.expectEqual(@as(u32, 3), reg.word(l.ceFlags(0, 1) + layout.line_bytes).*); // acked
    try std.testing.expect(std.mem.allEqual(u8, out[64..128], 9));
}
