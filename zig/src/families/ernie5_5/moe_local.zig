//! Complete a rank's own feed-forward prompt rows: MoE's from the ranks' routed partials of them, or a dense layer's.
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const fw = @import("forward.zig");
const Plan = @import("hca_rows.zig").Plan;
const weights = @import("weights.zig");

/// b.halves in slots of `rows` rows: this rank's rows from each rank, in adding order, then what it sends each.
pub const Wire = struct {
    rank: usize,
    world: usize,
    rows: usize,
    /// The call's rows: the slots hold them all, the last ones maybe with padding.
    total: usize,
    latent: usize,

    pub fn count(w: Wire) usize {
        return w.rows * w.latent;
    }

    /// The call's rows that rank `by` finishes.
    pub fn held(w: Wire, by: usize) usize {
        return @min(w.rows, w.total -| by * w.rows);
    }

    pub fn own(w: Wire, halves: u64, from: usize) u64 {
        return halves + from * w.count() * 4;
    }

    pub fn out(w: Wire, halves: u64, to: usize) u64 {
        return w.own(halves, w.world + to);
    }
};

/// This rank's experts over every row, then their partial by the rank that finishes each row.
pub fn parts(x: fw.MoeKernels, s: cuda.Stream, c: *const Config, m: *const weights.Moe, b: fw.MoeBufs, w: Wire) !void {
    const moe = c.moe;
    const n = w.total;
    const held = moe.experts / w.world;
    try x.moe.own(s, .{ .ids = b.ids, .ids_out = b.own, .pairs = n * moe.topk, .first = w.rank * held, .count = held });
    try fw.routed(x, s, c, m, w.rank * held, held, b.own, b, n);
    for (0..w.world) |to| {
        const at = to * w.rows * moe.topk * 4;
        const slot = if (to == w.rank) w.own(b.halves, to) else w.out(b.halves, to);
        try x.moe.combine(s, .{ .y = b.y + at * moe.latent, .wts = b.wts + at, .own = b.own + at, .out = slot, .rows = w.held(to), .slots = moe.topk, .dims = moe.latent });
    }
}

/// Each rank's partial of this rank's rows into its slot; a rank gets only the rows it finishes.
pub fn trade(comm: anytype, stream: cuda.abi.Stream, halves: u64, w: Wire) !void {
    for (0..w.world) |peer| if (peer != w.rank) {
        try comm.exchange(w.out(halves, peer), w.own(halves, peer), w.count(), .f32, @intCast(peer), stream);
    };
}

/// The rank's rows from their partials: fc2, both halves of the shared expert, the sum. The caller shares the rows.
pub fn finish(
    k: fw.Kernels,
    x: fw.MoeKernels,
    s: cuda.Stream,
    c: *const Config,
    m: *const weights.Moe,
    b: fw.MoeBufs,
    h: u64,
    out: u64,
    p: Plan,
) !void {
    // the partials lie a slot apart, so the whole slot runs: a padding row is computed and never read
    try fw.moeBack(k, s, c, m, b, p.slot);
    for (0..2) |i| try fw.moeSharedRank(k, s, c, m, b, h + p.x, i, p.slot);
    try fw.moeFinish(k, x, s, c, b, out + p.x, p.slot);
}

/// A dense layer's rows of the rank: both halves of the columns and their sum. The caller shares the rows.
pub fn dense(
    k: fw.Kernels,
    s: cuda.Stream,
    c: *const Config,
    m: *const weights.Dense,
    r: fw.DenseRankBufs,
    sp: fw.SplitBufs,
    h: u64,
    out: u64,
    p: Plan,
) !void {
    for (0..2) |i| try fw.denseRank(k, s, c, m, r, sp, h + p.x, i, p.count);
    try fw.addRanks(k, s, c, sp, out + p.x, p.count);
}

test "MoE wire: a rank sends each other rank its rows alone, and the slots it adds lie in rank order" {
    const t = std.testing;
    const DType = @import("tp").DType;
    const Seen = struct {
        const Call = struct { src: u64, dst: u64, count: usize, peer: u32 };
        calls: [3]Call = undefined,
        n: usize = 0,

        fn exchange(z: *@This(), src: u64, dst: u64, count: usize, dtype: DType, peer: u32, _: cuda.abi.Stream) !void {
            try t.expectEqual(DType.f32, dtype);
            z.calls[z.n] = .{ .src = src, .dst = dst, .count = count, .peer = peer };
            z.n += 1;
        }
    };
    const base = 0x12340000;
    for ([_]usize{ 2, 4 }) |world| for (0..world) |rank| {
        const w: Wire = .{ .rank = rank, .world = world, .rows = 2048 / world, .total = 2048, .latent = 2048 };
        const slot = 2048 / world * 2048 * 4;
        var seen = Seen{};
        try trade(&seen, null, base, w);
        try t.expectEqual(world - 1, seen.n);
        for (seen.calls[0..seen.n]) |call| {
            try t.expect(call.peer != rank);
            try t.expectEqual(slot, call.count * 4);
            try t.expectEqual(base + call.peer * slot, call.dst);
            try t.expectEqual(base + (world + call.peer) * slot, call.src);
        }
        // the added and the sent slots fill the two whole partials the buffer holds, and no more
        try t.expectEqual(base + 2 * 2048 * 2048 * 4, w.out(base, world - 1) + slot);
    };
    // an odd call: whole slots on the wire, the last of them a row short, still inside the buffer of 2,048 rows
    for ([_]usize{ 513, 2001, 2047 }) |n| for (0..2) |rank| {
        const w: Wire = .{ .rank = rank, .world = 2, .rows = (n + 1) / 2, .total = n, .latent = 2048 };
        try t.expectEqual((n + 1) / 2, w.held(0));
        try t.expectEqual(n / 2, w.held(1));
        var seen = Seen{};
        try trade(&seen, null, base, w);
        try t.expectEqual((n + 1) / 2 * 2048, seen.calls[0].count);
        try t.expect(w.out(base, 1) + w.count() * 4 <= base + 2 * 2048 * 2048 * 4);
    };
}
