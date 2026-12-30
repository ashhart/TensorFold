//! Complete a rank's own DSA prompt rows: their key lists, both halves of the heads, the sum.
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const fw = @import("forward.zig");
const hca_cuda = @import("cuda_hca.zig");
const window = @import("window.zig");
const Plan = @import("hca_rows.zig").Plan;
const Dsa = @import("weights.zig").Dsa;

const list = window.topk + window.window;

/// Rows cost alike once each reads a full list. Before that the later rows read more keys, and the heads split evenly.
pub fn choose(p: ?Plan, p0: u64) ?Plan {
    return if (p0 >= list) p else null;
}

/// From dsaShared's rows and this rank's own picks; the caller shares the rows. The halves share all work rows but o.
pub fn finish(
    k: fw.Kernels,
    x: fw.DsaKernels,
    sk: fw.SplitKernels,
    s: cuda.Stream,
    c: *const Config,
    w: *const Dsa,
    shared: fw.DsaBufs,
    scratch: fw.DsaRankBufs,
    sp: fw.SplitBufs,
    out: u64,
    p: Plan,
) !void {
    var b = shared;
    b.qrn += p.first * c.mla.q_lora * 2;
    b.picks += p.first * window.topk * 4;
    b.picked += p.first * 4;
    b.pos += p.first * 4;
    b.tok += p.first * list * 4;
    b.cnt += p.first * 4;
    try fw.dsaLists(x, s, b, p.count);
    var halves = [_]fw.DsaRankBufs{ scratch, scratch };
    halves[1].o += p.count * (c.mla.heads / 2) * c.mla.value * 2;
    for (&halves, 0..) |*r, i| {
        r.ov = r.o;
        try fw.dsaRankFront(k, sk, s, c, w, b, r.*, null, i, p.count);
    }
    try hca_cuda.halvesWith(sk.halves, s, .{ halves[0].o, halves[1].o }, w.u, w.v, p.count, c.mla.value, null);
    for (halves, 0..) |r, i| try fw.dsaRankBack(k, sk, s, c, w, b, r, sp, .done, i, p.count);
    try fw.addRanks(k, s, c, sp, out + p.x, p.count);
}

test "DSA rows split only once every row reads a full list" {
    const t = @import("std").testing;
    const p = try @import("hca_rows.zig").plan(2048, window.window, 1);
    try t.expect(choose(p, 0) == null and choose(p, 2175) == null and choose(null, 4096) == null);
    try t.expectEqual(p, choose(p, 2176).?);
}

test "DSA rows: a rank finishes the rows it picked for, odd calls too" {
    const t = @import("std").testing;
    for ([_]usize{ 512, 513, 2001, 2047, 2048 }) |n| for (0..2) |rank| {
        const p = try @import("hca_rows.zig").plan(n, window.window, rank);
        const own = fw.indexRows(n, rank, 8);
        try t.expectEqual(own.first, p.first);
        try t.expectEqual(own.count, p.count);
    };
}
