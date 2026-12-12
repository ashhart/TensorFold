//! ERNIE 5.5's DSpark block at two ranks: its head and Markov picks on each rank's half of the vocabulary, joined.
const std = @import("std");
const cuda = @import("cuda");
const model = @import("model.zig");
const halves = @import("halves.zig");
const head_cuda = @import("cuda_head.zig");

const Weight = cuda.qmmf.Weight;
const DeviceBuffer = cuda.DeviceBuffer;
const words = head_cuda.slot_words;

/// The Markov chain on this process's halves: w1 whole (a pick's row), w2's halves, and a block's buffers.
pub const Chain = struct {
    gpa: std.mem.Allocator,
    w1: u64, // markov_w1 [vocab][rank] bf16
    w2: [2]Weight, // markov_w2's halves on the whole's K slices
    rank: usize,
    rows: usize,
    part: u64 = 0, // split-K partials for the halves' calls
    ev: u64 = 0, // bf16 [rank]: the previous draft's Markov row
    bias: u64 = 0, // fp32 [2][vocab / 2]: each half's Markov bias
    slots: u64 = 0, // i32 [2][words]: each half's pick, gathered
    lifted: u64 = 0, // bf16 [2][rows][hidden]: rank 0's normed rows, gathered to the other rank
    picks: u64 = 0, // i32 [2][rows]: each row's draft, then its fault
    buffers: std.ArrayList(DeviceBuffer) = .empty,

    fn buf(x: *Chain, d: *const cuda.Driver, len: usize) !u64 {
        var b = try DeviceBuffer.alloc(d, @max(len, 4));
        errdefer b.free();
        try x.buffers.append(x.gpa, b);
        return b.ptr;
    }

    /// The chain for `rows`-row blocks on m's halves of the head; error.NoHalves when the vocabulary does not halve.
    pub fn init(gpa: std.mem.Allocator, m: *const model.Model, w1: u64, w2: Weight, rows: usize) !Chain {
        const c = &m.w.config;
        const heads = m.halves orelse return error.NoHalves;
        const w2h = try halves.views(w2, c.vocab) orelse return error.NoHalves;
        if (rows == 0 or rows > m.heads()) return error.DraftShape;
        var x: Chain = .{ .gpa = gpa, .w1 = w1, .w2 = w2h, .rank = w2.k, .rows = rows };
        errdefer x.deinit();
        const lane = &m.k.lane;
        const part = @max(lane.partBytes(rows, heads[0]), lane.partBytes(1, w2h[0]));
        if (part > 0) x.part = try x.buf(m.d, part);
        x.ev = try x.buf(m.d, x.rank * 2);
        x.bias = try x.buf(m.d, @as(usize, c.vocab) * 4);
        x.slots = try x.buf(m.d, 2 * words * 4);
        x.lifted = try x.buf(m.d, 2 * rows * @as(usize, c.hidden) * 2);
        x.picks = try x.buf(m.d, 2 * rows * 4);
        return x;
    }

    pub fn deinit(x: *Chain) void {
        for (x.buffers.items) |*b| b.free();
        x.buffers.deinit(x.gpa);
    }

    /// Rank 0's normed rows (`m.rown`) into the other rank's: one all-gather of rank 0's slot; none alone.
    pub fn lift(x: *const Chain, m: *const model.Model) !void {
        const p = m.peer orelse return;
        const bytes = x.rows * @as(usize, m.w.config.hidden) * 2;
        const k = m.kernels();
        if (p.rank == 0) try k.copy2d(m.s, m.rown, bytes, x.lifted, bytes, bytes, 1);
        try m.gather(x.lifted, bytes / 4);
        if (p.rank != 0) try k.copy2d(m.s, x.lifted, bytes, m.rown, bytes, bytes, 1);
    }

    /// The block's drafts from `m.rown` into `picks`: each half's head, then a row at a time its pick, joined.
    pub fn run(x: *const Chain, m: *const model.Model, pending: u32) !void {
        const c = &m.w.config;
        const heads = m.halves orelse return error.NoHalves;
        if (pending >= c.vocab) return error.TokenOutOfVocab;
        const n = x.rows;
        const vh: usize = c.vocab / 2;
        const s = m.s;
        const coeffs = head_cuda.multimax.Coeffs.fromBf16(m.w.ranges, m.w.ts);
        for (heads, 0..) |h, i| if (m.mine(i)) try m.k.lane.matmulOut(s, m.rown, c.hidden, n, h, m.logits + i * n * vh * 4, .f32, x.part);
        try m.kernels().copy2d(s, x.w1 + @as(usize, pending) * x.rank * 2, x.rank * 2, x.ev, x.rank * 2, x.rank * 2, 1);
        for (0..n) |r| {
            for (x.w2, 0..) |w, i| if (m.mine(i)) {
                try m.k.lane.matmulOut(s, x.ev, x.rank, 1, w, x.bias + i * vh * 4, .f32, x.part);
                try m.k.head.pickHalf(s, .{ .logits = m.logits + (i * n + r) * vh * 4, .bias = x.bias + i * vh * 4, .vocab = vh, .k = coeffs, .slot = x.slots + i * words * 4 });
            };
            try m.gather(x.slots, words);
            try m.k.head.join(s, .{ .slots = x.slots, .half = vh, .w1 = x.w1, .rank = x.rank, .ev = x.ev, .out = x.picks + r * 4, .fault = x.picks + (n + r) * 4 });
        }
    }
};

test "markov_w2's halves are its rows on its K slices, planned as the whole for a row" {
    const t = std.testing;
    const w2: Weight = .{ .mode = .bf16, .codes = 0x2000, .scales = 0, .n = 201216, .k = 256, .npad = 201216 };
    const v = (try halves.views(w2, 201216)).?;
    try t.expectEqual(@as(u64, 0x2000 + 100608 * 256 * 2), v[1].codes);
    for (v) |h| {
        try t.expectEqual(@as(u32, 100608), h.n);
        try t.expectEqual(cuda.qmmf.slices(w2), cuda.qmmf.slices(h));
        try t.expectEqual(cuda.qmmf.planFor(1, w2, true), cuda.qmmf.planFor(1, h, true));
    }
}
