//! Verify heads share the vocabulary and gather either greedy picks or full-precision logits.
const std = @import("std");
const cuda = @import("cuda");
const model = @import("model.zig");
const head_cuda = @import("cuda_head.zig");

const Call = @import("hca_local.zig").Call;
const Weight = cuda.qmmf.Weight;

/// A half's words a window row in `Model.hp`: its top logit's bits, its index in the half, its fault.
pub const words = 3;

/// Rank i's half of the lane's bf16 head on the whole's K slices; null unless the vocabulary halves on 128-row tiles.
pub fn views(head: Weight, vocab: usize) !?[2]Weight {
    if (head.mode != .bf16 or head.n != vocab or vocab % 256 != 0) return null;
    const vh = vocab / 2;
    var out: [2]Weight = undefined;
    for (&out, 0..) |*o, i| {
        var v = head;
        v.codes = head.codes + i * vh * @as(u64, head.k) * 2;
        v.n = @intCast(vh);
        v.npad = @intCast(vh);
        o.* = try cuda.qmmf.pinned(v, cuda.qmmf.slices(head));
    }
    return out;
}

/// A split model's halves of the head and their gathered draws `hp`, when the vocabulary halves on 128-row tiles.
pub fn init(m: *model.Model) !void {
    m.halves = try views(m.w.head, m.w.config.vocab);
    if (m.halves != null) m.hp = try m.buf(2 * words * model.window_rows * 4);
}

/// A greedy verify window, as Model.feedWindow, through each rank's half of the head: its halves' draws in `hp`.
pub fn feed(m: *model.Model, st: *model.Stream, ids: []const u32) !void {
    if (m.halves == null) return error.NoHalves;
    return m.verifyRows(st, ids, true);
}

/// The gathered logits' buffer: with it a window that is not greedy projects half the vocabulary on each rank.
pub fn prepare(m: *model.Model) !void {
    if (m.peer == null or m.halves == null) return error.NoHalves;
    m.sampled_parts = try m.buf(m.heads() * @as(usize, m.w.config.vocab) * @sizeOf(f32));
}

/// The head's all-gather, in FP32 words per rank. The prompt always leaves a whole row for the first draw.
pub const Plan = union(enum) { whole, picks: usize, logits: usize };

pub fn window(st: *const model.Stream, half: bool) Call {
    if (half) return .greedy;
    return if (st.purpose == .price) .price else .verify;
}

pub fn plan(call: Call, split: bool, rows: usize, vocab: usize) Plan {
    return switch (call) {
        .prompt, .price => .whole,
        .greedy => .{ .picks = words * model.window_rows },
        .verify => if (split) .{ .logits = rows * (vocab / 2) } else .whole,
    };
}

fn project(m: *const model.Model, rows: usize, h: Weight, dst: u64, count: usize) !void {
    try m.k.lane.matmulOut(m.s, m.rown, m.w.config.hidden, rows, h, dst, .f32, m.part);
    try m.k.head.apply(m.s, dst, count, head_cuda.multimax.Coeffs.fromBf16(m.w.ranges, m.w.ts));
}

pub fn run(m: *const model.Model, rows: usize, call: Call) !void {
    const vocab: usize = m.w.config.vocab;
    const vh = vocab / 2;
    switch (plan(call, m.sampled_parts != 0, rows, vocab)) {
        .whole => try project(m, rows, m.w.head, m.logits, rows * vocab),
        .picks => |count| {
            const w = model.window_rows;
            for (m.halves.?, 0..) |h, i| if (m.mine(i)) {
                const lg = m.logits + i * rows * vh * 4;
                const slot = m.hp + i * words * w * 4;
                try project(m, rows, h, lg, rows * vh);
                try m.k.head.draw(m.s, .{
                    .logits = lg,
                    .vocab = vh,
                    .rows = rows,
                    .top = slot,
                    .out = slot + w * 4,
                    .fault = slot + 2 * w * 4,
                });
            };
            try m.gather(m.hp, count);
        },
        .logits => |count| {
            const rank = m.peer.?.rank;
            const parts = m.sampled_parts;
            const pitch = vh * @sizeOf(f32);
            try project(m, rows, m.halves.?[rank], parts + rank * rows * pitch, count);
            try m.gather(parts, count);
            // The gather groups rows by rank. Interleave the halves without changing any logit bits.
            for (0..2) |i| {
                const half = parts + i * rows * pitch;
                try m.kernels().copy2d(m.s, half, pitch, m.logits + i * pitch, 2 * pitch, pitch, rows);
            }
        },
    }
}

/// A row's token from each half's top, pick and fault: the upper half's only when its top is greater (ties go low).
pub fn pick(top: [2]f32, at: [2]u32, fault: [2]u32, vh: usize) !u32 {
    if (fault[0] != 0 or fault[1] != 0) return error.NonFiniteLogits;
    if (at[0] >= vh or at[1] >= vh) return error.HalfPick;
    return if (top[1] > top[0]) @intCast(vh + at[1]) else at[0];
}

test "the halves' pick is the whole row's lowest greatest index" {
    const t = std.testing;
    const vh = 100608;
    try t.expectEqual(@as(u32, 7), try pick(.{ 3, 2 }, .{ 7, 5 }, .{ 0, 0 }, vh));
    try t.expectEqual(@as(u32, vh + 5), try pick(.{ 2, 3 }, .{ 7, 5 }, .{ 0, 0 }, vh));
    // a tie, -0 against +0 too, stays in the lower half
    try t.expectEqual(@as(u32, vh - 1), try pick(.{ 4, 4 }, .{ vh - 1, 0 }, .{ 0, 0 }, vh));
    try t.expectEqual(@as(u32, 9), try pick(.{ -0.0, 0.0 }, .{ 9, 1 }, .{ 0, 0 }, vh));
    try t.expectEqual(@as(u32, vh), try pick(.{ -std.math.floatMax(f32), std.math.floatMax(f32) }, .{ 3, 0 }, .{ 0, 0 }, vh));
    for ([_][2]u32{ .{ 1, 0 }, .{ 0, 1 } }) |f| try t.expectError(error.NonFiniteLogits, pick(.{ 1, 2 }, .{ 0, 0 }, f, vh));
    try t.expectError(error.HalfPick, pick(.{ 1, 2 }, .{ vh, 0 }, .{ 0, 0 }, vh));
}

test "the halves are the head's rows on its K slices, none when the vocabulary does not halve on whole tiles" {
    const t = std.testing;
    const head: Weight = .{ .mode = .bf16, .codes = 0x1000, .scales = 0, .n = 201216, .k = 4096, .npad = 201216 };
    const v = (try views(head, 201216)).?;
    try t.expectEqual(@as(u64, 0x1000), v[0].codes);
    try t.expectEqual(@as(u64, 0x1000 + 100608 * 4096 * 2), v[1].codes);
    for (v) |h| {
        try t.expectEqual(@as(u32, 100608), h.n);
        try t.expectEqual(cuda.qmmf.slices(head), cuda.qmmf.slices(h));
        for ([_]usize{ 1, 8 }) |rows| try t.expectEqual(cuda.qmmf.planFor(rows, head, true), cuda.qmmf.planFor(rows, h, true));
    }
    var odd = head;
    odd.n = 201216 - 128;
    odd.npad = odd.n;
    try t.expectEqual(@as(?[2]Weight, null), try views(odd, odd.n));
    var fp = head;
    fp.mode = .fp8;
    try t.expectEqual(@as(?[2]Weight, null), try views(fp, 201216));
}
