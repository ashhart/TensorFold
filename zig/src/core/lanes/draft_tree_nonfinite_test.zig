//! Host tests proving draft_tree refuses non-finite rows and out-of-bounds token indices cleanly.
const std = @import("std");
const dt = @import("draft_tree.zig");
const shape = @import("shape.zig");
const Sampling = @import("sampling.zig").Sampling;

const lp_words = 3 + 2 * dt.lp_top;

fn expectNonfiniteAllPaths(c: dt.Candidates, pending: u32, rows: usize) !void {
    const t = std.testing;
    var chain_out: [2]u32 = undefined;
    try t.expectError(error.ProposalNonfinite, dt.chain(c, pending, chain_out[0..rows]));
    const lane_shape: shape.Shape = .{
        .parents = @constCast(&[_]i32{-1}),
        .depths = @constCast(&[_]u8{0}),
        .ranks = @constCast(&[_]u8{0}),
        .expected = 0,
    };
    var lane_out: [1]u32 = undefined;
    try t.expectError(error.ProposalNonfinite, dt.lanesOf(c, pending, rows, &lane_shape, &lane_out));
    var tokens: [4]u32 = undefined;
    var parents: [4]i32 = undefined;
    var own: [4]f64 = undefined;
    try t.expectError(error.ProposalNonfinite, dt.grow(64, c, pending, rows, 4, &tokens, &parents, &own));
    var captured: [dt.branch * 65]dt.GrowNode = undefined;
    var capture: dt.GrowTrace = .{ .nodes = &captured };
    try t.expectError(error.ProposalNonfinite, dt.growTraced(64, c, pending, rows, 4, &tokens, &parents, &own, &capture));
}

test "draft_tree: topk_merge all-NaN sentinel (0xFFFFFFFF, -inf) refuses without codebook OOB" {
    const t = std.testing;
    const rank = 2;
    const vocab = 8;
    const zeros: [vocab * rank]u16 = @splat(0);
    const hp_words: [rank]u16 = @splat(0);
    const hp_apart = [_]f32{ 0, 0 };
    var words: [lp_words]u32 = @splat(0);
    for (0..4) |j| {
        words[2 + j] = 0xFFFF_FFFF;
        words[2 + dt.lp_top + j] = @bitCast(-std.math.inf(f32));
    }
    const apart_ids = [_]u32{ 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF };
    const neg_inf = -std.math.inf(f32);
    const apart_logits = [_]f32{ neg_inf, neg_inf, neg_inf, neg_inf };
    for ([_]?Sampling{ null, .{ .seed = 7, .temperature = 0.7 } }) |sampling| {
        const c_words: dt.Candidates = .{
            .words = std.mem.sliceAsBytes(&words),
            .projected = std.mem.sliceAsBytes(&hp_words),
            .topk = 4,
            .rank = rank,
            .predecessor = &zeros,
            .successor = &zeros,
            .sampling = sampling,
            .position = 12,
        };
        try expectNonfiniteAllPaths(c_words, 0, 1);
        var c_apart = c_words;
        c_apart.words = &.{};
        c_apart.projected = &.{};
        c_apart.apart = .{ .ids = &apart_ids, .logits = &apart_logits, .projected = &hp_apart };
        try expectNonfiniteAllPaths(c_apart, 0, 1);
        var c_no_rank = c_words;
        c_no_rank.rank = 0;
        try expectNonfiniteAllPaths(c_no_rank, 0, 1);
    }
    // Positive control: bringing ids inside vocab and setting finite logits restores selection.
    for (0..4) |j| {
        words[2 + j] = @intCast(j + 1);
        words[2 + dt.lp_top + j] = @bitCast(@as(f32, @floatFromInt(4 - j)));
    }
    const ok: dt.Candidates = .{
        .words = std.mem.sliceAsBytes(&words),
        .projected = std.mem.sliceAsBytes(&hp_words),
        .topk = 4,
        .rank = rank,
        .predecessor = &zeros,
        .successor = &zeros,
    };
    var out: [1]u32 = undefined;
    try dt.chain(ok, 0, &out);
    try t.expectEqual(@as(u32, 1), out[0]);
}

test "draft_tree: out-of-vocab pending or candidate id is refused at exact vocab boundary and u32 max" {
    const rank = 2;
    const vocab = 4;
    const zeros: [vocab * rank]u16 = @splat(0);
    const hp: [rank]u16 = @splat(0);
    var words: [lp_words]u32 = @splat(0);
    for (0..2) |j| {
        words[2 + j] = @intCast(j);
        words[2 + dt.lp_top + j] = @bitCast(@as(f32, 2 - @as(f32, @floatFromInt(j))));
    }
    const base: dt.Candidates = .{
        .words = std.mem.sliceAsBytes(&words),
        .projected = std.mem.sliceAsBytes(&hp),
        .topk = 2,
        .rank = rank,
        .predecessor = &zeros,
        .successor = &zeros,
    };
    // Exact boundary on pending (pred == vocab).
    try expectNonfiniteAllPaths(base, vocab, 1);
    // Out-of-vocab candidate id (id == vocab and id == u32 max) even on non-winning slot.
    words[2 + 1] = vocab;
    try expectNonfiniteAllPaths(base, 0, 1);
    words[2 + 1] = 0xFFFF_FFFF;
    try expectNonfiniteAllPaths(base, 0, 1);
}

test "draft_tree: NaN and +inf logits or non-finite selector projections are refused" {
    const t = std.testing;
    const rank = 1;
    const vocab = 4;
    const zeros: [vocab * rank]u16 = @splat(0);
    var hp: [rank]u16 = .{0x3c00};
    var words: [lp_words]u32 = @splat(0);
    words[2 + 0] = 0;
    words[2 + 1] = 1;
    words[2 + dt.lp_top + 0] = @bitCast(std.math.nan(f32));
    words[2 + dt.lp_top + 1] = @bitCast(@as(f32, 1.0));
    const c: dt.Candidates = .{
        .words = std.mem.sliceAsBytes(&words),
        .projected = std.mem.sliceAsBytes(&hp),
        .topk = 2,
        .rank = rank,
        .predecessor = &zeros,
        .successor = &zeros,
    };
    try expectNonfiniteAllPaths(c, 0, 1);

    // +inf unary logit is also refused.
    words[2 + dt.lp_top + 0] = @bitCast(std.math.inf(f32));
    try expectNonfiniteAllPaths(c, 0, 1);

    // Non-finite bf16 selector projection with finite unary logits is refused.
    words[2 + dt.lp_top + 0] = @bitCast(@as(f32, 2.0));
    hp[0] = 0x7fc0;
    try expectNonfiniteAllPaths(c, 0, 1);

    // Non-finite DSpine table logit is refused.
    hp[0] = 0;
    const table = [2][2]f32{ .{ 1.0, std.math.nan(f32) }, .{ 0.0, 0.0 } };
    const table_c: dt.Candidates = .{
        .words = std.mem.sliceAsBytes(&words),
        .projected = std.mem.asBytes(&table),
        .topk = 2,
        .rank = 0,
        .predecessor = &.{},
        .successor = &.{},
        .table = true,
    };
    try expectNonfiniteAllPaths(table_c, 0, 1);

    // Partially masked row (valid -inf mixed with finite in-bounds id) stays valid.
    words[2 + dt.lp_top + 1] = @bitCast(-std.math.inf(f32));
    var out: [1]u32 = undefined;
    try dt.chain(c, 0, &out);
    try t.expectEqual(@as(u32, 0), out[0]);
}
