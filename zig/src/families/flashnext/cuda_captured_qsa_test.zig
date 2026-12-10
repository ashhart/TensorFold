//! Captured BF16 kernels cannot consume FP8 indexer buffers.
const std = @import("std");
const aot = @import("cuda").aot;
const flash = @import("cuda_launch.zig");
const Tri = flash.Tri;
const Pg = flash.Pg;

test "captured dispatch keeps FP8 QSA out of captured-only tools" {
    if (!@import("cuda_qsa_cache.zig").NS(flash.shape).fp8) return error.SkipZigTest;
    var set: aot.Set = undefined;
    const t: Tri = .{ .set = &set, .s = undefined };
    try std.testing.expectError(error.NativeGlueRequired, t.attnPrep(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 1, 0, .full, .{}));
    try std.testing.expectError(error.NativeGlueRequired, t.qsaPool(0, 0, 0, 0, 0, 1e-6, 1, .{}));
    try std.testing.expectError(error.NativeGlueRequired, t.qsaScores(0, 0, 0, 0, 16, 1, 1, .{}));
}

test "a paged launch never reaches a captured entry" {
    var set: aot.Set = undefined;
    const t: Tri = .{ .set = &set, .s = undefined };
    const pg: Pg = .{ .pt = 64, .ps = 1, .ptok = 32 };
    try std.testing.expectError(error.PagedCapturedGlue, t.attnPrep(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 1, 0, .full, pg));
    try std.testing.expectError(error.PagedCapturedGlue, t.qsaPool(0, 0, 0, 0, 0, 1e-6, 1, pg));
    try std.testing.expectError(error.PagedCapturedGlue, t.qsaScores(0, 0, 0, 0, 16, 1, 1, pg));
    try std.testing.expectError(error.PagedCapturedGlue, t.attnChunks(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, .full, 1, true, pg));
    try std.testing.expectError(error.NoGlue, t.attnFused(0, 0, 0, 0, 0, 0, 0, 0, 1, .full, pg));
}

test "a captured entry takes the whole layer's heads only" {
    var set: aot.Set = undefined;
    const t: Tri = .{ .set = &set, .s = undefined };
    try std.testing.expectError(error.RowShape, t.attnPrep(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 1, 0, .half, .{}));
    try std.testing.expectError(error.RowShape, t.attnChunks(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, .half, 1, true, .{}));
    try std.testing.expectError(error.RowShape, t.attnMerge(0, 0, 0, 0, 0, 0, 0, 1, .half, true));
}

const glue = @import("cuda_glue.zig").NS(flash.shape);
const wt = @import("cuda_prompt_wt.zig").NS(flash.shape);
const entryBit = glue.entryBit;
const qsaOwnedMask = glue.qsaOwnedMask;

test "every entry point has its own bit" {
    try std.testing.expectEqual(@as(u32, 1), entryBit("_embed"));
    try std.testing.expectEqual(@as(u32, 1) << 16, entryBit("_topk_rows"));
}

test "captured dispatch keeps FP8 QSA producers and consumers on the matching glue" {
    const want = if (wt.qsa_fp8) entryBit("_attn_prep") | entryBit("_pool") | entryBit("_scores") else 0;
    try std.testing.expectEqual(want, qsaOwnedMask(wt.qsa_cache_descriptor));
}

const Glue = flash.Glue;
const glue_ = glue;

test "prompt tiles retain per-operation ownership" {
    var set: aot.Set = undefined;
    var own: Glue = undefined;
    var t: Tri = .{ .own = &own, .s = undefined };
    try std.testing.expect(t.readoutTilesOwned());
    try std.testing.expect(t.fusedAttentionOwned());
    try std.testing.expect(t.pagesOwned());
    t.set = &set;
    t.own = null;
    try std.testing.expect(!t.readoutTilesOwned());
    try std.testing.expect(!t.fusedAttentionOwned());
    try std.testing.expect(!t.pagesOwned());
    t.own = &own;
    const entries_ = .{ "_qmm_hcdown", "_hc_reduce_act", "_qmm_upmix", "_chunks", "_merge" };
    for (0..32) |mask| {
        own.mixed = 0;
        inline for (entries_, 0..) |name, i| {
            if (mask & (@as(usize, 1) << i) != 0) own.mixed |= glue_.entryBit(name);
        }
        try std.testing.expectEqual(mask & 7 == 7, t.readoutTilesOwned());
        try std.testing.expectEqual(mask & 24 == 24, t.fusedAttentionOwned());
    }
    // pages need every cache launch ours: prep, pooling, scores and chunks (the merge reads no cache)
    const cache = .{ "_attn_prep", "_pool", "_scores", "_chunks" };
    for (0..16) |mask| {
        own.mixed = 0;
        inline for (cache, 0..) |name, i| {
            if (mask & (@as(usize, 1) << i) != 0) own.mixed |= glue_.entryBit(name);
        }
        try std.testing.expectEqual(mask == 15, t.pagesOwned());
    }
}

test "Pg lays out as flashnext_attn.cu's: the table, elements a page at 8, positions a page at 16, 24 bytes" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Pg));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(Pg, "ps"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Pg, "ptok"));
}
