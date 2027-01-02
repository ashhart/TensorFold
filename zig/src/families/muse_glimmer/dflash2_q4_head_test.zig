//! Pure-CPU host unit tests for batched DFlash-2 Q4_g64 NAX lm_head selection and dispatch planning.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");

fn fakePipe(tag: usize) mtl.Pipeline {
    return .{ .id = @ptrFromInt(tag) };
}

fn emptyPipes() mg.dflash2.DfPipelines {
    const d = fakePipe(0x10);
    return .{
        .tap = d,
        .block_embed = d,
        .qk_norm_rope_kv = d,
        .tree_qk_norm_rope_kv = d,
        .conv_prep = d,
        .conv_finish_add = d,
        .attn = d,
        .softcap_topk_p1 = d,
        .topk_p2 = d,
        .walk = d,
        .tree_edges = d,
    };
}

test "dflash2 q4 lm_head: selectQ4LmHeadBm enforces bounds and !has_nax fallback" {
    const Df = mg.dflash2.DfPipelines;
    for ([_]u32{ 0, 1, 15, 16, 17, 30, 32, 33, 45, 60, 64, 65, 75, 120, 128, 129 }) |r| {
        try std.testing.expectEqual(@as(u32, 0), Df.selectQ4LmHeadBm(r, false));
    }
    try std.testing.expectEqual(@as(u32, 0), Df.selectQ4LmHeadBm(0, true));
    try std.testing.expectEqual(@as(u32, 0), Df.selectQ4LmHeadBm(129, true));
    for ([_]struct { r: u32, bm: u32 }{
        .{ .r = 1, .bm = 16 },   .{ .r = 15, .bm = 16 }, .{ .r = 16, .bm = 16 },
        .{ .r = 17, .bm = 32 },  .{ .r = 30, .bm = 32 }, .{ .r = 32, .bm = 32 },
        .{ .r = 33, .bm = 64 },  .{ .r = 45, .bm = 64 }, .{ .r = 60, .bm = 64 },
        .{ .r = 64, .bm = 64 },  .{ .r = 65, .bm = 64 }, .{ .r = 120, .bm = 64 },
        .{ .r = 128, .bm = 64 },
    }) |tc| {
        try std.testing.expectEqual(tc.bm, Df.selectQ4LmHeadBm(tc.r, true));
    }
}

test "dflash2 q4 lm_head: q4LmHeadPipeForRows covers boundaries and m4->m2->m1->null fallback" {
    var p = emptyPipes();
    for ([_]u32{ 0, 1, 15, 30, 60, 128, 129 }) |r| {
        try std.testing.expect(p.q4LmHeadPipeForRows(r) == null);
    }

    p.q4_nax_f32 = fakePipe(0x410);
    p.q4_nax_m2_f32 = fakePipe(0x420);
    p.q4_nax_m4_f32 = fakePipe(0x440);

    try std.testing.expect(p.q4LmHeadPipeForRows(0) == null);
    try std.testing.expect(p.q4LmHeadPipeForRows(129) == null);
    for ([_]struct { r: u32, bm: u32, tag: usize }{
        .{ .r = 1, .bm = 16, .tag = 0x410 },   .{ .r = 15, .bm = 16, .tag = 0x410 },
        .{ .r = 16, .bm = 16, .tag = 0x410 },  .{ .r = 17, .bm = 32, .tag = 0x420 },
        .{ .r = 30, .bm = 32, .tag = 0x420 },  .{ .r = 32, .bm = 32, .tag = 0x420 },
        .{ .r = 33, .bm = 64, .tag = 0x440 },  .{ .r = 45, .bm = 64, .tag = 0x440 },
        .{ .r = 60, .bm = 64, .tag = 0x440 },  .{ .r = 64, .bm = 64, .tag = 0x440 },
        .{ .r = 120, .bm = 64, .tag = 0x440 }, .{ .r = 128, .bm = 64, .tag = 0x440 },
    }) |tc| {
        const got = p.q4LmHeadPipeForRows(tc.r).?;
        try std.testing.expectEqual(tc.bm, got.bm);
        try std.testing.expectEqual(@as(u32, 256), got.threads);
        try std.testing.expectEqual(fakePipe(tc.tag).id, got.pipe.id);
    }

    // Fallback chain: m4 -> m2 -> m1 -> null.
    p.q4_nax_m4_f32 = null;
    const fb_m2 = p.q4LmHeadPipeForRows(60).?;
    try std.testing.expectEqual(@as(u32, 32), fb_m2.bm);
    try std.testing.expectEqual(fakePipe(0x420).id, fb_m2.pipe.id);

    p.q4_nax_m2_f32 = null;
    const fb_m1 = p.q4LmHeadPipeForRows(60).?;
    try std.testing.expectEqual(@as(u32, 16), fb_m1.bm);
    try std.testing.expectEqual(fakePipe(0x410).id, fb_m1.pipe.id);
    try std.testing.expectEqual(fakePipe(0x410).id, p.q4LmHeadPipeForRows(30).?.pipe.id);

    p.q4_nax_f32 = null;
    try std.testing.expect(p.q4LmHeadPipeForRows(60) == null);
    try std.testing.expect(p.q4LmHeadPipeForRows(30) == null);
    try std.testing.expect(p.q4LmHeadPipeForRows(15) == null);
}

test "dflash2 q4 lm_head: planQ4LmHeadBatched validates geometry and swizzles BM>16 grids" {
    const batch = mg.dflash2.batch;
    var p = emptyPipes();
    p.q4_nax_f32 = fakePipe(0x410);
    p.q4_nax_m2_f32 = fakePipe(0x420);
    p.q4_nax_m4_f32 = fakePipe(0x440);

    const H: u32 = 6656;
    const V: u32 = 202048;
    const n_tiles: usize = V / 16;

    // Invalid rows, zero dims, or misaligned K/N return null (clean fallback).
    try std.testing.expect(batch.planQ4LmHeadBatched(&p, 0, H, V) == null);
    try std.testing.expect(batch.planQ4LmHeadBatched(&p, 129, H, V) == null);
    try std.testing.expect(batch.planQ4LmHeadBatched(&p, 60, 0, V) == null);
    try std.testing.expect(batch.planQ4LmHeadBatched(&p, 60, H, 0) == null);
    try std.testing.expect(batch.planQ4LmHeadBatched(&p, 60, 256, V) == null);
    try std.testing.expect(batch.planQ4LmHeadBatched(&p, 60, H + 64, V) == null);
    try std.testing.expect(batch.planQ4LmHeadBatched(&p, 60, H, V + 8) == null);

    // S=1 (rows=15): BM=16 uses unswizzled (n_tiles, m_tiles, 1).
    const s1 = batch.planQ4LmHeadBatched(&p, 15, H, V).?;
    try std.testing.expectEqual(@as(u32, 16), s1.bm);
    try std.testing.expectEqual(@as(u32, 256), s1.threads);
    try std.testing.expectEqual(fakePipe(0x410).id, s1.pipe.id);
    try std.testing.expectEqual(n_tiles, s1.grid.width);
    try std.testing.expectEqual(@as(usize, 1), s1.grid.height);

    // S=2 (rows=30): BM=32 uses swizzled (m_tiles=1, n_tiles, 1).
    const s2 = batch.planQ4LmHeadBatched(&p, 30, H, V).?;
    try std.testing.expectEqual(@as(u32, 32), s2.bm);
    try std.testing.expectEqual(fakePipe(0x420).id, s2.pipe.id);
    try std.testing.expectEqual(@as(usize, 1), s2.grid.width);
    try std.testing.expectEqual(n_tiles, s2.grid.height);

    // S=3,4 (rows=45, 60, 64): BM=64 uses swizzled (m_tiles=1, n_tiles, 1).
    for ([_]u32{ 33, 45, 60, 64 }) |r| {
        const s4 = batch.planQ4LmHeadBatched(&p, r, H, V).?;
        try std.testing.expectEqual(@as(u32, 64), s4.bm);
        try std.testing.expectEqual(fakePipe(0x440).id, s4.pipe.id);
        try std.testing.expectEqual(@as(usize, 1), s4.grid.width);
        try std.testing.expectEqual(n_tiles, s4.grid.height);
    }

    // S=5..8 (rows=65, 75, 120, 128): BM=64 uses swizzled (m_tiles=2, n_tiles, 1).
    for ([_]u32{ 65, 75, 120, 128 }) |r| {
        const s8 = batch.planQ4LmHeadBatched(&p, r, H, V).?;
        try std.testing.expectEqual(@as(u32, 64), s8.bm);
        try std.testing.expectEqual(@as(usize, 2), s8.grid.width);
        try std.testing.expectEqual(n_tiles, s8.grid.height);
    }

    // When only m1 is available, multi-tile rows=60 uses unswizzled (n_tiles, 4, 1).
    p.q4_nax_m4_f32 = null;
    p.q4_nax_m2_f32 = null;
    const fb = batch.planQ4LmHeadBatched(&p, 60, H, V).?;
    try std.testing.expectEqual(@as(u32, 16), fb.bm);
    try std.testing.expectEqual(n_tiles, fb.grid.width);
    try std.testing.expectEqual(@as(usize, 4), fb.grid.height);
}
