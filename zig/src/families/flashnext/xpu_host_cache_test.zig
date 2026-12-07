//! Host tests for XPU_HOST_CACHE=1: slab alignment, multi-shape sizing, budget resolution and chunk math.
const std = @import("std");
const ld = @import("xpu_load.zig");
const hc = @import("xpu_host_cache.zig");

const t = std.testing;

fn expectedSum(shp: ld.TpShape, tp: usize, has_mtp: bool, at: u32) u64 {
    const conv_b: u64 = (ld.gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: u64 = shp.nv * 128 * 128 * 4;
    const kv_b: u64 = @as(u64, at) * shp.nkv * ld.head_dim * 2;
    const ik_b: u64 = @as(u64, at) * ld.index_dim * 2;
    const pl_b: u64 = @as(u64, (at + 3) / 4) * ld.index_dim * 2;
    const attn_total: u64 = shp.model.attention() + @as(u64, @intFromBool(has_mtp));
    const per_rank = shp.model.linear() * (conv_b + st_b) + attn_total * (2 * kv_b + ik_b + pl_b) + (ld.ple_tail_n + 1) * shp.model.wide() * 2;
    return per_rank * @as(u64, tp);
}

test "host slab layout: 64-byte-aligned, non-overlapping and exact across 125B and 35B shapes" {
    const shapes = [_]ld.geometry.Shape{ ld.geometry.flash_next, ld.geometry.qwen4_fp8 };
    for (shapes) |model| {
        for ([_]usize{ 1, 2, 4 }) |tp| {
            if (model.format == .fp8 and tp == 1) continue;
            const shp = try ld.TpShape.forModel(model, tp);
            for ([_]bool{ false, true }) |has_mtp| {
                for ([_]u32{ 0, 1, 3, 4, 1024, 65536 }) |at| {
                    var parts: [1024]hc.SlabPart = undefined;
                    const n = hc.slabParts(shp, tp, has_mtp, at, &parts);
                    try t.expect(n > 0);
                    var cursor: usize = 0;
                    var sum: u64 = 0;
                    for (parts[0..n]) |p| {
                        try t.expectEqual(@as(usize, 0), p.offset % 64);
                        try t.expect(p.offset >= cursor);
                        cursor = p.offset + p.len;
                        sum += p.len;
                    }
                    const layout = hc.slabLayout(shp, tp, has_mtp, at);
                    try t.expectEqual(std.mem.alignForward(usize, cursor, 4096), layout);
                    try t.expectEqual(@as(usize, 0), layout % 4096);
                    try t.expectEqual(expectedSum(shp, tp, has_mtp, at), sum);
                    try t.expect(layout >= sum);
                }
            }
        }
    }
}

test "host slab round-trip preserves exact bytes across every part" {
    const shp = try ld.TpShape.forModel(ld.geometry.qwen4_fp8, 2);
    const total = hc.slabLayout(shp, 2, true, 17);
    const slab = try t.allocator.alloc(u8, total);
    defer t.allocator.free(slab);
    @memset(slab, 0);
    var parts: [1024]hc.SlabPart = undefined;
    const n = hc.slabParts(shp, 2, true, 17, &parts);
    for (parts[0..n], 0..) |p, idx| {
        const tag: u8 = @truncate(idx * 31 + 7);
        @memset(slab[p.offset .. p.offset + p.len], tag);
    }
    for (parts[0..n], 0..) |p, idx| {
        const tag: u8 = @truncate(idx * 31 + 7);
        for (slab[p.offset .. p.offset + p.len]) |b| try t.expectEqual(tag, b);
    }
}

test "resolveCacheBudget: host mode ignores VRAM clamp and VRAM mode preserves legacy clamp" {
    const gib: u64 = 1 << 30;
    try t.expectEqual(@as(u64, 0), hc.resolveCacheBudget(true, false, 16 * gib, 0, 2 * gib, 1));
    try t.expectEqual(@as(u64, 0), hc.resolveCacheBudget(false, false, 16 * gib, 20 * gib, 2 * gib, 2));
    try t.expectEqual(@as(u64, 16 * gib), hc.resolveCacheBudget(true, true, 16 * gib, 0, 2 * gib, 1));
    try t.expectEqual(@as(u64, 16 * gib), hc.resolveCacheBudget(true, true, 16 * gib, 1 * gib, 2 * gib, 4));
    try t.expectEqual(@as(u64, 0), hc.resolveCacheBudget(false, true, 8 * gib, 2 * gib, 2 * gib, 2));
    try t.expectEqual(@as(u64, 6 * gib), hc.resolveCacheBudget(false, true, 8 * gib, 5 * gib, 2 * gib, 2));
    try t.expectEqual(@as(u64, 16 * gib), hc.resolveCacheBudget(false, true, 8 * gib, 14 * gib, 2 * gib, 2));
}

test "saveChunks: exact coverage for zero, small, aligned and oversized transfers" {
    var out: [16]hc.SaveChunk = undefined;
    try t.expectEqual(@as(usize, 0), hc.saveChunks(0, 32, &out));
    try t.expectEqual(@as(usize, 1), hc.saveChunks(17, 32, &out));
    try t.expectEqual(hc.SaveChunk{ .off = 0, .len = 17 }, out[0]);
    try t.expectEqual(@as(usize, 3), hc.saveChunks(96, 32, &out));
    try t.expectEqual(hc.SaveChunk{ .off = 64, .len = 32 }, out[2]);
    const n = hc.saveChunks(100, 32, &out);
    try t.expectEqual(@as(usize, 4), n);
    try t.expectEqual(hc.SaveChunk{ .off = 96, .len = 4 }, out[3]);
}
