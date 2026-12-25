//! Host checks for the BF16 activation prefill route and expert buckets.
const std = @import("std");
const tile = @import("tfq6_moe_tile.zig");
const moe = @import("tfq6_moe.zig");
const plan = @import("tfq6_moe_plan.zig");
const t = std.testing;

const layer: moe.MoeLayer = .{
    .words = 0,
    .scales = 0,
    .su_sv = 0,
    .metas = 0,
    .dims = 2048,
    .inter = 2048,
    .experts = 256,
    .total_experts = 512,
    .prefers_a8 = true,
};

const enabled: tile.Request = .{
    .layer = layer,
    .kind = .batch_a8,
    .take = 2048,
    .top_k = 10,
    .mode = .swiglu_softcap,
    .input_f32 = false,
    .act_f32 = false,
    .output_f32 = true,
    .ahead = true,
};

test "CUDA TFQ v6: A8 tile: only an eligible call of enough rows after scratch splitting" {
    for ([_]usize{ 1, 4, 8, 16, 32, 63, 64, 256, 832, 1024, 1280, 1856, 2047, 2048, 2049 }) |n| {
        var req = enabled;
        req.take = n;
        const dp = plan.planMoeDispatch(layer, n, 10, n * 10 * 2048 * 2, false, true);
        try t.expectEqual(plan.MoeDispatchKind.batch_a8, dp.kind);
        try t.expectEqual(@as(u32, 16), dp.tile_bm);
        try t.expectEqual(n >= tile.min_rows, req.use32());
    }
    inline for (.{ "input_f32", "act_f32", "output_f32", "ahead" }) |field| {
        var req = enabled;
        @field(req, field) = !@field(req, field);
        try t.expect(!req.use32());
    }
    inline for (.{ "dims", "inter", "total_experts" }) |field| {
        var req = enabled;
        @field(req.layer, field) /= 2;
        try t.expect(!req.use32());
    }
    var req = enabled;
    // an expert's rows do not depend on how many ranks share the experts, so any rank's range takes the strip
    for ([_][2]u32{ .{ 0, 512 }, .{ 256, 256 }, .{ 341, 171 }, .{ 384, 128 } }) |own| {
        req.layer.first_expert, req.layer.experts = own;
        try t.expect(req.use32());
    }
    req.layer.prefers_a8 = false;
    try t.expect(!req.use32());
    req = enabled;
    req.mode = .swiglu_plain;
    try t.expect(!req.use32());
    req = enabled;
    req.top_k = 8;
    try t.expect(!req.use32());
    for ([_]plan.MoeDispatchKind{ .a8_32_pre, .a8_32, .smem_dedup, .smem_solo, .batch_a8, .batch_a16, .solo }) |kind| {
        req = enabled;
        req.kind = kind;
        try t.expectEqual(kind == .batch_a8, req.use32());
    }
}

test "CUDA TFQ v6: A8 tile: disjoint X regions and exact pair and width limits" {
    const xq = @import("tfq6_moe_xq.zig");
    var k: @import("tfq6.zig").Kernels = undefined;
    k.moe_xq_pairs = 20480;
    k.moe_xq_width = 2048;
    k.moe_xq = null;
    try t.expect(!xq.fits(&k, layer, 20480));
    k.moe_xq = .{ .d = undefined, .ptr = 0x1000, .len = 86507520 };
    try t.expect(xq.fits(&k, layer, 20480));
    try t.expect(!xq.fits(&k, layer, 20481));
    const q = xq.regions(&k);
    try t.expectEqual(q.gate + 20480 * 2048, q.up);
    try t.expectEqual(q.up + 20480 * 2048, q.gate_sc);
    try t.expectEqual(q.gate_sc + 20480 * 64, q.up_sc);
    try t.expectEqual(q.gate + k.moe_xq.?.len, q.up_sc + 20480 * 64);
    k.moe_xq_width -= 128;
    try t.expect(!xq.fits(&k, layer, 20480));
}

fn checkCoverage(count: usize, bm: usize, drop: bool) bool {
    var seen: [65]bool = @splat(false);
    for (0..(count + bm - 1) / bm) |block| {
        const start = block * bm;
        const n = @min(count - start, bm);
        for (0..(bm / 16)) |part| {
            const first = part * 16;
            if (first >= n) continue;
            for (first..@min(first + 16, n)) |i| {
                if (drop and i == 16) continue;
                if (seen[start + i]) return false;
                seen[start + i] = true;
            }
        }
    }
    for (seen, 0..) |hit, i| if (hit != (i < count)) return false;
    return true;
}

test "CUDA TFQ v6: A8 tile: boundary pairs, skipped rank bucket, launch bound and a dropped pair" {
    for ([_]usize{ 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65 }) |n| {
        try t.expect(checkCoverage(n, 16, false));
        try t.expect(checkCoverage(n, 32, false));
        if (n >= 17) try t.expect(!checkCoverage(n, 32, true));
    }
    try t.expectEqual(@as(u32, 1520), try moe.maxTiles(2048, 10, 256, 16));
    try t.expectEqual(@as(u32, 888), try moe.maxTiles(2048, 10, 256, 32));
    try t.expectEqual(@as(u32, 880), try moe.maxTiles(1024, 10, 256, 16));
    try t.expectEqual(@as(u32, 640), try moe.maxTiles(2048, 10, 0, 32));
    try t.expectEqual(@as(usize, 20480 * 16), try moe.tilesRegionBytes(20480));
}
