//! TFQ v6's A8 X ahead of the batched A8 kernels: gate's and up's X (tf_tfq6_moe_prep_x_a8_pf) and down's act.
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const base = @import("tfq6.zig");
const MoeLayer = @import("tfq6_moe.zig").MoeLayer;

// staged loop 128-blocks (TFQ6_MOE_A8_STAGE_NBC): wider projections take the former loop and ignore xq
pub const xq_max_width: u32 = 16 * 128;

/// Down reuses the gate pair after all blocks of the gate and up kernel have finished.
pub const Regions = struct {
    gate: u64 = 0,
    gate_sc: u64 = 0,
    up: u64 = 0,
    up_sc: u64 = 0,

    pub fn args(r: Regions) [4]u64 {
        return .{ r.gate, r.gate_sc, r.up, r.up_sc };
    }
};

pub fn fits(k: *const base.Kernels, l: MoeLayer, pairs: u32) bool {
    return k.moe_xq != null and pairs <= k.moe_xq_pairs and @max(l.dims, l.inter) <= @min(k.moe_xq_width, xq_max_width);
}

pub fn regions(k: *const base.Kernels) Regions {
    const b = k.moe_xq.?.ptr;
    const codes: u64 = k.moe_xq_pairs * k.moe_xq_width;
    const scales: u64 = k.moe_xq_pairs * (k.moe_xq_width / 128) * 4;
    return .{ .gate = b, .gate_sc = b + 2 * codes, .up = b + codes, .up_sc = b + 2 * codes + scales };
}

pub fn xqRegions(k: *const base.Kernels) [4]u64 {
    return regions(k).args();
}

/// tf_tfq6_moe_a8_xq: `pairs` pairs' act rows ([pairs][l.inter]) for down, as down's staged loop quantizes them.
pub fn launchA8Xq(k: *const base.Kernels, stream: Stream, l: MoeLayer, act: u64, in_f32: bool, picks: u64, top_k: u32, pick_stride: u32, q: u64, qs: u64, pairs: u32) !void {
    if (l.inter == 0 or l.inter % 128 != 0 or top_k == 0) return error.InvalidTfq6Geometry;
    var a: launch_.Args = .{};
    a.add(act);
    a.add(l.inter);
    a.add(@as(u32, @intFromBool(in_f32)));
    a.add(picks);
    a.add(top_k);
    a.add(pick_stride);
    a.add(l.metas);
    a.add(l.experts);
    a.add(l.su_sv);
    a.add(q);
    a.add(qs);
    a.add(pairs);
    const warps: u64 = @as(u64, pairs) * (l.inter >> 7);
    try launch_.launch(k.moe_a8_xq, .{ .grid = .{ .x = @intCast((warps + 7) / 8) }, .block = .{ .x = 256 } }, stream, &a);
}
