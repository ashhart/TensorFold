//! TF_QWEN_MERGE_WIDE: the decode attention merge with a thread per head value, byte for byte the warp merge's.
const std = @import("std");
const cuda = @import("cuda");
const platform = @import("sys");
const sig = @import("cuda_signatures.zig");

pub const Merge = struct {
    wide: ?cuda.Function = null,
    check: ?cuda.Function = null,
    verify: u32 = 0, // TF_QWEN_MERGE_WIDE_VERIFY: 1 compares the live rows with the warp merge's, 2 plants one difference

    pub fn resolve(mod: cuda.Module) !Merge {
        if (!try platform.environment.read(bool, "TF_QWEN_MERGE_WIDE", false)) return .{};
        const verify = try platform.environment.read(u32, "TF_QWEN_MERGE_WIDE_VERIFY", 0);
        return .{ .wide = try mod.function("tf_q35_attn_merge_wide"), .check = if (verify != 0) try mod.function("tf_q35_merge_check") else null, .verify = verify };
    }
};

/// The warp merge's bytes into the logits scratch, then the live rows compared with the wide merge's in e.y.
pub fn check(e: anytype, total: usize, width: usize, t_params: u64) !void {
    const g = e.g;
    const geo = e.geo;
    const t = e.tables.ptr;
    const E = @import("cuda_engine.zig").Engine;
    const args = .{ geo, e.pm, e.pl, e.po, t + E.segs_at, t + E.rowseg_at, t + E.rowanc_at, t_params, e.logits };
    sig.check(sig.attn_merge, @TypeOf(args));
    try e.run(e.fns.attn_merge, .{ g.q_heads, total, 1 }, .{ 32, 1, 1 }, args);
    try e.run(e.merge.check.?, .{ total, 1, 1 }, .{ 256, 1, 1 }, .{ e.y, e.logits, @as(c_int, @intCast(width)), t_params, @as(c_int, @intFromBool(e.merge.verify == 2)) });
}
