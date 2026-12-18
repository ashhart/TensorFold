//! Pure SMEM aliasing bounds and launch dispatch planner for TFQ MoE kernels.
const std = @import("std");
const moe = @import("tfq6_moe.zig");

pub const smem_gu_dedup_u32: usize = 2560;
pub const smem_down_dedup_u32: usize = 2048;
pub const smem_slots_u32: usize = 4;
pub const smem_gu_dedup_bytes: usize = (smem_gu_dedup_u32 + smem_slots_u32) * 4;
pub const smem_down_dedup_bytes: usize = (smem_down_dedup_u32 + smem_slots_u32) * 4;
pub const smem_gu_dedup_yg_u32_off: usize = 2048;
pub const smem_pre64_stage_bytes: usize = 2 * 64 * 144 + 2 * 1024 * 4 + 2 * 64 * 4;
pub const smem_pre64_y_bytes: usize = 64 * 128 * 4;
pub const smem_down_a8_64_bytes: usize = @max(smem_pre64_stage_bytes, smem_pre64_y_bytes) + 64 * 4;

pub const MoeDispatchKind = enum { a8_32_pre, a8_32, smem_dedup, smem_solo, batch_a8, batch_a16, solo };

pub const MoeDispatchPlan = struct {
    kind: MoeDispatchKind,
    tile_bm: u32,
    down_tile_bm: u32,
    act_i8_bytes: usize,
    act_sc_bytes: usize,
    gx_i8_bytes: usize,
    gx_sc_bytes: usize,
    prep_grid_x: u32,
    gu_grid_x: u32,
    down_grid_x: u32,
};

pub fn planMoeDispatch(l: moe.MoeLayer, take: usize, top_k: u32, act_bytes: usize, act_fp32: bool, can_batch: bool) MoeDispatchPlan {
    const slots_u: usize = take * @as(usize, top_k);
    const act_i8_b = std.mem.alignForward(usize, slots_u * l.inter, 256);
    const act_sc_b = std.mem.alignForward(usize, slots_u * (l.inter >> 7) * 4, 256);
    const gx_i8_b = std.mem.alignForward(usize, slots_u * l.dims, 256);
    const gx_sc_b = std.mem.alignForward(usize, slots_u * (l.dims >> 7) * 4, 256);
    const smem_need = 2 * (gx_i8_b + gx_sc_b) + act_i8_b + act_sc_b;
    const use_a8_32 = l.prefers_a8 and act_fp32 and can_batch and take >= 17 and (act_i8_b + act_sc_b) <= act_bytes;
    const use_smem_dec = l.prefers_a8 and act_fp32 and take >= 1 and take <= 16 and smem_need <= act_bytes;
    const kind: MoeDispatchKind = if (l.prefers_a8) blk: {
        if (use_a8_32) break :blk if (smem_need <= act_bytes) .a8_32_pre else .a8_32;
        if (use_smem_dec) break :blk if (take >= 2 and can_batch) .smem_dedup else .smem_solo;
        break :blk if (can_batch) .batch_a8 else .solo;
    } else if (can_batch and take >= 5)
        .batch_a16
    else
        .solo;
    const tile_bm: u32 = switch (kind) {
        .a8_32_pre, .a8_32 => 32,
        .smem_dedup => 4,
        .batch_a8 => moe.tile_bm_prefill,
        .batch_a16 => moe.pickTileBm(take, top_k, l.experts),
        .smem_solo, .solo => 1,
    };
    const down_tile_bm: u32 = if ((kind == .a8_32_pre or kind == .a8_32) and take >= 3072) 64 else tile_bm;
    return .{
        .kind = kind,
        .tile_bm = tile_bm,
        .down_tile_bm = down_tile_bm,
        .act_i8_bytes = act_i8_b,
        .act_sc_bytes = act_sc_b,
        .gx_i8_bytes = gx_i8_b,
        .gx_sc_bytes = gx_sc_b,
        .prep_grid_x = ((l.dims >> 7) + 3) / 4,
        .gu_grid_x = l.inter >> 7,
        .down_grid_x = l.dims >> 7,
    };
}
