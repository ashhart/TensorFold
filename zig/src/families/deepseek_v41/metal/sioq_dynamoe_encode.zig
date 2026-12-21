//! Compute encoder dispatch for POP25/CPT/PRQ cold experts on Metal.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ks = @import("kernel_sources");
const env = @import("sys").environment;
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;
const host = @import("dsv41");
const sioq_math = host.sioq_v098_math;
const experts_mod = @import("experts.zig");
const weights_mod = @import("weights.zig");
const e8m0_lut = @import("e8m0_lut.zig");
const Config = host.config.Config;
const ExpertPtrs = experts_mod.ExpertPtrs;

const main_mod = @import("sioq_dynamoe.zig");
const DynaMoE = main_mod.DynaMoE;
const meta = @import("sioq_dynamoe_meta.zig");
const cfg = @import("sioq_dynamoe_cfg.zig");
const posix_c = meta.posix_c;
const O_RDONLY = meta.O_RDONLY;
const O_WRONLY_CREAT_TRUNC = meta.O_WRONLY_CREAT_TRUNC;
const F_NOCACHE = meta.F_NOCACHE;
const SEEK_END = meta.SEEK_END;
const SIOQ_ROT_NONE = meta.SIOQ_ROT_NONE;
const SIOQ_ROT_H128 = meta.SIOQ_ROT_H128;
const MAX_LAYERS = meta.MAX_LAYERS;
const MAX_EXPERTS = meta.MAX_EXPERTS;
const STAGING_SLOTS = meta.STAGING_SLOTS;
const MIN_LAYER_FLOOR = meta.MIN_LAYER_FLOOR;
const GRACE_STEPS = meta.GRACE_STEPS;
const Q_CAP = meta.Q_CAP;
const Q_MASK = meta.Q_MASK;
const OFF_W1P = meta.OFF_W1P;
const OFF_W1S = meta.OFF_W1S;
const OFF_W3P = meta.OFF_W3P;
const OFF_W3S = meta.OFF_W3S;
const OFF_W2P = meta.OFF_W2P;
const OFF_W2S = meta.OFF_W2S;
const OFF_W2S_REL = meta.OFF_W2S_REL;
const SLOT_BYTES = meta.SLOT_BYTES;
const Mode = meta.Mode;
const CommitMode = meta.CommitMode;
const MixedExpertMeta = meta.MixedExpertMeta;
const TensorView = meta.TensorView;
const LayerViews = meta.LayerViews;
const FwhtArgs = meta.FwhtArgs;
const UpArgs = meta.UpArgs;
const DownArgs = meta.DownArgs;
const TallyArgs = meta.TallyArgs;
const CombInvFwhtArgs = meta.CombInvFwhtArgs;
const InvFwhtYrArgs = meta.InvFwhtYrArgs;
const SpinLock = meta.SpinLock;
const ColdShard = meta.ColdShard;
const HiLayerFile = meta.HiLayerFile;
const PoolSlot = meta.PoolSlot;
const SwapJob = meta.SwapJob;
const INVALID_SLOT = meta.INVALID_SLOT;
const isTrellisOrMixed = meta.isTrellisOrMixed;
const hasRotation = meta.hasRotation;

pub fn shouldTallyPrefill(dm: *const DynaMoE) bool {
    return (dm.has_hi and dm.mode == .adaptive and dm.prefill_promote) or dm.dump_tally_path != null;
}

pub fn encodeTally(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32, slots: experts_mod.Ref, nslots: experts_mod.Ref) void {
    const want_tally = (dm.has_hi and (dm.mode == .adaptive or dm.stats_verbose)) or dm.dump_tally_path != null;
    if (!want_tally or layer >= dm.num_layers) return;
    e.setPipeline(dm.p_tally);
    e.setBuffer(slots.buf, slots.off, 0);
    e.setBuffer(nslots.buf, nslots.off, 1);
    e.setBuffer(dm.tally_buf, 0, 2);
    e.setValue(TallyArgs{ .layer = layer, .experts = dm.num_experts }, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn isFastCptRate(r: u16) bool {
    return (r >= 8 and r <= 14) or r == 16;
}

/// W2: True when all active experts in `layer` are cold rotated trellis experts sharing `signs_l_w2`, allowing
pub fn canAmortizeDownRot(dm: *const DynaMoE, layer: u32, run_hot: bool) bool {
    if (!dm.use_w2_amort) return false;
    if (run_hot and dm.layer_hot_count[layer] > 0) return false;
    const lv = &dm.layers[layer];
    return isTrellisOrMixed(lv.w2.tier) and hasRotation(lv.w2);
}

pub fn encodeInvFwhtYr(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32, yr: experts_mod.Ref, rows: u32) void {
    const lv = &dm.layers[layer];
    e.setPipeline(dm.p_inv_fwht_yr);
    e.setBuffer(yr.buf, yr.off, 0);
    e.setBuffer(dm.signs_buf, lv.signs_l_w2_off, 1);
    e.setValue(InvFwhtYrArgs{ .rows = rows, .hidden = dm.hidden }, 2);
    e.dispatchGroups(mtl.Size.of(dm.hidden / 128, rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn encodeCombineInvFwht(
    dm: *const DynaMoE,
    e: mtl.ComputeEncoder,
    layer: u32,
    eout: experts_mod.Ref,
    route: experts_mod.Route,
    topk: u32,
    per_group: u32,
    rows: u32,
) void {
    const lv = &dm.layers[layer];
    e.setPipeline(dm.p_combine_inv_fwht);
    e.setBuffer(eout.buf, eout.off, 0);
    e.setBuffer(route.where.buf, route.where.off, 1);
    e.setBuffer(route.ids.buf, route.ids.off, 2);
    e.setBuffer(dm.signs_buf, lv.signs_l_w2_off, 3);
    e.setBuffer(dm.x_rot, 0, 4);
    e.setValue(CombInvFwhtArgs{ .rows = rows, .hidden = dm.hidden, .topk = topk, .per_group = per_group }, 5);
    e.dispatchGroups(mtl.Size.of(dm.hidden / 128, rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn needsFwhtX(dm: *const DynaMoE, layer: u32) bool {
    return hasRotation(dm.layers[layer].w1);
}

pub fn encodeFwhtX(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32, hn2: experts_mod.Ref, rows: u32) void {
    if (!dm.needsFwhtX(layer)) return;
    const lv = &dm.layers[layer];
    e.setPipeline(dm.p_fwht_x);
    e.setBuffer(hn2.buf, hn2.off, 0);
    e.setBuffer(dm.signs_buf, lv.signs_r_in_off, 1);
    e.setBuffer(dm.x_rot, 0, 2);
    e.setValue(FwhtArgs{
        .rows = rows,
        .hidden = dm.hidden,
        .use_rot = 1,
    }, 3);
    e.dispatchGroups(mtl.Size.of(dm.hidden / 128, rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn encodeUp(
    dm: *const DynaMoE,
    e: mtl.ComputeEncoder,
    layer: u32,
    table: mtl.Buffer,
    route: experts_mod.Route,
    hn2: experts_mod.Ref,
    hot_act: experts_mod.Ref,
    rows: u32,
    allow_mma: bool,
) void {
    const lv = &dm.layers[layer];
    const w1_rot = hasRotation(lv.w1);
    const w3_rot = hasRotation(lv.w3);
    const w2_rot = hasRotation(lv.w2);
    const use_bf16_x = !dm.needsFwhtX(layer);
    const max_slots = @min(dm.num_experts, rows * dm.topk);
    const can_mma = allow_mma and rows >= 8 and
        isTrellisOrMixed(lv.w1.tier) and
        isTrellisOrMixed(lv.w3.tier);
    const base_args = UpArgs{
        .hidden = dm.hidden,
        .inter = dm.inter,
        .experts = dm.num_experts,
        .topk = dm.topk,
        .rate_q4_w1 = lv.w1.rate_q4,
        .rate_q4_w3 = lv.w3.rate_q4,
        .state_bits = lv.w1.state_bits,
        .limit = dm.swiglu_limit,
        .per_expert_data_w1 = lv.w1.per_expert_data,
        .per_expert_data_w3 = lv.w3.per_expert_data,
        .per_expert_scale_w1 = @intCast(lv.w1.per_expert_scale),
        .per_expert_scale_w3 = @intCast(lv.w3.per_expert_scale),
        .tier_w1 = lv.w1.tier,
        .tier_w3 = lv.w3.tier,
        .cb_w1 = lv.w1.codebook,
        .cb_w3 = lv.w3.codebook,
        .rot_l_w1 = if (isTrellisOrMixed(lv.w1.tier) and w1_rot) 1 else 0,
        .rot_l_w3 = if (isTrellisOrMixed(lv.w3.tier) and w3_rot) 1 else 0,
        .rot_r_w2 = if (w2_rot) 1 else 0,
        .state_bits_w3 = lv.w3.state_bits,
        .x_is_bf16 = if (use_bf16_x) 1 else 0,
        .max_count = 0xFFFFFFFF,
        .scale_mode_w1 = lv.w1.scale_mode,
        .scale_mode_w3 = lv.w3.scale_mode,
        .meta_base_w1 = lv.w1.meta_base,
        .meta_base_w3 = lv.w3.meta_base,
    };
    e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.data_off, 0);
    e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.scale_off, 1);
    e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.data_off, 2);
    e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.scale_off, 3);
    if (use_bf16_x) {
        e.setBuffer(hn2.buf, hn2.off, 4);
    } else {
        e.setBuffer(dm.x_rot, 0, 4);
    }
    e.setBuffer(table, 0, 5);
    e.setBuffer(route.slots.buf, route.slots.off, 6);
    e.setBuffer(route.nslots.buf, route.nslots.off, 7);
    e.setBuffer(route.pairs.buf, route.pairs.off, 8);
    e.setBuffer(route.weights.buf, route.weights.off, 9);
    const up_lut_is_fp8 = (lv.w1.codebook == @backingInt(sioq.Codebook.cpt_fp8)) or
        (lv.w1.codebook != @backingInt(sioq.Codebook.cpt_i8) and lv.w3.codebook == @backingInt(sioq.Codebook.cpt_fp8));
    const up_lut12 = if (up_lut_is_fp8) dm.cpt_lut12_fp8 else dm.cpt_lut12;
    e.setBuffer(dm.signs_buf, lv.signs_l_w1_off, 10);
    e.setBuffer(dm.signs_buf, lv.signs_l_w3_off, 11);
    e.setBuffer(dm.signs_buf, lv.signs_r_w2_off, 12);
    e.setBuffer(dm.act_rot, 0, 13);
    e.setBuffer(up_lut12, 0, 15);
    e.setBuffer(hot_act.buf, hot_act.off, 16);
    e.setBuffer(dm.mixed_meta_buf, 0, 17);
    const can_cpt12_up = !w1_rot and !w3_rot and !w2_rot and
        isTrellisOrMixed(lv.w1.tier) and isTrellisOrMixed(lv.w3.tier) and
        lv.w1.codebook == lv.w3.codebook and
        (lv.w1.codebook == @backingInt(sioq.Codebook.cpt_i8) or lv.w1.codebook == @backingInt(sioq.Codebook.cpt_fp8)) and
        lv.w1.state_bits == 12 and lv.w3.state_bits == 12 and
        lv.w1.all_fast_cpt and lv.w3.all_fast_cpt;
    const is_cpt_fp8_up = (lv.w1.codebook == @backingInt(sioq.Codebook.cpt_fp8));
    const can_s32_up = dm.use_cpt_s32 and can_cpt12_up and (!is_cpt_fp8_up or dm.p_up_dec_s32_f16 != null);
    if (can_mma) {
        if (dm.use_cpt_nax) {
            const can_bf64_up = dm.use_cpt_nax_bf64 and can_cpt12_up and use_bf16_x;
            // INT8 NAX kernel is strictly restricted to cb == 1 (CPT-I8); CPT-FP8 (cb == 2) always routes to FP16 NAX!
            const can_i8_up = dm.use_cpt_nax_i8 and !w1_rot and !w3_rot and !w2_rot and
                lv.w1.codebook == @backingInt(sioq.Codebook.cpt_i8) and
                lv.w3.codebook == @backingInt(sioq.Codebook.cpt_i8);
            const tiled_choice = cfg.selectCptNaxTiled(can_i8_up, can_bf64_up);
            if (tiled_choice != .none) {
                const use_i8 = (tiled_choice == .i8);
                const max_tiles: u32 = (rows * dm.topk) / 64 + @min(dm.num_experts, rows * dm.topk);
                const CptTileArgs = extern struct { experts: u32, max_tiles: u32, check_down: u32, pad0: u32 = 0 };
                e.setPipeline(dm.p_cpt_tiles.?);
                e.setBuffer(route.slots.buf, route.slots.off, 0);
                e.setBuffer(route.nslots.buf, route.nslots.off, 1);
                e.setBuffer(table, 0, 2);
                e.setBuffer(dm.cpt_tiles, 0, 3);
                e.setValue(CptTileArgs{ .experts = dm.num_experts, .max_tiles = max_tiles, .check_down = 0 }, 4);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
                if (e.dispatchType() == .concurrent) e.barrier();

                e.setPipeline(if (use_i8) dm.p_up_nax128_i8.? else dm.p_up_nax_bf64.?);
                e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.data_off, 0);
                e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.scale_off, 1);
                e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.data_off, 2);
                e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.scale_off, 3);
                if (use_bf16_x) {
                    e.setBuffer(hn2.buf, hn2.off, 4);
                } else {
                    e.setBuffer(dm.x_rot, 0, 4);
                }
                e.setBuffer(dm.cpt_tiles, 0, 5);
                e.setBuffer(route.pairs.buf, route.pairs.off, 6);
                e.setBuffer(route.weights.buf, route.weights.off, 7);
                e.setBuffer(dm.act_rot, 0, 8);
                e.setValue(base_args, 9);
                e.setBuffer(if (use_i8) dm.cpt_lut12_i8 else up_lut12, 0, 10);
                e.setBuffer(table, 0, 11);
                e.setBuffer(hot_act.buf, hot_act.off, 12);
                e.setBuffer(dm.mixed_meta_buf, 0, 13);
                e.dispatchGroups(mtl.Size.of(if (use_i8) dm.inter / 64 else dm.inter / 32, max_tiles, 1), mtl.Size.of(128, 1, 1));

                // Rebind buffers for tail s32 / fallback dispatch below
                e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.data_off, 0);
                e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.scale_off, 1);
                e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.data_off, 2);
                e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.scale_off, 3);
                if (use_bf16_x) {
                    e.setBuffer(hn2.buf, hn2.off, 4);
                } else {
                    e.setBuffer(dm.x_rot, 0, 4);
                }
                e.setBuffer(table, 0, 5);
                e.setBuffer(route.slots.buf, route.slots.off, 6);
                e.setBuffer(route.nslots.buf, route.nslots.off, 7);
                e.setBuffer(route.pairs.buf, route.pairs.off, 8);
                e.setBuffer(route.weights.buf, route.weights.off, 9);
                e.setBuffer(dm.signs_buf, lv.signs_l_w1_off, 10);
                e.setBuffer(dm.signs_buf, lv.signs_l_w3_off, 11);
                e.setBuffer(dm.signs_buf, lv.signs_r_w2_off, 12);
                e.setBuffer(dm.act_rot, 0, 13);
                e.setBuffer(hot_act.buf, hot_act.off, 16);
                e.setBuffer(dm.mixed_meta_buf, 0, 17);
            } else if (dm.p_up_nax64 != null and !w1_rot and !w3_rot and !w2_rot) {
                e.setPipeline(dm.p_up_nax64.?);
                e.setValue(base_args, 14);
                e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(dm.p_up_nax.?);
                e.setValue(base_args, 14);
                e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
            }
        } else {
            e.setPipeline(dm.p_up_mma);
            e.setValue(base_args, 14);
            e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
        }
        var tail_args = base_args;
        tail_args.max_count = 7;
        if (can_s32_up) {
            if (is_cpt_fp8_up) {
                e.setBuffer(dm.cpt_lut12_fp8, 0, 15);
                e.setPipeline(dm.p_up_dec_s32_f16.?);
            } else {
                e.setBuffer(dm.cpt_lut12_i8, 0, 15);
                e.setPipeline(dm.p_up_dec_s32.?);
            }
            e.setValue(tail_args, 14);
            e.dispatchGroups(mtl.Size.of(dm.inter / 32, max_slots, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setBuffer(up_lut12, 0, 15);
            e.setPipeline(dm.p_up);
            e.setValue(tail_args, 14);
            e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
        }
    } else if (can_s32_up) {
        if (is_cpt_fp8_up) {
            e.setBuffer(dm.cpt_lut12_fp8, 0, 15);
            e.setPipeline(dm.p_up_dec_s32_f16.?);
        } else {
            e.setBuffer(dm.cpt_lut12_i8, 0, 15);
            e.setPipeline(dm.p_up_dec_s32.?);
        }
        e.setValue(base_args, 14);
        e.dispatchGroups(mtl.Size.of(dm.inter / 32, max_slots, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(dm.p_up);
        e.setValue(base_args, 14);
        e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
    }
}

pub fn encodeDown(
    dm: *const DynaMoE,
    e: mtl.ComputeEncoder,
    layer: u32,
    table: mtl.Buffer,
    route: experts_mod.Route,
    eout: experts_mod.Ref,
    rows: u32,
    allow_mma: bool,
    defer_rot_l: bool,
) void {
    const lv = &dm.layers[layer];
    const w2_rot = hasRotation(lv.w2) and !defer_rot_l;
    const max_slots = @min(dm.num_experts, rows * dm.topk);
    const can_mma = allow_mma and rows >= 8 and isTrellisOrMixed(lv.w2.tier);
    const base_args = DownArgs{
        .hidden = dm.hidden,
        .inter = dm.inter,
        .experts = dm.num_experts,
        .topk = dm.topk,
        .rate_q4 = lv.w2.rate_q4,
        .state_bits = lv.w2.state_bits,
        .per_expert_data = lv.w2.per_expert_data,
        .per_expert_scale = @intCast(lv.w2.per_expert_scale),
        .tier = lv.w2.tier,
        .cb = lv.w2.codebook,
        .rot_l = if (isTrellisOrMixed(lv.w2.tier) and w2_rot) 1 else 0,
        .max_count = 0xFFFFFFFF,
        .scale_mode = lv.w2.scale_mode,
        .meta_base = lv.w2.meta_base,
    };
    e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.data_off, 0);
    e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.scale_off, 1);
    e.setBuffer(dm.act_rot, 0, 2);
    e.setBuffer(table, 0, 3);
    e.setBuffer(route.slots.buf, route.slots.off, 4);
    e.setBuffer(route.nslots.buf, route.nslots.off, 5);
    const is_cpt_fp8_dn = (lv.w2.codebook == @backingInt(sioq.Codebook.cpt_fp8));
    const dn_lut12 = if (is_cpt_fp8_dn) dm.cpt_lut12_fp8 else dm.cpt_lut12;
    e.setBuffer(dm.signs_buf, lv.signs_l_w2_off, 6);
    e.setBuffer(eout.buf, eout.off, 7);
    e.setBuffer(dn_lut12, 0, 9);
    e.setBuffer(dm.mixed_meta_buf, 0, 10);
    const can_cpt12_dn = !w2_rot and
        isTrellisOrMixed(lv.w2.tier) and
        (lv.w2.codebook == @backingInt(sioq.Codebook.cpt_i8) or lv.w2.codebook == @backingInt(sioq.Codebook.cpt_fp8)) and
        lv.w2.state_bits == 12 and lv.w2.all_fast_cpt;
    const can_s32_dn = dm.use_cpt_s32 and can_cpt12_dn and (!is_cpt_fp8_dn or dm.p_down_dec_s32_f16 != null);
    if (can_mma) {
        if (dm.use_cpt_nax) {
            const can_h64_dn = dm.use_cpt_nax_bf64 and can_cpt12_dn;
            // INT8 NAX kernel is strictly restricted to cb == 1 (CPT-I8); CPT-FP8 (cb == 2) always routes to FP16 NAX!
            const can_i8_dn = dm.use_cpt_nax_i8 and !w2_rot and
                lv.w2.codebook == @backingInt(sioq.Codebook.cpt_i8);
            const tiled_choice = cfg.selectCptNaxTiled(can_i8_dn, can_h64_dn);
            if (tiled_choice != .none) {
                const use_i8 = (tiled_choice == .i8);
                const max_tiles: u32 = (rows * dm.topk) / 64 + @min(dm.num_experts, rows * dm.topk);
                // Always rebuild cold down tiles checking w2p != nullptr (handles down-only & hybrid21 slots!)
                const CptTileArgs = extern struct { experts: u32, max_tiles: u32, check_down: u32, pad0: u32 = 0 };
                e.setPipeline(dm.p_cpt_tiles.?);
                e.setBuffer(route.slots.buf, route.slots.off, 0);
                e.setBuffer(route.nslots.buf, route.nslots.off, 1);
                e.setBuffer(table, 0, 2);
                e.setBuffer(dm.cpt_tiles, 0, 3);
                e.setValue(CptTileArgs{ .experts = dm.num_experts, .max_tiles = max_tiles, .check_down = 1 }, 4);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
                if (e.dispatchType() == .concurrent) e.barrier();

                e.setPipeline(if (use_i8) dm.p_down_nax128_i8.? else dm.p_down_nax_h64.?);
                e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.data_off, 0);
                e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.scale_off, 1);
                e.setBuffer(dm.act_rot, 0, 2);
                e.setBuffer(dm.cpt_tiles, 0, 3);
                e.setBuffer(eout.buf, eout.off, 4);
                e.setValue(base_args, 5);
                e.setBuffer(if (use_i8) dm.cpt_lut12_i8 else dn_lut12, 0, 6);
                e.setBuffer(dm.mixed_meta_buf, 0, 7);
                e.dispatchGroups(mtl.Size.of(dm.hidden / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));

                // Rebind buffers for tail s32 / fallback dispatch below
                e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.data_off, 0);
                e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.scale_off, 1);
                e.setBuffer(dm.act_rot, 0, 2);
                e.setBuffer(table, 0, 3);
                e.setBuffer(route.slots.buf, route.slots.off, 4);
                e.setBuffer(route.nslots.buf, route.nslots.off, 5);
                e.setBuffer(dm.signs_buf, lv.signs_l_w2_off, 6);
                e.setBuffer(eout.buf, eout.off, 7);
                e.setBuffer(dm.mixed_meta_buf, 0, 10);
            } else if (dm.p_down_nax64 != null and !w2_rot) {
                e.setPipeline(dm.p_down_nax64.?);
                e.setValue(base_args, 8);
                e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(dm.p_down_nax.?);
                e.setValue(base_args, 8);
                e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
            }
        } else {
            e.setPipeline(dm.p_down_mma);
            e.setValue(base_args, 8);
            e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
        }
        var tail_args = base_args;
        tail_args.max_count = 7;
        if (can_s32_dn) {
            if (is_cpt_fp8_dn) {
                e.setBuffer(dm.cpt_lut12_fp8, 0, 9);
                e.setPipeline(dm.p_down_dec_s32_f16.?);
            } else {
                e.setBuffer(dm.cpt_lut12_i8, 0, 9);
                e.setPipeline(dm.p_down_dec_s32.?);
            }
            e.setValue(tail_args, 8);
            e.dispatchGroups(mtl.Size.of(dm.hidden / 32, max_slots, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setBuffer(dn_lut12, 0, 9);
            e.setPipeline(dm.p_down);
            e.setValue(tail_args, 8);
            e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
        }
    } else if (can_s32_dn) {
        if (is_cpt_fp8_dn) {
            e.setBuffer(dm.cpt_lut12_fp8, 0, 9);
            e.setPipeline(dm.p_down_dec_s32_f16.?);
        } else {
            e.setBuffer(dm.cpt_lut12_i8, 0, 9);
            e.setPipeline(dm.p_down_dec_s32.?);
        }
        e.setValue(base_args, 8);
        e.dispatchGroups(mtl.Size.of(dm.hidden / 32, max_slots, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(dm.p_down);
        e.setValue(base_args, 8);
        e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
    }
}
