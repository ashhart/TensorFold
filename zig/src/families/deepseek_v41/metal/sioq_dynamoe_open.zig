//! Cold pack loader and open() entrypoint for Metal SiOQ-DynaMoE.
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
const isFastCptRate = @import("sioq_dynamoe_encode.zig").isFastCptRate;
const hasRotation = meta.hasRotation;
const isTrellisOrMixed = meta.isTrellisOrMixed;

pub fn open(
    a: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    dir: []const u8,
    c: *const Config,
    model_layers: []weights_mod.Layer,
) !*DynaMoE {
    if ((c.hidden & 127) != 0 or (c.expert_width & 127) != 0) return error.BadExpertShape;
    if (c.layers > MAX_LAYERS or c.experts > MAX_EXPERTS) return error.BadExpertShape;

    const dm = try a.create(DynaMoE);
    errdefer a.destroy(dm);

    // 1. Open and validate shard 0 of moe_pop25-*.sioq (or moe_pop25.sioq)
    const multi_p0 = try std.fs.path.joinZ(a, &.{ dir, "moe_pop25-00000.sioq" });
    defer a.free(multi_p0);
    const single_p0 = try std.fs.path.joinZ(a, &.{ dir, "moe_pop25.sioq" });
    defer a.free(single_p0);
    const is_multi = blk: {
        _ = std.Io.Dir.cwd().statFile(io, multi_p0, .{}) catch break :blk false;
        break :blk true;
    };
    const p0_z = if (is_multi) multi_p0 else single_p0;
    const map0 = try mtl.MappedFile.open(p0_z);
    errdefer map0.deinit();
    const hdr0 = try meta.validateColdShardHeader(map0.bytes[0..map0.size], 0, null);

    const n_shards: usize = hdr0.shard_count;
    const cold_shards = try a.alloc(ColdShard, n_shards);
    errdefer a.free(cold_shards);
    var opened_shards: usize = 0;
    errdefer for (cold_shards[0..opened_shards]) |s| {
        s.buf.deinit();
        s.file.deinit();
    };

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    var total_cold: u64 = 0;
    {
        const buf0 = try device.bufferNoCopy(map0.bytes.ptr, map0.bytes.len, opts);
        cold_shards[0] = .{ .file = map0, .buf = buf0 };
        opened_shards = 1;
        total_cold += map0.bytes.len;
    }
    for (1..n_shards) |si| {
        const name = try std.fmt.allocPrintSentinel(a, "{s}/moe_pop25-{d:0>5}.sioq", .{ dir, si }, 0);
        defer a.free(name);
        const mf = try mtl.MappedFile.open(name);
        errdefer mf.deinit();
        _ = try meta.validateColdShardHeader(mf.bytes[0..mf.size], @intCast(si), &hdr0);
        const b = try device.bufferNoCopy(mf.bytes.ptr, mf.bytes.len, opts);
        cold_shards[si] = .{ .file = mf, .buf = b };
        opened_shards += 1;
        total_cold += mf.bytes.len;
    }

    // 2. Parse authoritative shard-0 TensorDesc table
    const layer_views = try a.alloc(LayerViews, c.layers);
    errdefer a.free(layer_views);
    const seen = try a.alloc([3]bool, c.layers);
    defer a.free(seen);
    @memset(seen, .{ false, false, false });

    var mixed_meta_host: ?[]MixedExpertMeta = null;
    defer if (mixed_meta_host) |mm| a.free(mm);
    const total_meta_entries: usize = @as(usize, c.layers) * 3 * @as(usize, c.experts);

    const desc_sz = @sizeOf(sioq.TensorDesc);
    const table_end = hdr0.tensor_table_offset + @as(u64, hdr0.tensor_count) * desc_sz;
    if (table_end > cold_shards[0].file.size) return error.BadSioqHeader;
    for (0..hdr0.tensor_count) |ti| {
        var d: sioq.TensorDesc = undefined;
        const doff: usize = @intCast(hdr0.tensor_table_offset + @as(u64, ti) * desc_sz);
        @memcpy(std.mem.asBytes(&d), cold_shards[0].file.bytes[doff..][0..desc_sz]);
        const lp = meta.parseLayerAndProj(d.nameSlice()) orelse continue;
        if (lp.layer >= c.layers) continue;
        const is_trellis = (d.tier == @backingInt(sioq.Tier.trellis_i8));
        const is_mixed = (d.tier == @backingInt(sioq.Tier.mixed_expert_bank));
        const is_prq = (d.tier == @backingInt(sioq.Tier.prq_i8));
        if (!is_trellis and !is_mixed and !is_prq) return error.Unsupported;
        if (d.rotation != SIOQ_ROT_H128 and d.rotation != SIOQ_ROT_NONE) return error.Unsupported;
        if (is_trellis or is_mixed) {
            if (d.codebook != @backingInt(sioq.Codebook.pop25) and
                d.codebook != @backingInt(sioq.Codebook.cpt_i8) and
                d.codebook != @backingInt(sioq.Codebook.cpt_fp8))
                return error.Unsupported;
            if (d.scale_mode != @backingInt(sioq.ScaleMode.tile128_fp16) and
                d.scale_mode != @backingInt(sioq.ScaleMode.trellis_g128_f16) and
                d.scale_mode != @backingInt(sioq.ScaleMode.trellis_row_u4_g128))
                return error.Unsupported;
            if (d.state_bits != 12 and d.state_bits != 16) return error.Unsupported;
            if (is_trellis and !cfg.isSupportedRateQ4(d.rate_q4)) {
                std.log.err("dsv41 metal sioq-dynamoe: unsupported cold rate_q4={d} on layer {d} proj {d} (supported: 8..14, 16)", .{ d.rate_q4, lp.layer, lp.proj });
                return error.Unsupported;
            }
        } else {
            if (d.scale_mode != @backingInt(sioq.ScaleMode.hi_row_f16)) return error.Unsupported;
        }
        if (d.shard_index >= n_shards or d.num_experts != c.experts) return error.BadSioqHeader;
        const want_rows: u32 = if (lp.proj == 2) c.hidden else c.expert_width;
        const want_cols: u32 = if (lp.proj == 2) c.expert_width else c.hidden;
        if (d.rows != want_rows or d.cols != want_cols) return error.BadExpertShape;

        var min_r: u16 = if (is_prq and d.rate_q4 == 0) 8 else d.rate_q4;
        var max_r: u16 = min_r;
        var sum_r: u64 = @as(u64, min_r) * @as(u64, d.num_experts);
        var all_fast: bool = (is_trellis and isFastCptRate(min_r));
        const meta_base: u32 = @intCast((@as(usize, lp.layer) * 3 + @as(usize, lp.proj)) * @as(usize, c.experts));
        if (is_mixed) {
            if ((hdr0.flags & sioq.HdrFlags.PER_EXPERT_TIER) == 0) return error.BadSioqHeader;
            const want_aux: u64 = @as(u64, d.num_experts) * @sizeOf(sioq.ExpertTierEntry);
            if (d.aux_bytes != want_aux) return error.BadSioqHeader;
            const aux_end = std.math.add(u64, d.aux_offset, d.aux_bytes) catch return error.BadSioqHeader;
            if (aux_end > cold_shards[d.shard_index].file.size) return error.BadSioqHeader;
            const aux_raw = cold_shards[d.shard_index].file.bytes[@intCast(d.aux_offset)..@intCast(aux_end)];
            const entries = try cfg.parseMixedExpertAux(a, aux_raw, d.num_experts, 0, d.num_experts, d.rows, d.cols, d.codebook, d.scale_mode, d.data_bytes, d.scale_bytes);
            defer a.free(entries);
            if (mixed_meta_host == null) {
                const mm = try a.alloc(MixedExpertMeta, total_meta_entries);
                @memset(mm, .{ .data_rel_off = 0, .scale_rel_off = 0, .rate_q4 = 0, .pad0 = 0 });
                mixed_meta_host = mm;
            }
            const mm = mixed_meta_host.?;
            min_r = std.math.maxInt(u16);
            max_r = 0;
            sum_r = 0;
            all_fast = true;
            for (entries, 0..) |ent, ei| {
                mm[@as(usize, meta_base) + ei] = .{
                    .data_rel_off = ent.data_rel_off,
                    .scale_rel_off = ent.scale_rel_off,
                    .rate_q4 = ent.rate_q4,
                    .pad0 = 0,
                };
                min_r = @min(min_r, ent.rate_q4);
                max_r = @max(max_r, ent.rate_q4);
                sum_r += ent.rate_q4;
                if (!isFastCptRate(ent.rate_q4)) all_fast = false;
            }
        }

        const tv = TensorView{
            .shard_idx = d.shard_index,
            .data_off = @intCast(d.data_offset),
            .scale_off = @intCast(d.scale_offset),
            .per_expert_data = if (is_mixed) 0 else @intCast(d.data_bytes / d.num_experts),
            .per_expert_scale = if (is_mixed) 0 else @intCast(d.scale_bytes / d.num_experts),
            .tier = d.tier,
            .scale_mode = d.scale_mode,
            .codebook = d.codebook,
            .rotation = d.rotation,
            .tensor_flags = d.reserved[0],
            .rate_q4 = if (is_mixed) min_r else (if (is_prq and d.rate_q4 == 0) 8 else d.rate_q4),
            .state_bits = d.state_bits,
            .rot_seed_left = d.rot_seed_left,
            .rot_seed_right = d.rot_seed_right,
            .min_rate_q4 = min_r,
            .max_rate_q4 = max_r,
            .sum_rate_q4 = sum_r,
            .all_fast_cpt = all_fast,
            .meta_base = if (is_mixed) meta_base else 0,
        };
        switch (lp.proj) {
            0 => layer_views[lp.layer].w1 = tv,
            1 => layer_views[lp.layer].w3 = tv,
            2 => layer_views[lp.layer].w2 = tv,
            else => unreachable,
        }
        seen[lp.layer][lp.proj] = true;
    }
    for (0..c.layers) |li| {
        if (!seen[li][0] or !seen[li][1] or !seen[li][2]) return error.MissingTensor;
        const w1_rot = hasRotation(layer_views[li].w1);
        const w3_rot = hasRotation(layer_views[li].w3);
        if (w1_rot != w3_rot) return error.BadSioqHeader;
        if (w1_rot and layer_views[li].w1.rot_seed_right != layer_views[li].w3.rot_seed_right) return error.BadSioqHeader;
    }

    // 3. Precompute deterministic SplitMix64 FWHT-128 sign buffers
    const per_layer_floats: usize = @as(usize, c.hidden) * 2 + @as(usize, c.expert_width) * 3;
    const signs_bytes: usize = @as(usize, c.layers) * per_layer_floats * @sizeOf(f32);
    const signs_buf = try device.buffer(signs_bytes, mtl.ResourceOptions.shared);
    errdefer signs_buf.deinit();
    const signs_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, signs_buf.contents()[0..signs_bytes]));
    for (0..c.layers) |li| {
        const w1_rot = hasRotation(layer_views[li].w1);
        const w3_rot = hasRotation(layer_views[li].w3);
        const w2_rot = hasRotation(layer_views[li].w2);
        var cur = li * per_layer_floats;
        layer_views[li].signs_r_in_off = cur * @sizeOf(f32);
        if (w1_rot) {
            meta.fillSigns(layer_views[li].w1.rot_seed_right, signs_f32[cur..][0..c.hidden]);
        } else {
            @memset(signs_f32[cur..][0..c.hidden], 1.0);
        }
        cur += c.hidden;

        layer_views[li].signs_l_w1_off = cur * @sizeOf(f32);
        if (isTrellisOrMixed(layer_views[li].w1.tier) and w1_rot) {
            meta.fillSigns(layer_views[li].w1.rot_seed_left, signs_f32[cur..][0..c.expert_width]);
        } else {
            @memset(signs_f32[cur..][0..c.expert_width], 1.0);
        }
        cur += c.expert_width;

        layer_views[li].signs_l_w3_off = cur * @sizeOf(f32);
        if (isTrellisOrMixed(layer_views[li].w3.tier) and w3_rot) {
            meta.fillSigns(layer_views[li].w3.rot_seed_left, signs_f32[cur..][0..c.expert_width]);
        } else {
            @memset(signs_f32[cur..][0..c.expert_width], 1.0);
        }
        cur += c.expert_width;

        layer_views[li].signs_r_w2_off = cur * @sizeOf(f32);
        if (w2_rot) {
            meta.fillSigns(layer_views[li].w2.rot_seed_right, signs_f32[cur..][0..c.expert_width]);
        } else {
            @memset(signs_f32[cur..][0..c.expert_width], 1.0);
        }
        cur += c.expert_width;

        layer_views[li].signs_l_w2_off = cur * @sizeOf(f32);
        if (isTrellisOrMixed(layer_views[li].w2.tier) and w2_rot) {
            meta.fillSigns(layer_views[li].w2.rot_seed_left, signs_f32[cur..][0..c.hidden]);
        } else {
            @memset(signs_f32[cur..][0..c.hidden], 1.0);
        }
    }

    const mixed_meta_bytes: usize = if (mixed_meta_host) |mm| mm.len * @sizeOf(MixedExpertMeta) else 64;
    const mixed_meta_buf = try device.buffer(mixed_meta_bytes, mtl.ResourceOptions.shared);
    errdefer mixed_meta_buf.deinit();
    if (mixed_meta_host) |mm| {
        @memcpy(mixed_meta_buf.contents()[0..mixed_meta_bytes], std.mem.sliceAsBytes(mm));
    } else {
        @memset(mixed_meta_buf.contents()[0..mixed_meta_bytes], 0);
    }

    // 4. Scratch, CPT_LUT12 (8 KiB f16 I8 + 8 KiB f16 FP8 + 4 KiB i8), and telemetry buffers
    const cpt_lut12 = try device.buffer(4096 * @sizeOf(f16), mtl.ResourceOptions.shared);
    errdefer cpt_lut12.deinit();
    meta.fillCptLut12(cpt_lut12.slice(f16, 4096));
    const cpt_lut12_fp8 = try device.buffer(4096 * @sizeOf(f16), mtl.ResourceOptions.shared);
    errdefer cpt_lut12_fp8.deinit();
    meta.fillCptLut12Fp8(cpt_lut12_fp8.slice(f16, 4096));
    const cpt_lut12_i8 = try device.buffer(4096, mtl.ResourceOptions.shared);
    errdefer cpt_lut12_i8.deinit();
    meta.fillCptLut12I8(cpt_lut12_i8.slice(i8, 4096));

    const init_rows: u32 = blk: {
        var r: u32 = 4096;
        const v = env.read(u32, "TF_DSV41_PROMPT_CHUNK", 0) catch 0;
        if (v >= 256 and v <= 16384 and (v % 64) == 0) r = @max(r, v);
        break :blk r;
    };
    const x_rot = try device.buffer(@as(usize, init_rows) * c.hidden * 2, mtl.ResourceOptions.private);
    errdefer x_rot.deinit();
    const act_rot = try device.buffer(@as(usize, init_rows) * c.topk * c.expert_width * 2, mtl.ResourceOptions.private);
    errdefer act_rot.deinit();
    const init_max_tiles: usize = (@as(usize, init_rows) * c.topk) / 64 + @min(c.experts, init_rows * c.topk) + 1;
    const cpt_tiles = try device.buffer(init_max_tiles * 16, mtl.ResourceOptions.private);
    errdefer cpt_tiles.deinit();
    const iota_buf = try device.buffer(@as(usize, init_rows) * @sizeOf(u32), mtl.ResourceOptions.shared);
    errdefer iota_buf.deinit();
    for (iota_buf.slice(u32, init_rows), 0..) |*v, i| v.* = @intCast(i);
    const tally_bytes = @as(usize, c.layers) * c.experts * @sizeOf(u32);
    const tally_buf = try device.buffer(@max(tally_bytes, 256), mtl.ResourceOptions.shared);
    errdefer tally_buf.deinit();
    @memset(tally_buf.contents()[0..tally_bytes], 0);

    // 5. Compile Metal 4.1 POP25 + MMA + tally pipelines
    const lib = try mtl.Library.fromSource(device, ks.dsv41.sioq_dynamoe, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_fwht_x = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_fwht_x", false);
    errdefer p_fwht_x.deinit();
    const p_inv_fwht_yr = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_inv_fwht_yr", false);
    errdefer p_inv_fwht_yr.deinit();
    const p_combine_inv_fwht = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_combine_inv_fwht", false);
    errdefer p_combine_inv_fwht.deinit();
    const p_up = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up", false);
    errdefer p_up.deinit();
    const p_up_mma = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up_mma", false);
    errdefer p_up_mma.deinit();
    const p_down = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down", false);
    errdefer p_down.deinit();
    const p_down_mma = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down_mma", false);
    errdefer p_down_mma.deinit();
    const p_up_nax: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up_nax", false) catch null;
    errdefer if (p_up_nax) |p| p.deinit();
    const p_up_nax64: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up_nax64", false) catch null;
    errdefer if (p_up_nax64) |p| p.deinit();
    const p_down_nax: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down_nax", false) catch null;
    errdefer if (p_down_nax) |p| p.deinit();
    const p_down_nax64: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down_nax64", false) catch null;
    errdefer if (p_down_nax64) |p| p.deinit();
    const p_up_nax128_i8: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_up_nax128_i8", false) catch null;
    errdefer if (p_up_nax128_i8) |p| p.deinit();
    const p_down_nax128_i8: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_down_nax128_i8", false) catch null;
    errdefer if (p_down_nax128_i8) |p| p.deinit();
    const p_cpt_tiles: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_tiles", false) catch null;
    errdefer if (p_cpt_tiles) |p| p.deinit();
    const p_up_nax_bf64: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_up_nax_bf64", false) catch null;
    errdefer if (p_up_nax_bf64) |p| p.deinit();
    const p_down_nax_h64: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_down_nax_h64", false) catch null;
    errdefer if (p_down_nax_h64) |p| p.deinit();
    const p_up_dec_s32: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_up_dec_s32", false) catch null;
    errdefer if (p_up_dec_s32) |p| p.deinit();
    const p_up_dec_s32_f16: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_up_dec_s32_f16", false) catch null;
    errdefer if (p_up_dec_s32_f16) |p| p.deinit();
    const p_down_dec_s32: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_down_dec_s32", false) catch null;
    errdefer if (p_down_dec_s32) |p| p.deinit();
    const p_down_dec_s32_f16: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_down_dec_s32_f16", false) catch null;
    errdefer if (p_down_dec_s32_f16) |p| p.deinit();
    const cpt_nax_env: bool = env.read(bool, "TF_DSV41_CPT_NAX", true) catch true;
    const cpt_nax_i8_env: bool = env.read(bool, "TF_DSV41_CPT_NAX_I8", true) catch true;
    const cpt_nax_bf64_env: bool = env.read(bool, "TF_DSV41_CPT_NAX_BF64", true) catch true;
    const cpt_s32_env: bool = env.read(bool, "TF_DSV41_CPT_S32", true) catch true;
    const w2_amort_env: bool = env.read(bool, "TF_DSV41_W2_AMORT", true) catch true;
    const use_cpt_nax = cpt_nax_env and p_up_nax != null and p_down_nax != null;
    const use_cpt_nax_i8 = use_cpt_nax and cpt_nax_i8_env and p_cpt_tiles != null and p_up_nax128_i8 != null and p_down_nax128_i8 != null;
    const use_cpt_nax_bf64 = use_cpt_nax and cpt_nax_bf64_env and p_cpt_tiles != null and p_up_nax_bf64 != null and p_down_nax_h64 != null;
    const use_cpt_s32 = cpt_s32_env and p_up_dec_s32 != null and p_down_dec_s32 != null;
    const p_tally = try mtl.Pipeline.init(device, lib, "tf_dsv41_dynamoe_tally", false);
    errdefer p_tally.deinit();

    dm.* = .{
        .a = a,
        .device = device,
        .num_layers = c.layers,
        .num_experts = c.experts,
        .hidden = c.hidden,
        .inter = c.expert_width,
        .topk = c.topk,
        .swiglu_limit = c.swiglu_limit,
        .mode = cfg.parseModeEnv(),
        .hot_split = cfg.parseHotSplitEnv(),
        .cold_shards = cold_shards,
        .cold_weights_sha256 = hdr0.weights_sha256,
        .cold_source_sha256 = hdr0.source_sha256,
        .cold_total_bytes = total_cold,
        .layers = layer_views,
        .signs_buf = signs_buf,
        .mixed_meta_buf = mixed_meta_buf,
        .cpt_lut12 = cpt_lut12,
        .cpt_lut12_fp8 = cpt_lut12_fp8,
        .cpt_lut12_i8 = cpt_lut12_i8,
        .x_rot = x_rot,
        .act_rot = act_rot,
        .cpt_tiles = cpt_tiles,
        .iota_buf = iota_buf,
        .scratch_max_rows = init_rows,
        .tally_buf = tally_buf,
        .p_fwht_x = p_fwht_x,
        .p_inv_fwht_yr = p_inv_fwht_yr,
        .p_combine_inv_fwht = p_combine_inv_fwht,
        .p_cpt_tiles = p_cpt_tiles,
        .p_up = p_up,
        .p_up_mma = p_up_mma,
        .p_up_nax = p_up_nax,
        .p_up_nax64 = p_up_nax64,
        .p_up_nax128_i8 = p_up_nax128_i8,
        .p_up_nax_bf64 = p_up_nax_bf64,
        .p_up_dec_s32 = p_up_dec_s32,
        .p_up_dec_s32_f16 = p_up_dec_s32_f16,
        .p_down = p_down,
        .p_down_mma = p_down_mma,
        .p_down_nax = p_down_nax,
        .p_down_nax64 = p_down_nax64,
        .p_down_nax128_i8 = p_down_nax128_i8,
        .p_down_nax_h64 = p_down_nax_h64,
        .p_down_dec_s32 = p_down_dec_s32,
        .p_down_dec_s32_f16 = p_down_dec_s32_f16,
        .use_cpt_nax = use_cpt_nax,
        .use_cpt_nax_i8 = use_cpt_nax_i8,
        .use_cpt_nax_bf64 = use_cpt_nax_bf64,
        .use_cpt_s32 = use_cpt_s32,
        .use_w2_amort = w2_amort_env,
        .p_tally = p_tally,
        .commit_mode = cfg.parseCommitModeEnv(),
        .freeze = env.read(bool, "TF_DSV41_DYNAMOE_FREEZE", false) catch false,
        .prefill_promote = env.read(bool, "TF_DSV41_DYNAMOE_PREFILL_PROMOTE", false) catch false,
        .pin_pct = cfg.parsePinPctEnv(cfg.parseModeEnv()),
        .dump_tally_path = if (env.path("TF_DSV41_DYNAMOE_DUMP_TALLY", env.Process.get(.{}, "TF_DSV41_DYNAMOE_DUMP_TALLY")) catch null) |s|
            try a.dupeSentinel(u8, s, 0)
        else
            null,
        .ws_gib_at_boot = device.maxWorkingSet() >> 30,
        .stats_verbose = env.read(bool, "TF_DSV41_DYNAMOE_STATS", false) catch false,
    };
    if (dm.dump_tally_path != null) {
        dm.expert_routed_total = try a.alloc(u64, @as(usize, c.layers) * c.experts);
        @memset(dm.expert_routed_total, 0);
    }

    // 6. Optional SIOQHI01 hot lossless MXFP4 companion + fixed wired MTLBuffer pool
    if (dm.mode != .off) {
        try dm.initHotCompanion(dir, model_layers);
    }

    var sum_rq4: u64 = 0;
    var min_w1: u32 = std.math.maxInt(u32);
    var max_w1: u32 = 0;
    var min_w3: u32 = std.math.maxInt(u32);
    var max_w3: u32 = 0;
    var min_w2: u32 = std.math.maxInt(u32);
    var max_w2: u32 = 0;
    for (dm.layers) |lv| {
        sum_rq4 += lv.w1.sum_rate_q4 + lv.w3.sum_rate_q4 + lv.w2.sum_rate_q4;
        min_w1 = @min(min_w1, lv.w1.min_rate_q4);
        max_w1 = @max(max_w1, lv.w1.max_rate_q4);
        min_w3 = @min(min_w3, lv.w3.min_rate_q4);
        max_w3 = @max(max_w3, lv.w3.max_rate_q4);
        min_w2 = @min(min_w2, lv.w2.min_rate_q4);
        max_w2 = @max(max_w2, lv.w2.max_rate_q4);
    }
    const mean_bpw: f64 = @as(f64, @floatFromInt(sum_rq4)) / (12.0 * @as(f64, @floatFromInt(dm.layers.len)) * @as(f64, @floatFromInt(dm.num_experts)));

    const any_mixed_tier = for (dm.layers) |lv| {
        if (lv.w1.tier == @backingInt(sioq.Tier.mixed_expert_bank) or
            lv.w3.tier == @backingInt(sioq.Tier.mixed_expert_bank) or
            lv.w2.tier == @backingInt(sioq.Tier.mixed_expert_bank)) break true;
    } else false;
    const cold_codec: []const u8 = if (dm.layers[0].w1.tier == @backingInt(sioq.Tier.prq_i8))
        "PRQ-I8"
    else if (dm.layers[0].w1.codebook == @backingInt(sioq.Codebook.cpt_fp8))
        (if (any_mixed_tier) (if (!hasRotation(dm.layers[0].w1)) "MixedK-CPT-FP8/CurveTQ" else "MixedK-CPT-FP8") else (if (!hasRotation(dm.layers[0].w1)) "CPT-FP8/CurveTQ" else "CPT-FP8"))
    else if (dm.layers[0].w1.codebook == @backingInt(sioq.Codebook.cpt_i8))
        (if (any_mixed_tier) (if (!hasRotation(dm.layers[0].w1)) "MixedK-CPT-I8/CurveTQ" else "MixedK-CPT-I8") else (if (!hasRotation(dm.layers[0].w1)) "CPT-I8/CurveTQ" else "CPT-I8"))
    else if (!hasRotation(dm.layers[0].w1))
        "POP25/CurveTQ"
    else
        "POP25";
    std.log.info(
        "dsv41 sioq-dynamoe: cold {s} ({d} shards, {d} MiB zero-copy, mean_bpw={d:.2}, rate_q4 w1={d}..{d} w3={d}..{d} w2={d}..{d}, state={d}b, prefill={s}) | ws={d} GiB -> hot_gib={d} GiB mode={s} split={s} ({d} triple + {d} down + {d} staging, {d} MiB fixed pool)",
        .{
            cold_codec,
            dm.cold_shards.len,
            dm.cold_total_bytes >> 20,
            mean_bpw,
            min_w1,
            max_w1,
            min_w3,
            max_w3,
            min_w2,
            max_w2,
            dm.layers[0].w1.state_bits,
            if (dm.use_cpt_nax_bf64 and !hasRotation(dm.layers[0].w1)) "NAX-BF64-TILES" else if (dm.use_cpt_nax_i8 and !hasRotation(dm.layers[0].w1) and dm.layers[0].w1.codebook == @backingInt(sioq.Codebook.cpt_i8)) "NAX-BK128-I8-TILES" else if (dm.use_cpt_nax) (if (dm.p_up_nax64 != null and !hasRotation(dm.layers[0].w1)) "NAX-64x64x32" else "NAX-32x64x32") else "SIMD-16x32",
            dm.ws_gib_at_boot,
            dm.chosen_hot_gib,
            @tagName(dm.mode),
            @tagName(dm.hot_split),
            dm.slab_layout.triple_active,
            dm.slab_layout.down_active,
            dm.slab_layout.staging,
            dm.slab_layout.pool_bytes >> 20,
        },
    );
    return dm;
}
