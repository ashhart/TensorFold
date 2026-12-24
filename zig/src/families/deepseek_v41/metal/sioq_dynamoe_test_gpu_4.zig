const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ks = @import("kernel_sources");
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;
const host = @import("dsv41");
const sioq_math = host.sioq_v098_math;
const e8m0_lut = @import("e8m0_lut.zig");
const dm_mod = @import("sioq_dynamoe.zig");
const meta = dm_mod.meta;
const cfg = dm_mod.cfg;
const DynaMoE = dm_mod.DynaMoE;
const validateColdShardHeader = dm_mod.validateColdShardHeader;
const validateHiHeaderFd = dm_mod.validateHiHeaderFd;
const parseMixedExpertAux = dm_mod.parseMixedExpertAux;
const fillSigns = dm_mod.fillSigns;
const fillCptLut12 = dm_mod.fillCptLut12;
const fillCptLut12I8 = dm_mod.fillCptLut12I8;
const fillCptLut12Fp8 = dm_mod.fillCptLut12Fp8;
const cptFp8ToF32 = dm_mod.cptFp8ToF32;
const cptEvalFp8F32 = dm_mod.cptEvalFp8F32;
const CPT_LUT_FP8_E4M3 = dm_mod.CPT_LUT_FP8_E4M3;
const computeAutoHotGib = dm_mod.computeAutoHotGib;
const parseHotGibStr = dm_mod.parseHotGibStr;
const selectCptNaxTiled = dm_mod.selectCptNaxTiled;
const isSupportedRateQ4 = dm_mod.isSupportedRateQ4;
const isSupportedMixedRateQ4 = dm_mod.isSupportedMixedRateQ4;
const expectedExpertDataBytes = dm_mod.expectedExpertDataBytes;
const expectedExpertScaleBytes = dm_mod.expectedExpertScaleBytes;
const slotPtrsFor = meta.slotPtrsFor;
const slotByteOffsetLut = meta.slotByteOffsetLut;
const poolBytesLut = meta.poolBytesLut;
const parseLayerAndProj = meta.parseLayerAndProj;
const computeHeaderCrc = meta.computeHeaderCrc;
const FwhtArgs = meta.FwhtArgs;
const UpArgs = meta.UpArgs;
const DownArgs = meta.DownArgs;
const TallyArgs = meta.TallyArgs;
const CombInvFwhtArgs = meta.CombInvFwhtArgs;
const InvFwhtYrArgs = meta.InvFwhtYrArgs;
const MixedExpertMeta = meta.MixedExpertMeta;
const SLOT_BYTES = meta.SLOT_BYTES;
const OFF_W1P = meta.OFF_W1P;
const OFF_W1S = meta.OFF_W1S;
const OFF_W3P = meta.OFF_W3P;
const OFF_W3S = meta.OFF_W3S;
const OFF_W2P = meta.OFF_W2P;
const OFF_W2S = meta.OFF_W2S;
const SIOQ_ROT_NONE = meta.SIOQ_ROT_NONE;
const SIOQ_ROT_H128 = meta.SIOQ_ROT_H128;
const posix_c = meta.posix_c;
const O_WRONLY_CREAT_TRUNC = meta.O_WRONLY_CREAT_TRUNC;
const O_RDONLY = meta.O_RDONLY;
const ExpertPtrs = @import("experts.zig").ExpertPtrs;
const CptNaxChoice = dm_mod.CptNaxChoice;
fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}
fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

test "dsv41 sioq_dynamoe Phase2 GPU parity: NAX bf64/h64 vs s32 (ROW_U4_G128 + w2_hot s.act bridge)" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, ks.dsv41.sioq_dynamoe, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_tiles = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_tiles", false) catch return;
    defer p_tiles.deinit();
    const p_up_bf64 = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_nax_bf64", false) catch return;
    defer p_up_bf64.deinit();
    const p_dn_h64 = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_nax_h64", false) catch return;
    defer p_dn_h64.deinit();
    const p_up_s32 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_dec_s32", false);
    defer p_up_s32.deinit();
    const p_dn_s32 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_dec_s32", false);
    defer p_dn_s32.deinit();

    const H: u32 = 256;
    const N: u32 = 256;
    const E: u32 = 2; // E=0 cold triple, E=1 cold up + w2_hot=true
    const TOPK: u32 = 2;
    const ROWS: u32 = 12; // >= 8 so NAX bf64/h64 triggers!
    const opts = mtl.ResourceOptions.shared;
    const nw: u32 = 8;

    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));
    const cpt_lut12_i8 = try dev.buffer(4096, opts);
    defer cpt_lut12_i8.deinit();
    fillCptLut12I8(cpt_lut12_i8.slice(i8, 4096));

    const sg_words: usize = @as(usize, nw) * 32;
    const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
    // ROW_U4_G128 (scale_mode=17): rows * 2 B (f16 super-scale) + rows * ((tc_cnt+1)/2) B (u4 nibbles)
    const tc_up: usize = H / 128;
    const tc_dn: usize = N / 128;
    const s_up_exp_bytes: usize = N * 2 + N * ((tc_up + 1) / 2);
    const s_dn_exp_bytes: usize = H * 2 + H * ((tc_dn + 1) / 2);

    const w1_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w1_buf.deinit();
    const w3_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w3_buf.deinit();
    const w2_buf = try dev.buffer(E * w_dn_exp_words * 4, opts);
    defer w2_buf.deinit();
    const s1_buf = try dev.buffer(E * s_up_exp_bytes, opts);
    defer s1_buf.deinit();
    const s3_buf = try dev.buffer(E * s_up_exp_bytes, opts);
    defer s3_buf.deinit();
    const s2_buf = try dev.buffer(E * s_dn_exp_bytes, opts);
    defer s2_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xD2A0_1216);
    const rand = prng.random();
    for (w1_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);

    // Fill realistic ROW_U4_G128 scales (varying per row and per tc!)
    inline for (.{ .{ s1_buf, N, tc_up, s_up_exp_bytes }, .{ s3_buf, N, tc_up, s_up_exp_bytes }, .{ s2_buf, H, tc_dn, s_dn_exp_bytes } }) |spec| {
        const sb = spec[0];
        const rows_m = spec[1];
        const tcc = spec[2];
        const exp_b = spec[3];
        const u4_rb = (tcc + 1) / 2;
        const raw = sb.contents();
        for (0..E) |ei| {
            const base = ei * exp_b;
            const sup_slice: []f16 = @alignCast(std.mem.bytesAsSlice(f16, raw[base .. base + rows_m * 2]));
            for (sup_slice) |*sv| sv.* = @floatCast(0.001 + 0.004 * rand.float(f32));
            for (0..rows_m * u4_rb) |bi| {
                raw[base + rows_m * 2 + bi] = rand.int(u8);
            }
        }
    }

    // Input X_bf (BF16) with realistic magnitudes including outliers up to 8.0
    const x_bf = try dev.buffer(ROWS * H * 2, opts);
    defer x_bf.deinit();
    for (x_bf.slice(u16, ROWS * H)) |*v| {
        const f: f32 = (rand.float(f32) - 0.5) * 6.0;
        const bits: u32 = @bitCast(f);
        v.* = @truncate(bits >> 16);
    }

    const pairs = try dev.buffer(ROWS * TOPK * 4, opts);
    defer pairs.deinit();
    const wts = try dev.buffer(ROWS * TOPK * 4, opts);
    defer wts.deinit();
    for (0..ROWS) |r| {
        for (0..TOPK) |k| {
            pairs.slice(u32, ROWS * TOPK)[k * ROWS + r] = @intCast(r * TOPK + k);
            wts.slice(f32, ROWS * TOPK)[r * TOPK + k] = 0.25 + 0.5 * @as(f32, @floatFromInt(k));
        }
    }

    const slots = try dev.buffer(E * 3 * 4, opts);
    defer slots.deinit();
    const sl = slots.slice(u32, E * 3);
    for (0..E) |ei| {
        sl[3 * ei + 0] = @intCast(ei);
        sl[3 * ei + 1] = @intCast(ei * ROWS);
        sl[3 * ei + 2] = ROWS;
    }
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = E;

    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    const tbl = table.slice(ExpertPtrs, E);
    tbl[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 }; // pure cold
    tbl[1] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0x1000, .w2s = 0x2000 }; // down-only hot!

    const tiles = try dev.buffer(64 * 16, opts);
    defer tiles.deinit();
    const act_nax = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_nax.deinit();
    const hot_act_nax = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer hot_act_nax.deinit();
    const act_s32 = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_s32.deinit();
    const hot_act_s32 = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer hot_act_s32.deinit();
    const eout_nax = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_nax.deinit();
    const eout_s32 = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_s32.deinit();
    const dummy_signs = try dev.buffer(H * 4, opts);
    defer dummy_signs.deinit();
    @memset(act_nax.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(hot_act_nax.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(act_s32.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(hot_act_s32.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(eout_nax.contents()[0 .. ROWS * TOPK * H * 2], 0);
    @memset(eout_s32.contents()[0 .. ROWS * TOPK * H * 2], 0);

    const ua = UpArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4_w1 = nw,
        .rate_q4_w3 = nw,
        .state_bits = 12,
        .limit = 7.0,
        .per_expert_data_w1 = w_up_exp_words * 4,
        .per_expert_data_w3 = w_up_exp_words * 4,
        .per_expert_scale_w1 = @intCast(s_up_exp_bytes),
        .per_expert_scale_w3 = @intCast(s_up_exp_bytes),
        .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
        .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
        .cb_w1 = @backingInt(sioq.Codebook.cpt_i8),
        .cb_w3 = @backingInt(sioq.Codebook.cpt_i8),
        .rot_l_w1 = 0,
        .rot_l_w3 = 0,
        .rot_r_w2 = 0,
        .state_bits_w3 = 12,
        .x_is_bf16 = 1,
        .max_count = 0xFFFFFFFF,
        .scale_mode_w1 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
        .scale_mode_w3 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
    };
    const da = DownArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4 = nw,
        .state_bits = 12,
        .per_expert_data = w_dn_exp_words * 4,
        .per_expert_scale = @intCast(s_dn_exp_bytes),
        .tier = @backingInt(sioq.Tier.trellis_i8),
        .cb = @backingInt(sioq.Codebook.cpt_i8),
        .rot_l = 0,
        .max_count = 0xFFFFFFFF,
        .scale_mode = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
    };
    const CptTileArgs = extern struct { experts: u32, max_tiles: u32, check_down: u32, pad0: u32 = 0 };

    const cb = q.commandBuffer();
    const enc = cb.compute(.serial);
    // 1. NAX bf64 up (both E=0 -> act_nax, E=1 -> hot_act_nax)
    enc.setPipeline(p_tiles);
    enc.setBuffer(slots, 0, 0);
    enc.setBuffer(nslots, 0, 1);
    enc.setBuffer(table, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setValue(CptTileArgs{ .experts = E, .max_tiles = 32, .check_down = 0 }, 4);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

    enc.setPipeline(p_up_bf64);
    enc.setBuffer(w1_buf, 0, 0);
    enc.setBuffer(s1_buf, 0, 1);
    enc.setBuffer(w3_buf, 0, 2);
    enc.setBuffer(s3_buf, 0, 3);
    enc.setBuffer(x_bf, 0, 4);
    enc.setBuffer(tiles, 0, 5);
    enc.setBuffer(pairs, 0, 6);
    enc.setBuffer(wts, 0, 7);
    enc.setBuffer(act_nax, 0, 8);
    enc.setValue(ua, 9);
    enc.setBuffer(cpt_lut12, 0, 10);
    enc.setBuffer(table, 0, 11);
    enc.setBuffer(hot_act_nax, 0, 12);
    enc.setBuffer(table, 0, 13);
    enc.dispatchGroups(mtl.Size.of(N / 32, 32, 1), mtl.Size.of(128, 1, 1));

    // 2. NAX h64 down (check_down=1 -> ONLY E=0 should run, E=1 stays 0!)
    enc.setPipeline(p_tiles);
    enc.setBuffer(slots, 0, 0);
    enc.setBuffer(nslots, 0, 1);
    enc.setBuffer(table, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setValue(CptTileArgs{ .experts = E, .max_tiles = 32, .check_down = 1 }, 4);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

    enc.setPipeline(p_dn_h64);
    enc.setBuffer(w2_buf, 0, 0);
    enc.setBuffer(s2_buf, 0, 1);
    enc.setBuffer(act_nax, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setBuffer(eout_nax, 0, 4);
    enc.setValue(da, 5);
    enc.setBuffer(cpt_lut12, 0, 6);
    enc.setBuffer(table, 0, 7);
    enc.dispatchGroups(mtl.Size.of(H / 64, 32, 1), mtl.Size.of(128, 1, 1));

    // 3. Reference s32 up + down
    enc.setPipeline(p_up_s32);
    enc.setBuffer(w1_buf, 0, 0);
    enc.setBuffer(s1_buf, 0, 1);
    enc.setBuffer(w3_buf, 0, 2);
    enc.setBuffer(s3_buf, 0, 3);
    enc.setBuffer(x_bf, 0, 4);
    enc.setBuffer(table, 0, 5);
    enc.setBuffer(slots, 0, 6);
    enc.setBuffer(nslots, 0, 7);
    enc.setBuffer(pairs, 0, 8);
    enc.setBuffer(wts, 0, 9);
    enc.setBuffer(dummy_signs, 0, 10);
    enc.setBuffer(dummy_signs, 0, 11);
    enc.setBuffer(dummy_signs, 0, 12);
    enc.setBuffer(act_s32, 0, 13);
    enc.setValue(ua, 14);
    enc.setBuffer(cpt_lut12_i8, 0, 15);
    enc.setBuffer(hot_act_s32, 0, 16);
    enc.setBuffer(table, 0, 17);
    enc.dispatchGroups(mtl.Size.of(N / 32, E, 1), mtl.Size.of(128, 1, 1));

    enc.setPipeline(p_dn_s32);
    enc.setBuffer(w2_buf, 0, 0);
    enc.setBuffer(s2_buf, 0, 1);
    enc.setBuffer(act_s32, 0, 2);
    enc.setBuffer(table, 0, 3);
    enc.setBuffer(slots, 0, 4);
    enc.setBuffer(nslots, 0, 5);
    enc.setBuffer(dummy_signs, 0, 6);
    enc.setBuffer(eout_s32, 0, 7);
    enc.setValue(da, 8);
    enc.setBuffer(cpt_lut12_i8, 0, 9);
    enc.setBuffer(table, 0, 10);
    enc.dispatchGroups(mtl.Size.of(H / 32, E, 1), mtl.Size.of(128, 1, 1));

    enc.end();
    cb.commit();
    cb.wait();

    // Check E=0 (cold up -> act_rot, cold down -> eout)
    var max_up_cold: f32 = 0;
    const an = act_nax.slice(f16, ROWS * TOPK * N);
    const as = act_s32.slice(f16, ROWS * TOPK * N);
    for (0..ROWS * N) |i| {
        const d = @abs(@as(f32, an[i]) - @as(f32, as[i]));
        if (d > max_up_cold) max_up_cold = d;
    }
    // Check E=1 (cold up -> hot_act BF16 bridge! And act_rot for E=1 must be 0!)
    var max_up_hot: f32 = 0;
    const hn = hot_act_nax.slice(u16, ROWS * TOPK * N);
    const hs = hot_act_s32.slice(u16, ROWS * TOPK * N);
    for (ROWS * N..2 * ROWS * N) |i| {
        try std.testing.expectEqual(@as(f16, 0.0), an[i]);
        try std.testing.expectEqual(@as(f16, 0.0), as[i]);
        const d = @abs(bf16ToF32(hn[i]) - bf16ToF32(hs[i]));
        if (d > max_up_hot) max_up_hot = d;
    }
    // Check E=0 eout parity & E=1 eout must stay 0 (skipped by check_down=1!)
    var max_dn_cold: f32 = 0;
    const en = eout_nax.slice(u16, ROWS * TOPK * H);
    const es = eout_s32.slice(u16, ROWS * TOPK * H);
    for (0..ROWS * H) |i| {
        const d = @abs(bf16ToF32(en[i]) - bf16ToF32(es[i]));
        if (d > max_dn_cold) max_dn_cold = d;
    }
    for (ROWS * H..2 * ROWS * H) |i| {
        try std.testing.expectEqual(@as(u16, 0), en[i]);
        try std.testing.expectEqual(@as(u16, 0), es[i]);
    }
    std.debug.print("NAX bf64/h64 vs s32 (ROW_U4_G128): max_up_cold={d:.6} max_up_hot={d:.6} max_dn_cold={d:.6}\n", .{ max_up_cold, max_up_hot, max_dn_cold });
    try std.testing.expect(max_up_cold < 0.05);
    try std.testing.expect(max_up_hot < 0.05);
    try std.testing.expect(max_dn_cold < 0.05);
}
