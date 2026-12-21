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
const cpuDecodeTrellisRow = @import("sioq_dynamoe_test_helpers.zig").cpuDecodeTrellisRow;
const cpuRowU4G128Scale = @import("sioq_dynamoe_test_helpers.zig").cpuRowU4G128Scale;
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

test "dsv41 sioq_dynamoe Phase3 GPU parity: CPT-FP8 (cb=2) + ROW_U4_G128 (scale_mode=17) 12b & 16b" {
    // 0. Verify all 64 canonical E4M3 LUT entries are 0-ULP exact in FP16 and all 4096 LUT12 entries match bit-for-bit.
    for (CPT_LUT_FP8_E4M3) |b| {
        const f: f32 = cptFp8ToF32(b);
        const h: f16 = @floatCast(f);
        try std.testing.expectEqual(f, @as(f32, @floatCast(h)));
    }
    var lut_fp8_chk: [4096]f16 = undefined;
    fillCptLut12Fp8(&lut_fp8_chk);
    for (0..4096) |s| {
        const want = cptEvalFp8F32(@as(u16, @intCast(s)) << 4);
        try std.testing.expectEqual(want, @as(f32, @floatCast(lut_fp8_chk[s])));
    }

    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, ks.dsv41.sioq_dynamoe, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_up = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up", false);
    defer p_up.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();
    const p_up_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up_mma", false);
    defer p_up_mma.deinit();
    const p_dn_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down_mma", false);
    defer p_dn_mma.deinit();
    const p_up_s32_f16 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_dec_s32_f16", false);
    defer p_up_s32_f16.deinit();
    const p_dn_s32_f16 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_dec_s32_f16", false);
    defer p_dn_s32_f16.deinit();
    const p_tiles: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_tiles", false) catch null;
    defer if (p_tiles) |p| p.deinit();
    const p_up_bf64: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_nax_bf64", false) catch null;
    defer if (p_up_bf64) |p| p.deinit();
    const p_dn_h64: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_nax_h64", false) catch null;
    defer if (p_dn_h64) |p| p.deinit();
    const p_up_nax64: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up_nax64", false) catch null;
    defer if (p_up_nax64) |p| p.deinit();
    const p_dn_nax64: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down_nax64", false) catch null;
    defer if (p_dn_nax64) |p| p.deinit();

    const H: u32 = 256;
    const N: u32 = 256;
    const E: u32 = 1;
    const TOPK: u32 = 1;
    const ROWS: u32 = 12; // >= 8 so MMA and NAX paths both execute
    const NW: u32 = 10;
    const LIMIT: f32 = 10.0;
    const opts = mtl.ResourceOptions.shared;

    const cpt_lut12_fp8 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12_fp8.deinit();
    fillCptLut12Fp8(cpt_lut12_fp8.slice(f16, 4096));

    const sg_words: usize = @as(usize, NW) * 32;
    const w_up_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_words: usize = (H / 32) * (N / 128) * sg_words;
    const tc_up: usize = H / 128;
    const tc_dn: usize = N / 128;
    const s_up_bytes: usize = N * 2 + N * ((tc_up + 1) / 2);
    const s_dn_bytes: usize = H * 2 + H * ((tc_dn + 1) / 2);

    const w1_buf = try dev.buffer(w_up_words * 4, opts);
    defer w1_buf.deinit();
    const w3_buf = try dev.buffer(w_up_words * 4, opts);
    defer w3_buf.deinit();
    const w2_buf = try dev.buffer(w_dn_words * 4, opts);
    defer w2_buf.deinit();
    const s1_buf = try dev.buffer(s_up_bytes, opts);
    defer s1_buf.deinit();
    const s3_buf = try dev.buffer(s_up_bytes, opts);
    defer s3_buf.deinit();
    const s2_buf = try dev.buffer(s_dn_bytes, opts);
    defer s2_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xF8C0_3017);
    const rand = prng.random();
    for (w1_buf.slice(u32, w_up_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, w_up_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, w_dn_words)) |*x| x.* = rand.int(u32);

    inline for (.{ .{ s1_buf, N, tc_up }, .{ s3_buf, N, tc_up }, .{ s2_buf, H, tc_dn } }) |spec| {
        const sb = spec[0];
        const rows_m = spec[1];
        const tcc = spec[2];
        const u4_rb = (tcc + 1) / 2;
        const raw = sb.contents();
        const sup_slice: []f16 = @alignCast(std.mem.bytesAsSlice(f16, raw[0 .. rows_m * 2]));
        for (sup_slice) |*sv| sv.* = @floatCast(0.002 + 0.003 * rand.float(f32));
        for (0..rows_m * u4_rb) |bi| raw[rows_m * 2 + bi] = rand.int(u8);
    }

    const x_bf = try dev.buffer(ROWS * H * 2, opts);
    defer x_bf.deinit();
    for (x_bf.slice(u16, ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.8);

    const table = try dev.buffer(@sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    table.slice(ExpertPtrs, 1)[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    const slots = try dev.buffer(3 * 4, opts);
    defer slots.deinit();
    const sl = slots.slice(u32, 3);
    sl[0] = 0;
    sl[1] = 0;
    sl[2] = ROWS;
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = 1;
    const pairs = try dev.buffer(ROWS * 4, opts);
    defer pairs.deinit();
    for (pairs.slice(u32, ROWS), 0..) |*p, i| p.* = @intCast(i);
    const wts = try dev.buffer(ROWS * 4, opts);
    defer wts.deinit();
    for (wts.slice(f32, ROWS)) |*w| w.* = 0.25 + 0.5 * rand.float(f32);
    const dummy_signs = try dev.buffer(H * 4, opts);
    defer dummy_signs.deinit();
    const tiles = try dev.buffer(32 * 16, opts);
    defer tiles.deinit();

    const act_buf = try dev.buffer(ROWS * N * 2, opts);
    defer act_buf.deinit();
    const eout_sc = try dev.buffer(ROWS * H * 2, opts);
    defer eout_sc.deinit();
    const eout_s32 = try dev.buffer(ROWS * H * 2, opts);
    defer eout_s32.deinit();
    const eout_mma = try dev.buffer(ROWS * H * 2, opts);
    defer eout_mma.deinit();
    const eout_nax_bf = try dev.buffer(ROWS * H * 2, opts);
    defer eout_nax_bf.deinit();
    const eout_nax64 = try dev.buffer(ROWS * H * 2, opts);
    defer eout_nax64.deinit();

    const w1_u32 = w1_buf.slice(u32, w_up_words);
    const w3_u32 = w3_buf.slice(u32, w_up_words);
    const w2_u32 = w2_buf.slice(u32, w_dn_words);
    const s1_raw = s1_buf.contents()[0..s_up_bytes];
    const s3_raw = s3_buf.contents()[0..s_up_bytes];
    const s2_raw = s2_buf.contents()[0..s_dn_bytes];
    const x_u16 = x_bf.slice(u16, ROWS * H);
    const wts_f = wts.slice(f32, ROWS);

    const CptTileArgs = extern struct { experts: u32, max_tiles: u32, check_down: u32, pad0: u32 = 0 };

    for ([_]u32{ 12, 16 }) |sbits| {
        const ua = UpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = NW,
            .rate_q4_w3 = NW,
            .state_bits = sbits,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_words * 4,
            .per_expert_data_w3 = w_up_words * 4,
            .per_expert_scale_w1 = @intCast(s_up_bytes),
            .per_expert_scale_w3 = @intCast(s_up_bytes),
            .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
            .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
            .cb_w1 = @backingInt(sioq.Codebook.cpt_fp8),
            .cb_w3 = @backingInt(sioq.Codebook.cpt_fp8),
            .rot_l_w1 = 0,
            .rot_l_w3 = 0,
            .rot_r_w2 = 0,
            .state_bits_w3 = sbits,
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
            .rate_q4 = NW,
            .state_bits = sbits,
            .per_expert_data = w_dn_words * 4,
            .per_expert_scale = @intCast(s_dn_bytes),
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.cpt_fp8),
            .rot_l = 0,
            .max_count = 0xFFFFFFFF,
            .scale_mode = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
        };

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);

        // 1. Scalar pop25 up + down (works for both 12b LUT and 16b SIOQ_CPT_LUT_FP8_F16!)
        enc.setPipeline(p_up);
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
        enc.setBuffer(act_buf, 0, 13);
        enc.setValue(ua, 14);
        enc.setBuffer(cpt_lut12_fp8, 0, 15);
        enc.setBuffer(act_buf, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_buf, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(dummy_signs, 0, 6);
        enc.setBuffer(eout_sc, 0, 7);
        enc.setValue(da, 8);
        enc.setBuffer(cpt_lut12_fp8, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));

        // 2. MMA up + down (works for both 12b and 16b!)
        enc.setPipeline(p_up_mma);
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
        enc.setBuffer(act_buf, 0, 13);
        enc.setValue(ua, 14);
        enc.setBuffer(cpt_lut12_fp8, 0, 15);
        enc.setBuffer(act_buf, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn_mma);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_buf, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(dummy_signs, 0, 6);
        enc.setBuffer(eout_mma, 0, 7);
        enc.setValue(da, 8);
        enc.setBuffer(cpt_lut12_fp8, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));

        // 3. NAX64 FP16 up + down (works for both 12b and 16b when Metal 4 NAX is available)
        if (p_up_nax64 != null and p_dn_nax64 != null) {
            enc.setPipeline(p_up_nax64.?);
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
            enc.setBuffer(act_buf, 0, 13);
            enc.setValue(ua, 14);
            enc.setBuffer(cpt_lut12_fp8, 0, 15);
            enc.setBuffer(act_buf, 0, 16);
            enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(128, 1, 1));

            enc.setPipeline(p_dn_nax64.?);
            enc.setBuffer(w2_buf, 0, 0);
            enc.setBuffer(s2_buf, 0, 1);
            enc.setBuffer(act_buf, 0, 2);
            enc.setBuffer(table, 0, 3);
            enc.setBuffer(slots, 0, 4);
            enc.setBuffer(nslots, 0, 5);
            enc.setBuffer(dummy_signs, 0, 6);
            enc.setBuffer(eout_nax64, 0, 7);
            enc.setValue(da, 8);
            enc.setBuffer(cpt_lut12_fp8, 0, 9);
            enc.setBuffer(table, 0, 10);
            enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(128, 1, 1));
        }

        // 4. 12-bit fast decode (s32_f16) + 12-bit FP16 NAX tiled prefill (bf64/h64)
        if (sbits == 12) {
            enc.setPipeline(p_up_s32_f16);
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
            enc.setBuffer(act_buf, 0, 13);
            enc.setValue(ua, 14);
            enc.setBuffer(cpt_lut12_fp8, 0, 15);
            enc.setBuffer(act_buf, 0, 16);
            enc.dispatchGroups(mtl.Size.of(N / 32, 1, 1), mtl.Size.of(128, 1, 1));

            enc.setPipeline(p_dn_s32_f16);
            enc.setBuffer(w2_buf, 0, 0);
            enc.setBuffer(s2_buf, 0, 1);
            enc.setBuffer(act_buf, 0, 2);
            enc.setBuffer(table, 0, 3);
            enc.setBuffer(slots, 0, 4);
            enc.setBuffer(nslots, 0, 5);
            enc.setBuffer(dummy_signs, 0, 6);
            enc.setBuffer(eout_s32, 0, 7);
            enc.setValue(da, 8);
            enc.setBuffer(cpt_lut12_fp8, 0, 9);
            enc.setBuffer(table, 0, 10);
            enc.dispatchGroups(mtl.Size.of(H / 32, 1, 1), mtl.Size.of(128, 1, 1));

            if (p_tiles != null and p_up_bf64 != null and p_dn_h64 != null) {
                enc.setPipeline(p_tiles.?);
                enc.setBuffer(slots, 0, 0);
                enc.setBuffer(nslots, 0, 1);
                enc.setBuffer(table, 0, 2);
                enc.setBuffer(tiles, 0, 3);
                enc.setValue(CptTileArgs{ .experts = E, .max_tiles = 16, .check_down = 0 }, 4);
                enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

                enc.setPipeline(p_up_bf64.?);
                enc.setBuffer(w1_buf, 0, 0);
                enc.setBuffer(s1_buf, 0, 1);
                enc.setBuffer(w3_buf, 0, 2);
                enc.setBuffer(s3_buf, 0, 3);
                enc.setBuffer(x_bf, 0, 4);
                enc.setBuffer(tiles, 0, 5);
                enc.setBuffer(pairs, 0, 6);
                enc.setBuffer(wts, 0, 7);
                enc.setBuffer(act_buf, 0, 8);
                enc.setValue(ua, 9);
                enc.setBuffer(cpt_lut12_fp8, 0, 10);
                enc.setBuffer(table, 0, 11);
                enc.setBuffer(act_buf, 0, 12);
                enc.setBuffer(table, 0, 13);
                enc.dispatchGroups(mtl.Size.of(N / 32, 16, 1), mtl.Size.of(128, 1, 1));

                enc.setPipeline(p_tiles.?);
                enc.setBuffer(slots, 0, 0);
                enc.setBuffer(nslots, 0, 1);
                enc.setBuffer(table, 0, 2);
                enc.setBuffer(tiles, 0, 3);
                enc.setValue(CptTileArgs{ .experts = E, .max_tiles = 16, .check_down = 1 }, 4);
                enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

                enc.setPipeline(p_dn_h64.?);
                enc.setBuffer(w2_buf, 0, 0);
                enc.setBuffer(s2_buf, 0, 1);
                enc.setBuffer(act_buf, 0, 2);
                enc.setBuffer(tiles, 0, 3);
                enc.setBuffer(eout_nax_bf, 0, 4);
                enc.setValue(da, 5);
                enc.setBuffer(cpt_lut12_fp8, 0, 6);
                enc.setBuffer(table, 0, 7);
                enc.dispatchGroups(mtl.Size.of(H / 64, 16, 1), mtl.Size.of(128, 1, 1));
            }
        }

        enc.end();
        cb.commit();
        cb.wait();

        const sc_u16 = eout_sc.slice(u16, ROWS * H);
        const s32_u16 = eout_s32.slice(u16, ROWS * H);
        const mma_u16 = eout_mma.slice(u16, ROWS * H);
        const bf_u16 = eout_nax_bf.slice(u16, ROWS * H);
        const n64_u16 = eout_nax64.slice(u16, ROWS * H);

        var max_err_sc: f32 = 0.0;
        var max_err_s32: f32 = 0.0;
        var max_err_mma: f32 = 0.0;
        var max_err_bf: f32 = 0.0;
        var max_err_n64: f32 = 0.0;

        for (0..ROWS) |r| {
            var xr: [H]f32 = undefined;
            for (0..H) |j| xr[j] = @floatCast(@as(f16, @floatCast(bf16ToF32(x_u16[r * H + j]))));

            var g_v: [N]f32 = @splat(0.0);
            var u_v: [N]f32 = @splat(0.0);
            for (0..(N / 32)) |rsg| {
                for (0..tc_up) |tc| {
                    const sg_idx = rsg * tc_up + tc;
                    for (0..32) |lane| {
                        const out_r = rsg * 32 + lane;
                        const sc1 = cpuRowU4G128Scale(s1_raw, out_r, N, tc, tc_up);
                        const sc3 = cpuRowU4G128Scale(s3_raw, out_r, N, tc, tc_up);
                        var dec1: [128]f32 = undefined;
                        var dec3: [128]f32 = undefined;
                        cpuDecodeTrellisRow(w1_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, @intCast(sbits), 2, &dec1);
                        cpuDecodeTrellisRow(w3_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, @intCast(sbits), 2, &dec3);
                        var d1: f32 = 0.0;
                        var d3: f32 = 0.0;
                        for (0..128) |j| {
                            d1 += dec1[j] * xr[tc * 128 + j];
                            d3 += dec3[j] * xr[tc * 128 + j];
                        }
                        g_v[out_r] += d1 * sc1;
                        u_v[out_r] += d3 * sc3;
                    }
                }
            }
            var z_v: [N]f32 = undefined;
            for (0..N) |j| {
                const g = @min(bf16ToF32(f32ToBf16(g_v[j])), LIMIT);
                const u = std.math.clamp(bf16ToF32(f32ToBf16(u_v[j])), -LIMIT, LIMIT);
                const v = bf16ToF32(f32ToBf16((g / (1.0 + @exp(-g))) * u * wts_f[r]));
                z_v[j] = @floatCast(@as(f16, @floatCast(v)));
            }
            for (0..(H / 32)) |rsg| {
                for (0..32) |lane| {
                    const out_r = rsg * 32 + lane;
                    var y_acc: f32 = 0.0;
                    for (0..tc_dn) |tc| {
                        const sg_idx = rsg * tc_dn + tc;
                        const sc2 = cpuRowU4G128Scale(s2_raw, out_r, H, tc, tc_dn);
                        var dec2: [128]f32 = undefined;
                        cpuDecodeTrellisRow(w2_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, @intCast(sbits), 2, &dec2);
                        var d2: f32 = 0.0;
                        for (0..128) |j| d2 += dec2[j] * z_v[tc * 128 + j];
                        y_acc += d2 * sc2;
                    }
                    const ref_val = bf16ToF32(f32ToBf16(y_acc));
                    const idx = r * H + out_r;
                    max_err_sc = @max(max_err_sc, @abs(ref_val - bf16ToF32(sc_u16[idx])));
                    max_err_mma = @max(max_err_mma, @abs(ref_val - bf16ToF32(mma_u16[idx])));
                    if (p_up_nax64 != null and p_dn_nax64 != null) {
                        max_err_n64 = @max(max_err_n64, @abs(ref_val - bf16ToF32(n64_u16[idx])));
                    }
                    if (sbits == 12) {
                        max_err_s32 = @max(max_err_s32, @abs(ref_val - bf16ToF32(s32_u16[idx])));
                        if (p_tiles != null and p_up_bf64 != null and p_dn_h64 != null) {
                            max_err_bf = @max(max_err_bf, @abs(ref_val - bf16ToF32(bf_u16[idx])));
                        }
                    }
                }
            }
        }
        std.debug.print(
            "CPT-FP8 (cb=2) + ROW_U4_G128 (s={d}b): max_err scalar={d:.6} s32_f16={d:.6} mma={d:.6} nax_bf64={d:.6} nax64={d:.6}\n",
            .{ sbits, max_err_sc, max_err_s32, max_err_mma, max_err_bf, max_err_n64 },
        );
        try std.testing.expect(max_err_sc < 1e-3);
        try std.testing.expect(max_err_mma < 1e-3);
        if (p_up_nax64 != null and p_dn_nax64 != null) {
            try std.testing.expect(max_err_n64 < 1e-3);
        }
        if (sbits == 12) {
            try std.testing.expect(max_err_s32 < 1e-3);
            if (p_tiles != null and p_up_bf64 != null and p_dn_h64 != null) {
                try std.testing.expect(max_err_bf < 1e-3);
            }
        }
    }
}
