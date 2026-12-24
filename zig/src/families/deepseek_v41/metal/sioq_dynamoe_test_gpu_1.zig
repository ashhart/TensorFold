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
const cpuFwht128 = @import("sioq_dynamoe_test_helpers.zig").cpuFwht128;
const cpuDecodeTrellisRow = @import("sioq_dynamoe_test_helpers.zig").cpuDecodeTrellisRow;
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

test "dsv41 sioq_dynamoe v0.9.3 GPU parity: CPT-I8 + CurveTQ and PRQ-I8" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, ks.dsv41.sioq_dynamoe, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_fwht = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_fwht_x", false);
    defer p_fwht.deinit();
    const p_up = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up", false);
    defer p_up.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();

    const H: u32 = 256;
    const N: u32 = 128;
    const E: u32 = 1;
    const TOPK: u32 = 1;
    const ROWS: u32 = 5;
    const NW: u32 = 10;
    const SBITS: u32 = 16;
    const LIMIT: f32 = 10.0;
    const opts = mtl.ResourceOptions.shared;

    var prng = std.Random.DefaultPrng.init(0xD541_0930);
    const rand = prng.random();

    const x_buf = try dev.buffer(ROWS * H * 2, opts);
    defer x_buf.deinit();
    const x_rot = try dev.buffer(ROWS * H * 2, opts);
    defer x_rot.deinit();
    const act_rot = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_rot.deinit();
    const eout = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout.deinit();
    for (x_buf.slice(u16, ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.2);

    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    table.slice(ExpertPtrs, E)[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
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

    const signs_r_in = try dev.buffer(H * 4, opts);
    defer signs_r_in.deinit();
    const signs_l1 = try dev.buffer(N * 4, opts);
    defer signs_l1.deinit();
    const signs_l3 = try dev.buffer(N * 4, opts);
    defer signs_l3.deinit();
    const signs_r2 = try dev.buffer(N * 4, opts);
    defer signs_r2.deinit();
    const signs_l2 = try dev.buffer(H * 4, opts);
    defer signs_l2.deinit();
    fillSigns(0x1931, signs_r_in.slice(f32, H));
    fillSigns(0x2932, signs_l1.slice(f32, N));
    fillSigns(0x3933, signs_l3.slice(f32, N));
    fillSigns(0x4934, signs_r2.slice(f32, N));
    fillSigns(0x5935, signs_l2.slice(f32, H));
    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));

    // --- Subtest A: CPT-I8 (cb=1) + CurveTQ (use_rot=0, rot_l=0, rot_r_w2=0) ---
    {
        const sg_words: usize = @as(usize, NW) * 32;
        const w_up_words: usize = (N / 32) * (H / 128) * sg_words;
        const w_dn_words: usize = (H / 32) * (N / 128) * sg_words;
        const s_up_cnt: usize = (N / 128) * (H / 128);
        const s_dn_cnt: usize = (H / 128) * (N / 128);

        const w1_buf = try dev.buffer(w_up_words * 4, opts);
        defer w1_buf.deinit();
        const w3_buf = try dev.buffer(w_up_words * 4, opts);
        defer w3_buf.deinit();
        const w2_buf = try dev.buffer(w_dn_words * 4, opts);
        defer w2_buf.deinit();
        const s1_buf = try dev.buffer(s_up_cnt * 2, opts);
        defer s1_buf.deinit();
        const s3_buf = try dev.buffer(s_up_cnt * 2, opts);
        defer s3_buf.deinit();
        const s2_buf = try dev.buffer(s_dn_cnt * 2, opts);
        defer s2_buf.deinit();

        for (w1_buf.slice(u32, w_up_words)) |*x| x.* = rand.int(u32);
        for (w3_buf.slice(u32, w_up_words)) |*x| x.* = rand.int(u32);
        for (w2_buf.slice(u32, w_dn_words)) |*x| x.* = rand.int(u32);
        for (s1_buf.slice(f16, s_up_cnt)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s3_buf.slice(f16, s_up_cnt)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s2_buf.slice(f16, s_dn_cnt)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(signs_r_in, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        const fa = FwhtArgs{ .rows = ROWS, .hidden = H, .use_rot = 0 };
        enc.setBytes(std.mem.asBytes(&fa), 3);
        enc.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));

        enc.setPipeline(p_up);
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_rot, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(signs_l1, 0, 10);
        enc.setBuffer(signs_l3, 0, 11);
        enc.setBuffer(signs_r2, 0, 12);
        enc.setBuffer(act_rot, 0, 13);
        const ua = UpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = NW,
            .rate_q4_w3 = NW,
            .state_bits = SBITS,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_words * 4,
            .per_expert_data_w3 = w_up_words * 4,
            .per_expert_scale_w1 = s_up_cnt * 2,
            .per_expert_scale_w3 = s_up_cnt * 2,
            .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
            .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
            .cb_w1 = @backingInt(sioq.Codebook.cpt_i8),
            .cb_w3 = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l_w1 = 0,
            .rot_l_w3 = 0,
            .rot_r_w2 = 0,
            .state_bits_w3 = SBITS,
        };
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.setBuffer(act_rot, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout, 0, 7);
        const da = DownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = NW,
            .state_bits = SBITS,
            .per_expert_data = w_dn_words * 4,
            .per_expert_scale = s_dn_cnt * 2,
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l = 0,
        };
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));
        enc.end();
        cb.commit();
        cb.wait();

        const w1_u32 = w1_buf.slice(u32, w_up_words);
        const w3_u32 = w3_buf.slice(u32, w_up_words);
        const w2_u32 = w2_buf.slice(u32, w_dn_words);
        const s1_f16 = s1_buf.slice(f16, s_up_cnt);
        const s3_f16 = s3_buf.slice(f16, s_up_cnt);
        const s2_f16 = s2_buf.slice(f16, s_dn_cnt);
        const x_u16 = x_buf.slice(u16, ROWS * H);
        const wts_f = wts.slice(f32, ROWS);
        const eout_u16 = eout.slice(u16, ROWS * H);

        var max_err: f32 = 0.0;
        for (0..ROWS) |r| {
            var xr: [H]f32 = undefined;
            for (0..H) |j| xr[j] = @floatCast(@as(f16, @floatCast(bf16ToF32(x_u16[r * H + j]))));
            var g_v: [N]f32 = @splat(0.0);
            var u_v: [N]f32 = @splat(0.0);
            for (0..(N / 32)) |rsg| {
                for (0..(H / 128)) |tc| {
                    const sg_idx = rsg * (H / 128) + tc;
                    const sc1: f32 = @floatCast(s1_f16[tc]);
                    const sc3: f32 = @floatCast(s3_f16[tc]);
                    for (0..32) |lane| {
                        var dec1: [128]f32 = undefined;
                        var dec3: [128]f32 = undefined;
                        cpuDecodeTrellisRow(w1_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, 1, &dec1);
                        cpuDecodeTrellisRow(w3_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, 1, &dec3);
                        var d1: f32 = 0;
                        var d3: f32 = 0;
                        for (0..128) |j| {
                            d1 += dec1[j] * xr[tc * 128 + j];
                            d3 += dec3[j] * xr[tc * 128 + j];
                        }
                        g_v[rsg * 32 + lane] += d1 * sc1;
                        u_v[rsg * 32 + lane] += d3 * sc3;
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
            for (0..(H / 128)) |tr| {
                const sc2: f32 = @floatCast(s2_f16[tr]);
                for (0..4) |rsg| {
                    const sg_idx = tr * 4 + rsg;
                    for (0..32) |lane| {
                        var dec2: [128]f32 = undefined;
                        cpuDecodeTrellisRow(w2_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, 1, &dec2);
                        var d2: f32 = 0;
                        for (0..128) |j| d2 += dec2[j] * z_v[j];
                        const ref_val = bf16ToF32(f32ToBf16(d2 * sc2));
                        const gpu_val = bf16ToF32(eout_u16[r * H + tr * 128 + rsg * 32 + lane]);
                        const err = @abs(ref_val - gpu_val);
                        if (err > max_err) max_err = err;
                    }
                }
            }
        }
        try std.testing.expect(max_err < 0.05);
    }

    // --- Subtest B: PRQ-I8 (tier=7, scale_hi_row_f16) + ROT_H128 ---
    {
        const w_up_seeds: usize = N * (H / 8);
        const w_dn_seeds: usize = H * (N / 8);
        const w1_buf = try dev.buffer(w_up_seeds * 2, opts);
        defer w1_buf.deinit();
        const w3_buf = try dev.buffer(w_up_seeds * 2, opts);
        defer w3_buf.deinit();
        const w2_buf = try dev.buffer(w_dn_seeds * 2, opts);
        defer w2_buf.deinit();
        const s1_buf = try dev.buffer(N * 2, opts);
        defer s1_buf.deinit();
        const s3_buf = try dev.buffer(N * 2, opts);
        defer s3_buf.deinit();
        const s2_buf = try dev.buffer(H * 2, opts);
        defer s2_buf.deinit();

        for (w1_buf.slice(u16, w_up_seeds)) |*x| x.* = rand.int(u16);
        for (w3_buf.slice(u16, w_up_seeds)) |*x| x.* = rand.int(u16);
        for (w2_buf.slice(u16, w_dn_seeds)) |*x| x.* = rand.int(u16);
        for (s1_buf.slice(f16, N)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s3_buf.slice(f16, N)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s2_buf.slice(f16, H)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(signs_r_in, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        const fa = FwhtArgs{ .rows = ROWS, .hidden = H, .use_rot = 1 };
        enc.setBytes(std.mem.asBytes(&fa), 3);
        enc.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));

        enc.setPipeline(p_up);
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_rot, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(signs_l1, 0, 10);
        enc.setBuffer(signs_l3, 0, 11);
        enc.setBuffer(signs_r2, 0, 12);
        enc.setBuffer(act_rot, 0, 13);
        const ua = UpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = 8,
            .rate_q4_w3 = 8,
            .state_bits = 16,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_seeds * 2,
            .per_expert_data_w3 = w_up_seeds * 2,
            .per_expert_scale_w1 = N * 2,
            .per_expert_scale_w3 = N * 2,
            .tier_w1 = @backingInt(sioq.Tier.prq_i8),
            .tier_w3 = @backingInt(sioq.Tier.prq_i8),
            .cb_w1 = 0,
            .cb_w3 = 0,
            .rot_l_w1 = 0,
            .rot_l_w3 = 0,
            .rot_r_w2 = 1,
            .state_bits_w3 = 16,
        };
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.setBuffer(act_rot, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout, 0, 7);
        const da = DownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = 8,
            .state_bits = 16,
            .per_expert_data = w_dn_seeds * 2,
            .per_expert_scale = H * 2,
            .tier = @backingInt(sioq.Tier.prq_i8),
            .cb = 0,
            .rot_l = 0,
        };
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));
        enc.end();
        cb.commit();
        cb.wait();

        const w1_s = w1_buf.slice(u16, w_up_seeds);
        const w3_s = w3_buf.slice(u16, w_up_seeds);
        const w2_s = w2_buf.slice(u16, w_dn_seeds);
        const s1_f16 = s1_buf.slice(f16, N);
        const s3_f16 = s3_buf.slice(f16, N);
        const s2_f16 = s2_buf.slice(f16, H);
        const x_u16 = x_buf.slice(u16, ROWS * H);
        const sr_in = signs_r_in.slice(f32, H);
        const sr2 = signs_r2.slice(f32, N);
        const wts_f = wts.slice(f32, ROWS);
        const eout_u16 = eout.slice(u16, ROWS * H);

        var max_err: f32 = 0.0;
        for (0..ROWS) |r| {
            var xr: [H]f32 = undefined;
            for (0..(H / 128)) |tc| {
                var blk: [128]f32 = undefined;
                for (0..128) |j| blk[j] = bf16ToF32(x_u16[r * H + tc * 128 + j]) * sr_in[tc * 128 + j];
                cpuFwht128(&blk);
                for (0..128) |j| xr[tc * 128 + j] = @floatCast(@as(f16, @floatCast(blk[j])));
            }
            var z_rot: [N]f32 = undefined;
            for (0..N) |ro| {
                var d1: f32 = 0;
                var d3: f32 = 0;
                for (0..(H / 8)) |g| {
                    const b1 = sioq_math.prqDecode8I8(w1_s[ro * (H / 8) + g]);
                    const b3 = sioq_math.prqDecode8I8(w3_s[ro * (H / 8) + g]);
                    for (0..8) |j| {
                        d1 += @as(f32, @floatFromInt(b1[j])) * xr[g * 8 + j];
                        d3 += @as(f32, @floatFromInt(b3[j])) * xr[g * 8 + j];
                    }
                }
                const g = @min(bf16ToF32(f32ToBf16(d1 * @as(f32, @floatCast(s1_f16[ro])))), LIMIT);
                const u = std.math.clamp(bf16ToF32(f32ToBf16(d3 * @as(f32, @floatCast(s3_f16[ro])))), -LIMIT, LIMIT);
                z_rot[ro] = bf16ToF32(f32ToBf16((g / (1.0 + @exp(-g))) * u * wts_f[r])) * sr2[ro];
            }
            cpuFwht128(&z_rot);
            for (&z_rot) |*z| z.* = @floatCast(@as(f16, @floatCast(z.*)));
            for (0..H) |ro| {
                var d2: f32 = 0;
                for (0..(N / 8)) |g| {
                    const b2 = sioq_math.prqDecode8I8(w2_s[ro * (N / 8) + g]);
                    for (0..8) |j| d2 += @as(f32, @floatFromInt(b2[j])) * z_rot[g * 8 + j];
                }
                const ref_val = bf16ToF32(f32ToBf16(d2 * @as(f32, @floatCast(s2_f16[ro]))));
                const gpu_val = bf16ToF32(eout_u16[r * H + ro]);
                const err = @abs(ref_val - gpu_val);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 0.05);
    }
}
