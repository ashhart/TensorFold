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

test "dsv41 sioq_dynamoe GPU parity: CPT_LUT12, direct BF16 ROT_NONE, and simdgroup_matrix MMA prefill" {
    // 0. Verify all 4096 entries of CPT_LUT12 are 0-ULP bit-identical to cptEvalI8(s << 4).
    var lut_check: [4096]f16 = undefined;
    fillCptLut12(&lut_check);
    for (0..4096) |s| {
        const want: f32 = @floatFromInt(sioq_math.cptEvalI8(@as(u16, @intCast(s)) << 4));
        const got: f32 = @floatCast(lut_check[s]);
        try std.testing.expectEqual(want, got);
    }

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
    const p_up_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up_mma", false);
    defer p_up_mma.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();
    const p_dn_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down_mma", false);
    defer p_dn_mma.deinit();

    const H: u32 = 256;
    const N: u32 = 256;
    const E: u32 = 3;
    const TOPK: u32 = 2;
    const MAX_ROWS: u32 = 24;
    const NW: u32 = 10;
    const LIMIT: f32 = 10.0;
    const opts = mtl.ResourceOptions.shared;

    const sg_words: usize = @as(usize, NW) * 32;
    const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
    const s_up_exp_cnt: usize = (N / 128) * (H / 128);
    const s_dn_exp_cnt: usize = (H / 128) * (N / 128);

    const w1_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w1_buf.deinit();
    const w3_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w3_buf.deinit();
    const w2_buf = try dev.buffer(E * w_dn_exp_words * 4, opts);
    defer w2_buf.deinit();
    const s1_buf = try dev.buffer(E * s_up_exp_cnt * 2, opts);
    defer s1_buf.deinit();
    const s3_buf = try dev.buffer(E * s_up_exp_cnt * 2, opts);
    defer s3_buf.deinit();
    const s2_buf = try dev.buffer(E * s_dn_exp_cnt * 2, opts);
    defer s2_buf.deinit();
    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));

    var prng = std.Random.DefaultPrng.init(0xD541_1214);
    const rand = prng.random();
    for (w1_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
    for (s1_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.002 + 0.0015 * rand.float(f32));
    for (s3_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.002 + 0.0015 * rand.float(f32));
    for (s2_buf.slice(f16, E * s_dn_exp_cnt)) |*x| x.* = @floatCast(0.002 + 0.0015 * rand.float(f32));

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
    fillSigns(0xA111, signs_r_in.slice(f32, H));
    fillSigns(0xA222, signs_l1.slice(f32, N));
    fillSigns(0xA333, signs_l3.slice(f32, N));
    fillSigns(0xA444, signs_r2.slice(f32, N));
    fillSigns(0xA555, signs_l2.slice(f32, H));

    const x_buf = try dev.buffer(MAX_ROWS * H * 2, opts);
    defer x_buf.deinit();
    const x_rot = try dev.buffer(MAX_ROWS * H * 2, opts);
    defer x_rot.deinit();
    const act_scalar = try dev.buffer(MAX_ROWS * TOPK * N * 2, opts);
    defer act_scalar.deinit();
    const act_mma = try dev.buffer(MAX_ROWS * TOPK * N * 2, opts);
    defer act_mma.deinit();
    const eout_scalar = try dev.buffer(MAX_ROWS * TOPK * H * 2, opts);
    defer eout_scalar.deinit();
    const eout_mma = try dev.buffer(MAX_ROWS * TOPK * H * 2, opts);
    defer eout_mma.deinit();
    for (x_buf.slice(u16, MAX_ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.2);

    // Expert 0 & 1 = cold, Expert 2 = hot (must be skipped!)
    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    const tbl = table.slice(ExpertPtrs, E);
    tbl[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    tbl[1] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    tbl[2] = .{ .w1p = 0x1000, .w1s = 0x2000, .w3p = 0x3000, .w3s = 0x4000, .w2p = 0x5000, .w2s = 0x6000 };

    const slots = try dev.buffer(9 * 4, opts);
    defer slots.deinit();
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    const pairs = try dev.buffer(MAX_ROWS * TOPK * 4, opts);
    defer pairs.deinit();
    const wts = try dev.buffer(MAX_ROWS * TOPK * 4, opts);
    defer wts.deinit();
    for (wts.slice(f32, MAX_ROWS * TOPK)) |*w| w.* = 0.25 + 0.5 * rand.float(f32);

    // Case 1: CPT-I8 12-bit (CPT_LUT12) + CurveTQ ROT_NONE (direct BF16 X, zero fwht_x!) for count = 16, 13, 21
    for ([_]u32{ 16, 13, 21 }) |cnt| {
        const sl = slots.slice(u32, 9);
        // Slot 0: expert 0 gets `cnt` rows (>= 8 -> MMA); Slot 1: expert 1 gets 5 rows (< 8 -> scalar tail); Slot 2:
        sl[0] = 0;
        sl[1] = 0;
        sl[2] = cnt;
        sl[3] = 1;
        sl[4] = cnt;
        sl[5] = 5;
        sl[6] = 2;
        sl[7] = cnt + 5;
        sl[8] = 3;
        nslots.slice(u32, 1)[0] = 3;
        const pa = pairs.slice(u32, MAX_ROWS * TOPK);
        for (0..cnt) |i| pa[i] = @intCast(i * TOPK + 0);
        for (0..5) |i| pa[cnt + i] = @intCast((i * 2) * TOPK + 1);
        for (0..3) |i| pa[cnt + 5 + i] = @intCast((i * 3) * TOPK + 1);

        const sentinel = f32ToBf16(42.0);
        @memset(eout_scalar.slice(u16, MAX_ROWS * TOPK * H), sentinel);
        @memset(eout_mma.slice(u16, MAX_ROWS * TOPK * H), sentinel);

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);

        // Reference path: fwht_x(use_rot=0) -> scalar up -> scalar down
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(signs_r_in, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        const fa = FwhtArgs{ .rows = MAX_ROWS, .hidden = H, .use_rot = 0 };
        enc.setBytes(std.mem.asBytes(&fa), 3);
        enc.dispatchGroups(mtl.Size.of(H / 128, MAX_ROWS, 1), mtl.Size.of(32, 1, 1));

        var ua_ref = UpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = NW,
            .rate_q4_w3 = NW,
            .state_bits = 12,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_exp_words * 4,
            .per_expert_data_w3 = w_up_exp_words * 4,
            .per_expert_scale_w1 = s_up_exp_cnt * 2,
            .per_expert_scale_w3 = s_up_exp_cnt * 2,
            .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
            .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
            .cb_w1 = @backingInt(sioq.Codebook.cpt_i8),
            .cb_w3 = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l_w1 = 0,
            .rot_l_w3 = 0,
            .rot_r_w2 = 0,
            .state_bits_w3 = 12,
            .x_is_bf16 = 0,
            .max_count = 0xFFFFFFFF,
        };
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
        enc.setBuffer(act_scalar, 0, 13);
        enc.setBytes(std.mem.asBytes(&ua_ref), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.setBuffer(act_scalar, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 3, 1), mtl.Size.of(256, 1, 1));

        var da_ref = DownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = NW,
            .state_bits = 12,
            .per_expert_data = w_dn_exp_words * 4,
            .per_expert_scale = s_dn_exp_cnt * 2,
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l = 0,
            .max_count = 0xFFFFFFFF,
        };
        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_scalar, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_scalar, 0, 7);
        enc.setBytes(std.mem.asBytes(&da_ref), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, 3, 1), mtl.Size.of(256, 1, 1));

        // Fast path: NO fwht_x (direct BF16 X via x_is_bf16=1!) + MMA(count>=8) + scalar tail(max_count=7)
        var ua_mma = ua_ref;
        ua_mma.x_is_bf16 = 1;
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_buf, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(signs_l1, 0, 10);
        enc.setBuffer(signs_l3, 0, 11);
        enc.setBuffer(signs_r2, 0, 12);
        enc.setBuffer(act_mma, 0, 13);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.setBuffer(act_mma, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.setPipeline(p_up_mma);
        enc.setBytes(std.mem.asBytes(&ua_mma), 14);
        enc.dispatchGroups(mtl.Size.of(N / 128, 3, 1), mtl.Size.of(256, 1, 1));
        var ua_tail = ua_mma;
        ua_tail.max_count = 7;
        enc.setPipeline(p_up);
        enc.setBytes(std.mem.asBytes(&ua_tail), 14);
        enc.dispatchGroups(mtl.Size.of(N / 128, 3, 1), mtl.Size.of(256, 1, 1));

        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_mma, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_mma, 0, 7);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.setPipeline(p_dn_mma);
        enc.setBytes(std.mem.asBytes(&da_ref), 8);
        enc.dispatchGroups(mtl.Size.of(H / 128, 3, 1), mtl.Size.of(256, 1, 1));
        var da_tail = da_ref;
        da_tail.max_count = 7;
        enc.setPipeline(p_dn);
        enc.setBytes(std.mem.asBytes(&da_tail), 8);
        enc.dispatchGroups(mtl.Size.of(H / 128, 3, 1), mtl.Size.of(256, 1, 1));

        enc.end();
        cb.commit();
        cb.wait();

        const ref_u16 = eout_scalar.slice(u16, MAX_ROWS * TOPK * H);
        const got_u16 = eout_mma.slice(u16, MAX_ROWS * TOPK * H);

        // Hot expert (slot 2) must be untouched
        for (cnt + 5..cnt + 8) |pos| {
            for (0..H) |h| try std.testing.expectEqual(sentinel, got_u16[pos * H + h]);
        }
        // Scalar tail slot 1 (direct BF16 X vs fwht_x(use_rot=0)) must be 0-ULP bit-identical!
        for (cnt..cnt + 5) |pos| {
            for (0..H) |h| try std.testing.expectEqual(ref_u16[pos * H + h], got_u16[pos * H + h]);
        }
        // MMA slot 0 must match scalar within < 1e-2 FP16 tolerance!
        var max_diff: f32 = 0.0;
        for (0..cnt) |pos| {
            for (0..H) |h| {
                const d = @abs(bf16ToF32(ref_u16[pos * H + h]) - bf16ToF32(got_u16[pos * H + h]));
                if (d > max_diff) max_diff = d;
            }
        }
        try std.testing.expect(max_diff < 1e-2);
    }

    // Case 2: POP25 16-bit + ROT_H128 (FWHT enabled!) MMA vs scalar for count = 16
    {
        const cnt: u32 = 16;
        const sl = slots.slice(u32, 9);
        sl[0] = 0;
        sl[1] = 0;
        sl[2] = cnt;
        nslots.slice(u32, 1)[0] = 1;
        const pa = pairs.slice(u32, MAX_ROWS * TOPK);
        for (0..cnt) |i| pa[i] = @intCast(i * TOPK + 0);

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(signs_r_in, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        const fa = FwhtArgs{ .rows = MAX_ROWS, .hidden = H, .use_rot = 1 };
        enc.setBytes(std.mem.asBytes(&fa), 3);
        enc.dispatchGroups(mtl.Size.of(H / 128, MAX_ROWS, 1), mtl.Size.of(32, 1, 1));

        const ua = UpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = NW,
            .rate_q4_w3 = NW,
            .state_bits = 16,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_exp_words * 4,
            .per_expert_data_w3 = w_up_exp_words * 4,
            .per_expert_scale_w1 = s_up_exp_cnt * 2,
            .per_expert_scale_w3 = s_up_exp_cnt * 2,
            .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
            .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
            .cb_w1 = @backingInt(sioq.Codebook.pop25),
            .cb_w3 = @backingInt(sioq.Codebook.pop25),
            .rot_l_w1 = 1,
            .rot_l_w3 = 1,
            .rot_r_w2 = 1,
            .state_bits_w3 = 16,
            .x_is_bf16 = 0,
            .max_count = 0xFFFFFFFF,
        };
        const da = DownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = NW,
            .state_bits = 16,
            .per_expert_data = w_dn_exp_words * 4,
            .per_expert_scale = s_dn_exp_cnt * 2,
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.pop25),
            .rot_l = 1,
            .max_count = 0xFFFFFFFF,
        };

        // Scalar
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
        enc.setBuffer(act_scalar, 0, 13);
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.setBuffer(act_scalar, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_scalar, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_scalar, 0, 7);
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));

        // MMA
        enc.setPipeline(p_up_mma);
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
        enc.setBuffer(act_mma, 0, 13);
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.setBuffer(act_mma, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn_mma);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_mma, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_mma, 0, 7);
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.end();
        cb.commit();
        cb.wait();

        const ref_u16 = eout_scalar.slice(u16, MAX_ROWS * TOPK * H);
        const got_u16 = eout_mma.slice(u16, MAX_ROWS * TOPK * H);
        var max_diff: f32 = 0.0;
        for (0..cnt) |pos| {
            for (0..H) |h| {
                const d = @abs(bf16ToF32(ref_u16[pos * H + h]) - bf16ToF32(got_u16[pos * H + h]));
                if (d > max_diff) max_diff = d;
            }
        }
        try std.testing.expect(max_diff < 1e-2);
    }
}
