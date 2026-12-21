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

test "dsv41 sioq_dynamoe GPU parity: W2 amortized inv-FWHT + W3 rates 14/16 + G128_F16 scale_mode=16" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, ks.dsv41.sioq_dynamoe, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();
    const p_dn_s32 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_dec_s32", false);
    defer p_dn_s32.deinit();
    const p_comb = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_combine_inv_fwht", false);
    defer p_comb.deinit();
    const p_yr = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_inv_fwht_yr", false);
    defer p_yr.deinit();

    const H: u32 = 256;
    const N: u32 = 256;
    const E: u32 = 4;
    const TOPK: u32 = 4;
    const ROWS: u32 = 3;
    const opts = mtl.ResourceOptions.shared;

    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));
    const cpt_lut12_i8 = try dev.buffer(4096, opts);
    defer cpt_lut12_i8.deinit();
    fillCptLut12I8(cpt_lut12_i8.slice(i8, 4096));

    const signs_l2 = try dev.buffer(H * 4, opts);
    defer signs_l2.deinit();
    fillSigns(0x55AA_7711, signs_l2.slice(f32, H));

    const act_rot = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_rot.deinit();
    const eout_ref = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_ref.deinit();
    const eout_rot = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_rot.deinit();
    const out_comb = try dev.buffer(ROWS * H * 2, opts);
    defer out_comb.deinit();
    const yr_buf = try dev.buffer(ROWS * H * 4, opts);
    defer yr_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xC703_2026);
    const rand = prng.random();
    for (act_rot.slice(f16, ROWS * TOPK * N)) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 0.5);

    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    @memset(table.contents()[0 .. E * @sizeOf(ExpertPtrs)], 0);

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

    const where = try dev.buffer(ROWS * TOPK * 4, opts);
    defer where.deinit();
    const ids = try dev.buffer(ROWS * TOPK * 4, opts);
    defer ids.deinit();
    for (0..ROWS) |r| {
        for (0..TOPK) |k| {
            where.slice(u32, ROWS * TOPK)[r * TOPK + k] = @intCast(k * ROWS + r);
            ids.slice(u32, ROWS * TOPK)[r * TOPK + k] = @intCast(k);
        }
    }

    for ([_]u32{ 14, 16 }) |nw| {
        const sg_words: usize = @as(usize, nw) * 32;
        const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
        const s_g128_cnt: usize = @as(usize, H) * (N / 128); // scale_mode = 16 (G128_F16)

        const w2_buf = try dev.buffer(E * w_dn_exp_words * 4, opts);
        defer w2_buf.deinit();
        const s2_buf = try dev.buffer(E * s_g128_cnt * 2, opts);
        defer s2_buf.deinit();
        for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
        for (s2_buf.slice(f16, E * s_g128_cnt)) |*x| x.* = @floatCast(0.002 + 0.0015 * rand.float(f32));

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);

        // Reference: per-expert rot_l=1 with scale_mode=16 (G128_F16)
        const da_ref = DownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = nw,
            .state_bits = 12,
            .per_expert_data = w_dn_exp_words * 4,
            .per_expert_scale = s_g128_cnt * 2,
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l = 1,
            .max_count = 0xFFFFFFFF,
            .scale_mode = @backingInt(sioq.ScaleMode.trellis_g128_f16),
        };
        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_ref, 0, 7);
        enc.setBytes(std.mem.asBytes(&da_ref), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, E, 1), mtl.Size.of(256, 1, 1));

        // W2+W3 fast path: s32 down (rot_l=0) + single amortized combine_inv_fwht!
        var da_w2 = da_ref;
        da_w2.rot_l = 0;
        enc.setPipeline(p_dn_s32);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_rot, 0, 7);
        enc.setBytes(std.mem.asBytes(&da_w2), 8);
        enc.setBuffer(cpt_lut12_i8, 0, 9);
        enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 32, E, 1), mtl.Size.of(128, 1, 1));

        enc.setPipeline(p_comb);
        enc.setBuffer(eout_rot, 0, 0);
        enc.setBuffer(where, 0, 1);
        enc.setBuffer(ids, 0, 2);
        enc.setBuffer(signs_l2, 0, 3);
        enc.setBuffer(out_comb, 0, 4);
        const ca = CombInvFwhtArgs{ .rows = ROWS, .hidden = H, .topk = TOPK, .per_group = 1 };
        enc.setBytes(std.mem.asBytes(&ca), 5);
        enc.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));

        enc.end();
        cb.commit();
        cb.wait();

        // Also test prefill in-place inv_fwht_yr on CPU-summed eout_rot
        const erot = eout_rot.slice(u16, ROWS * TOPK * H);
        const yr_s = yr_buf.slice(f32, ROWS * H);
        for (0..ROWS) |r| {
            for (0..H) |h| {
                var sum: f32 = 0;
                for (0..TOPK) |k| sum += bf16ToF32(erot[(k * ROWS + r) * H + h]);
                yr_s[r * H + h] = sum;
            }
        }
        const cb2 = q.commandBuffer();
        const enc2 = cb2.compute(.serial);
        enc2.setPipeline(p_yr);
        enc2.setBuffer(yr_buf, 0, 0);
        enc2.setBuffer(signs_l2, 0, 1);
        const ya = InvFwhtYrArgs{ .rows = ROWS, .hidden = H };
        enc2.setBytes(std.mem.asBytes(&ya), 2);
        enc2.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));
        enc2.end();
        cb2.commit();
        cb2.wait();

        const eref = eout_ref.slice(u16, ROWS * TOPK * H);
        const got_comb = out_comb.slice(u16, ROWS * H);
        var max_diff_comb: f32 = 0.0;
        var max_diff_yr: f32 = 0.0;
        for (0..ROWS) |r| {
            for (0..H) |h| {
                var ref_sum: f32 = 0;
                for (0..TOPK) |k| ref_sum += bf16ToF32(eref[(k * ROWS + r) * H + h]);
                const dc = @abs(ref_sum - bf16ToF32(got_comb[r * H + h]));
                const dy = @abs(ref_sum - yr_s[r * H + h]);
                if (dc > max_diff_comb) max_diff_comb = dc;
                if (dy > max_diff_yr) max_diff_yr = dy;
            }
        }
        try std.testing.expect(max_diff_comb < 0.02);
        try std.testing.expect(max_diff_yr < 0.02);
    }
}
