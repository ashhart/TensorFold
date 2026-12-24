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

test "dsv41 sioq_dynamoe slot layout and layer parser" {
    try std.testing.expectEqual(@as(usize, 0), SLOT_BYTES % sioq_hi.HI_ALIGN_UNIVERSAL);
    try std.testing.expectEqual(@as(usize, 0), SLOT_BYTES % 16384);
    try std.testing.expectEqual(@as(usize, 18_800_640), OFF_W2S + 368_640);
    // Dynamic Metal HOT_GIB=auto sizing: ws_gib - (cold_gib + 36 GiB trunk+KV+residency margin), capped at 256 GiB.
    try std.testing.expectEqual(@as(u64, 71), try parseHotGibStr(null, 243, 136)); // 256GB Mac (243G WS) + 2.1bpw cold -> <= 225.3G residency
    try std.testing.expectEqual(@as(u64, 49), try parseHotGibStr("auto", 243, 158)); // 256GB Mac (243G WS) + 2.5bpw cold
    try std.testing.expectEqual(@as(u64, 53), try parseHotGibStr(" AUTO \n", 225, 136)); // Stock 256GB Mac (225G WS) + 2.1bpw cold
    try std.testing.expectEqual(@as(u64, 256), try parseHotGibStr("auto", 460, 136)); // 512GB Mac + 2.1bpw capped at 256
    try std.testing.expectEqual(@as(u64, 256), try parseHotGibStr(null, 460, 158)); // 512GB Mac + 2.5bpw capped at 256
    try std.testing.expectEqual(@as(u64, 0), try parseHotGibStr("auto", 140, 136)); // Tight WS saturates cleanly to 0
    try std.testing.expectEqual(@as(u64, 72), try parseHotGibStr("72", 225, 136)); // Explicit numeric override
    try std.testing.expectEqual(@as(u64, 0), try parseHotGibStr("0", 225, 136)); // Explicit disable
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("16G", 225, 136));
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("16GiB", 225, 136));
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("-4", 225, 136));
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("auto2", 225, 136));
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("12.5", 225, 136));
    // Tiled NAX BF64/H64 primary with INT8 fallback selection matrix
    try std.testing.expectEqual(CptNaxChoice.bf, selectCptNaxTiled(true, true));
    try std.testing.expectEqual(CptNaxChoice.i8, selectCptNaxTiled(true, false));
    try std.testing.expectEqual(CptNaxChoice.bf, selectCptNaxTiled(false, true));
    try std.testing.expectEqual(CptNaxChoice.none, selectCptNaxTiled(false, false));
    try std.testing.expect(!isSupportedRateQ4(7));
    try std.testing.expect(!isSupportedRateQ4(15));
    try std.testing.expect(isSupportedRateQ4(8));
    try std.testing.expect(isSupportedRateQ4(16));
    const p1 = parseLayerAndProj("layers.17.ffn.experts.w1").?;
    try std.testing.expectEqual(@as(u32, 17), p1.layer);
    try std.testing.expectEqual(@as(u8, 0), p1.proj);
    const p2 = parseLayerAndProj("model.layers.39.ffn.experts.w2").?;
    try std.testing.expectEqual(@as(u32, 39), p2.layer);
    try std.testing.expectEqual(@as(u8, 2), p2.proj);
    try std.testing.expect(parseLayerAndProj("layers.0.attn.wq_a.weight") == null);
}

fn cpuFwht128(v: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = v[i + j];
                const b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const inv_sqrt128: f32 = 0.08838834764831845;
    for (v) |*x| x.* *= inv_sqrt128;
}

fn cpuDecodeTrellisRow(sg_ptr: []const u32, lane: usize, nw: usize, s_bits: u5, cb: u32, out: *[128]f32) void {
    var w: [16]u32 = @splat(0);
    var w_off: usize = 0;
    var in_off: usize = 0;
    while (w_off + 4 <= nw) : ({
        w_off += 4;
        in_off += 128;
    }) {
        inline for (0..4) |k| w[w_off + k] = sg_ptr[in_off + lane * 4 + k];
    }
    if (w_off + 2 <= nw) {
        w[w_off + 0] = sg_ptr[in_off + lane * 2 + 0];
        w[w_off + 1] = sg_ptr[in_off + lane * 2 + 1];
        w_off += 2;
        in_off += 64;
    }
    if (w_off + 1 <= nw) w[w_off] = sg_ptr[in_off + lane];

    const pat: [4]u32 = switch (nw) {
        8 => .{ 2, 2, 2, 2 },
        9 => .{ 2, 2, 2, 3 },
        10 => .{ 2, 3, 2, 3 },
        11 => .{ 2, 3, 3, 3 },
        12 => .{ 3, 3, 3, 3 },
        13 => .{ 3, 3, 3, 4 },
        14 => .{ 3, 4, 3, 4 },
        16 => .{ 4, 4, 4, 4 },
        else => .{ 2, 3, 2, 3 },
    };
    const total_bits: u32 = @intCast(nw * 32);
    const s_mask: u32 = (@as(u32, 1) << s_bits) - 1;
    const shift_up: u4 = @intCast(16 - @as(u32, s_bits));
    var end_bit: u32 = 0;
    for (0..32) |g| {
        for (0..4) |j| {
            end_bit += pat[j];
            const bp = total_bits - end_bit;
            const wi: usize = bp >> 5;
            const bo: u5 = @intCast(bp & 31);
            var val: u32 = w[wi] >> bo;
            if (@as(u32, bo) + s_bits > 32) {
                const wi1: usize = if (wi + 1 < nw) wi + 1 else 0;
                val |= w[wi1] << @intCast(32 - @as(u32, bo));
            }
            const st16: u16 = @intCast((val & s_mask) << shift_up);
            out[g * 4 + j] = if (cb == 2)
                cptEvalFp8F32(st16)
            else
                @floatFromInt(if (cb == 1) sioq_math.cptEvalI8(st16) else sioq_math.pop25EvalI8(st16));
        }
    }
}

fn cpuDecodePop25Row(sg_ptr: []const u32, lane: usize, nw: usize, s_bits: u5, out: *[128]f32) void {
    cpuDecodeTrellisRow(sg_ptr, lane, nw, s_bits, @backingInt(sioq.Codebook.pop25), out);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

test "dsv41 sioq_dynamoe GPU parity: cold POP25 16-bit rn=1/2/5 + hot skip" {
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
    const p_tally = try mtl.Pipeline.init(dev, lib, "tf_dsv41_dynamoe_tally", false);
    defer p_tally.deinit();

    const H: u32 = 256;
    const N: u32 = 128;
    const E: u32 = 2;
    const TOPK: u32 = 2;
    const ROWS: u32 = 5;
    const NW: u32 = 10; // POP25_250
    const SBITS: u32 = 16;
    const LIMIT: f32 = 10.0;

    const sg_words: usize = @as(usize, NW) * 32;
    const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
    const s_up_exp_cnt: usize = (N / 128) * (H / 128);
    const s_dn_exp_cnt: usize = (H / 128) * (N / 128);

    const opts = mtl.ResourceOptions.shared;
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

    var prng = std.Random.DefaultPrng.init(0xD541_0920);
    const rand = prng.random();
    for (w1_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
    for (s1_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.015 + 0.01 * rand.float(f32));
    for (s3_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.015 + 0.01 * rand.float(f32));
    for (s2_buf.slice(f16, E * s_dn_exp_cnt)) |*x| x.* = @floatCast(0.015 + 0.01 * rand.float(f32));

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
    fillSigns(0x1111, signs_r_in.slice(f32, H));
    fillSigns(0x2222, signs_l1.slice(f32, N));
    fillSigns(0x3333, signs_l3.slice(f32, N));
    fillSigns(0x4444, signs_r2.slice(f32, N));
    fillSigns(0x5555, signs_l2.slice(f32, H));

    const x_buf = try dev.buffer(ROWS * H * 2, opts);
    defer x_buf.deinit();
    const x_rot = try dev.buffer(ROWS * H * 2, opts);
    defer x_rot.deinit();
    const act_rot = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_rot.deinit();
    const eout = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout.deinit();
    for (x_buf.slice(u16, ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.5);
    @memset(eout.slice(u16, ROWS * TOPK * H), f32ToBf16(42.0)); // sentinel for hot skip check

    // Expert 0 = cold (null ptrs), Expert 1 = hot (non-null ptrs -> must be skipped by POP25!)
    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    const tbl = table.slice(ExpertPtrs, E);
    tbl[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    tbl[1] = .{ .w1p = 0x1000, .w1s = 0x2000, .w3p = 0x3000, .w3s = 0x4000, .w2p = 0x5000, .w2s = 0x6000 };

    // Slot 0: expert 0 gets all 5 rows (exercises rn=4 then rn=1); Slot 1: expert 1 gets 2 rows (skipped!)
    const slots = try dev.buffer(6 * 4, opts);
    defer slots.deinit();
    const sl = slots.slice(u32, 6);
    sl[0] = 0;
    sl[1] = 0;
    sl[2] = 5;
    sl[3] = 1;
    sl[4] = 5;
    sl[5] = 2;
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = 2;
    const pairs = try dev.buffer(7 * 4, opts);
    defer pairs.deinit();
    const pa = pairs.slice(u32, 7);
    pa[0] = 0 * TOPK + 0;
    pa[1] = 1 * TOPK + 0;
    pa[2] = 2 * TOPK + 0;
    pa[3] = 3 * TOPK + 0;
    pa[4] = 4 * TOPK + 0;
    pa[5] = 0 * TOPK + 1;
    pa[6] = 2 * TOPK + 1;
    const wts = try dev.buffer(ROWS * TOPK * 4, opts);
    defer wts.deinit();
    for (wts.slice(f32, ROWS * TOPK)) |*w| w.* = 0.25 + 0.5 * rand.float(f32);
    const tally = try dev.buffer(E * 4, opts);
    defer tally.deinit();
    @memset(tally.slice(u32, E), 0);
    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));

    const cb = q.commandBuffer();
    const enc = cb.compute(.serial);
    // 1. FWHT X
    enc.setPipeline(p_fwht);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(signs_r_in, 0, 1);
    enc.setBuffer(x_rot, 0, 2);
    const fa = FwhtArgs{ .rows = ROWS, .hidden = H };
    enc.setBytes(std.mem.asBytes(&fa), 3);
    enc.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));
    // 2. UP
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
        .per_expert_data_w1 = w_up_exp_words * 4,
        .per_expert_data_w3 = w_up_exp_words * 4,
        .per_expert_scale_w1 = s_up_exp_cnt * 2,
        .per_expert_scale_w3 = s_up_exp_cnt * 2,
    };
    enc.setBytes(std.mem.asBytes(&ua), 14);
    enc.setBuffer(cpt_lut12, 0, 15);
    enc.setBuffer(act_rot, 0, 16);
    enc.setBuffer(table, 0, 17);
    enc.dispatchGroups(mtl.Size.of(N / 128, 2, 1), mtl.Size.of(256, 1, 1));
    // 3. DOWN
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
        .per_expert_data = w_dn_exp_words * 4,
        .per_expert_scale = s_dn_exp_cnt * 2,
    };
    enc.setBytes(std.mem.asBytes(&da), 8);
    enc.setBuffer(cpt_lut12, 0, 9);
    enc.setBuffer(table, 0, 10);
    enc.dispatchGroups(mtl.Size.of(H / 128, 2, 1), mtl.Size.of(256, 1, 1));
    // 4. TALLY
    enc.setPipeline(p_tally);
    enc.setBuffer(slots, 0, 0);
    enc.setBuffer(nslots, 0, 1);
    enc.setBuffer(tally, 0, 2);
    const ta = TallyArgs{ .layer = 0, .experts = E };
    enc.setBytes(std.mem.asBytes(&ta), 3);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    enc.end();
    cb.commit();
    cb.wait();

    // Verify tally
    try std.testing.expectEqual(@as(u32, 5), tally.slice(u32, E)[0]);
    try std.testing.expectEqual(@as(u32, 2), tally.slice(u32, E)[1]);

    // Verify hot expert (slot 1 -> positions 5, 6) was untouched (sentinel 42.0 preserved)
    const eout_u16 = eout.slice(u16, ROWS * TOPK * H);
    const sentinel = f32ToBf16(42.0);
    for (5..7) |pos| {
        for (0..H) |h| try std.testing.expectEqual(sentinel, eout_u16[pos * H + h]);
    }

    // Verify cold expert 0 (positions 0..4) against exact CPU reference
    const w1_u32 = w1_buf.slice(u32, E * w_up_exp_words);
    const w3_u32 = w3_buf.slice(u32, E * w_up_exp_words);
    const w2_u32 = w2_buf.slice(u32, E * w_dn_exp_words);
    const s1_f16 = s1_buf.slice(f16, E * s_up_exp_cnt);
    const s3_f16 = s3_buf.slice(f16, E * s_up_exp_cnt);
    const s2_f16 = s2_buf.slice(f16, E * s_dn_exp_cnt);
    const x_u16 = x_buf.slice(u16, ROWS * H);
    const sr_in = signs_r_in.slice(f32, H);
    const sl1 = signs_l1.slice(f32, N);
    const sl3 = signs_l3.slice(f32, N);
    const sr2 = signs_r2.slice(f32, N);
    const sl2 = signs_l2.slice(f32, H);
    const wts_f = wts.slice(f32, ROWS * TOPK);

    var max_abs_err: f32 = 0.0;
    for (0..5) |r| {
        var xr: [H]f32 = undefined;
        for (0..(H / 128)) |tc| {
            var blk: [128]f32 = undefined;
            for (0..128) |j| blk[j] = bf16ToF32(x_u16[r * H + tc * 128 + j]) * sr_in[tc * 128 + j];
            cpuFwht128(&blk);
            for (0..128) |j| xr[tc * 128 + j] = @floatCast(@as(f16, @floatCast(blk[j])));
        }
        var g_rot: [128]f32 = @splat(0.0);
        var u_rot: [128]f32 = @splat(0.0);
        for (0..(N / 32)) |rsg| {
            for (0..(H / 128)) |tc| {
                const sg_idx = rsg * (H / 128) + tc;
                const sc1: f32 = @floatCast(s1_f16[tc]);
                const sc3: f32 = @floatCast(s3_f16[tc]);
                for (0..32) |lane| {
                    var dec1: [128]f32 = undefined;
                    var dec3: [128]f32 = undefined;
                    cpuDecodePop25Row(w1_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, &dec1);
                    cpuDecodePop25Row(w3_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, &dec3);
                    var d1: f32 = 0;
                    var d3: f32 = 0;
                    for (0..128) |j| {
                        d1 += dec1[j] * xr[tc * 128 + j];
                        d3 += dec3[j] * xr[tc * 128 + j];
                    }
                    g_rot[rsg * 32 + lane] += d1 * sc1;
                    u_rot[rsg * 32 + lane] += d3 * sc3;
                }
            }
        }
        cpuFwht128(&g_rot);
        cpuFwht128(&u_rot);
        var z_rot: [128]f32 = undefined;
        const wt = wts_f[pa[r]];
        for (0..128) |j| {
            const g = @min(bf16ToF32(f32ToBf16(g_rot[j] * sl1[j])), LIMIT);
            const u = std.math.clamp(bf16ToF32(f32ToBf16(u_rot[j] * sl3[j])), -LIMIT, LIMIT);
            const v = bf16ToF32(f32ToBf16((g / (1.0 + @exp(-g))) * u * wt));
            z_rot[j] = v * sr2[j];
        }
        cpuFwht128(&z_rot);
        for (&z_rot) |*z| z.* = @floatCast(@as(f16, @floatCast(z.*)));

        for (0..(H / 128)) |tr| {
            var y_rot: [128]f32 = @splat(0.0);
            const sc2: f32 = @floatCast(s2_f16[tr]);
            for (0..4) |rsg| {
                const sg_idx = tr * 4 + rsg;
                for (0..32) |lane| {
                    var dec2: [128]f32 = undefined;
                    cpuDecodePop25Row(w2_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, &dec2);
                    var d2: f32 = 0;
                    for (0..128) |j| d2 += dec2[j] * z_rot[j];
                    y_rot[rsg * 32 + lane] = d2 * sc2;
                }
            }
            cpuFwht128(&y_rot);
            for (0..128) |j| {
                const ref_val = bf16ToF32(f32ToBf16(y_rot[j] * sl2[tr * 128 + j]));
                const gpu_val = bf16ToF32(eout_u16[r * H + tr * 128 + j]);
                const err = @abs(ref_val - gpu_val);
                if (err > max_abs_err) max_abs_err = err;
            }
        }
    }
    try std.testing.expect(max_abs_err < 0.05);
}

test {
    _ = @import("sioq_dynamoe_test_gpu_1.zig");
    _ = @import("sioq_dynamoe_test_gpu_2.zig");
    _ = @import("sioq_dynamoe_test_gpu_3.zig");
    _ = @import("sioq_dynamoe_test_gpu_4.zig");
    _ = @import("sioq_dynamoe_test_gpu_5.zig");
    _ = @import("sioq_dynamoe_test_gpu_6.zig");
    _ = @import("sioq_dynamoe_test_gpu_7.zig");
    _ = @import("sioq_dynamoe_test_gpu_8.zig");
}
