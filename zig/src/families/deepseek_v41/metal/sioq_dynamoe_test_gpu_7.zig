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
fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

test "dsv41 sioq_dynamoe microbenchmark (opt-in via TF_DSV41_SIOQ_BENCH=1)" {
    if (true) return; // opt-in GPU microbenchmark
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

    // Exact DeepSeek-V4.1-Flash MoE shapes: H=5120, N=2304, topk=6, NW=10 (2.5 bpw)
    const H: u32 = 5120;
    const N: u32 = 2304;
    const E: u32 = 6;
    const TOPK: u32 = 6;
    const MAX_ROWS: u32 = 32;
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

    var prng = std.Random.DefaultPrng.init(0xBEEF_1214);
    const rand = prng.random();
    for (w1_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
    @memset(s1_buf.slice(f16, E * s_up_exp_cnt), @as(f16, 0.002));
    @memset(s3_buf.slice(f16, E * s_up_exp_cnt), @as(f16, 0.002));
    @memset(s2_buf.slice(f16, E * s_dn_exp_cnt), @as(f16, 0.002));

    const signs_h = try dev.buffer(H * 4, opts);
    defer signs_h.deinit();
    const signs_n = try dev.buffer(N * 4, opts);
    defer signs_n.deinit();
    fillSigns(0x1, signs_h.slice(f32, H));
    fillSigns(0x2, signs_n.slice(f32, N));

    const x_buf = try dev.buffer(MAX_ROWS * H * 2, opts);
    defer x_buf.deinit();
    const x_rot = try dev.buffer(MAX_ROWS * H * 2, opts);
    defer x_rot.deinit();
    const act_rot = try dev.buffer(MAX_ROWS * TOPK * N * 2, opts);
    defer act_rot.deinit();
    const eout = try dev.buffer(MAX_ROWS * TOPK * H * 2, opts);
    defer eout.deinit();
    @memset(x_buf.slice(u16, MAX_ROWS * H), f32ToBf16(0.25));

    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    @memset(table.contents()[0 .. E * @sizeOf(ExpertPtrs)], 0);

    const slots = try dev.buffer(E * 3 * 4, opts);
    defer slots.deinit();
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = E;
    const pairs = try dev.buffer(MAX_ROWS * TOPK * 4, opts);
    defer pairs.deinit();
    const wts = try dev.buffer(MAX_ROWS * TOPK * 4, opts);
    defer wts.deinit();
    @memset(wts.slice(f32, MAX_ROWS * TOPK), 0.166);

    const Bench = struct {
        fn run(
            qq: mtl.Queue,
            pf: mtl.Pipeline,
            pu: mtl.Pipeline,
            pd: mtl.Pipeline,
            w1: mtl.Buffer,
            s1: mtl.Buffer,
            w3: mtl.Buffer,
            s3: mtl.Buffer,
            w2: mtl.Buffer,
            s2: mtl.Buffer,
            xb: mtl.Buffer,
            xr: mtl.Buffer,
            ar: mtl.Buffer,
            eo: mtl.Buffer,
            sh: mtl.Buffer,
            sn: mtl.Buffer,
            tbl: mtl.Buffer,
            sl: mtl.Buffer,
            nsl: mtl.Buffer,
            pa: mtl.Buffer,
            wt: mtl.Buffer,
            lut: mtl.Buffer,
            rows: u32,
            sbits: u32,
            use_bf16_x: bool,
            use_mma: bool,
        ) f64 {
            const ua = UpArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .rate_q4_w1 = NW,
                .rate_q4_w3 = NW,
                .state_bits = sbits,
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
                .state_bits_w3 = sbits,
                .x_is_bf16 = if (use_bf16_x) 1 else 0,
                .max_count = 0xFFFFFFFF,
            };
            const da = DownArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .rate_q4 = NW,
                .state_bits = sbits,
                .per_expert_data = w_dn_exp_words * 4,
                .per_expert_scale = s_dn_exp_cnt * 2,
                .tier = @backingInt(sioq.Tier.trellis_i8),
                .cb = @backingInt(sioq.Codebook.cpt_i8),
                .rot_l = 0,
                .max_count = 0xFFFFFFFF,
            };
            _ = use_mma;
            const tg_x: u32 = 256;
            const warmup: usize = 5;
            const iters: usize = 25;
            var total_s: f64 = 0.0;
            for (0..warmup + iters) |it| {
                const cb = qq.commandBuffer();
                const enc = cb.compute(.serial);
                if (!use_bf16_x) {
                    enc.setPipeline(pf);
                    enc.setBuffer(xb, 0, 0);
                    enc.setBuffer(sh, 0, 1);
                    enc.setBuffer(xr, 0, 2);
                    const fa = FwhtArgs{ .rows = rows, .hidden = H, .use_rot = 0 };
                    enc.setBytes(std.mem.asBytes(&fa), 3);
                    enc.dispatchGroups(mtl.Size.of(H / 128, rows, 1), mtl.Size.of(32, 1, 1));
                }
                enc.setPipeline(pu);
                enc.setBuffer(w1, 0, 0);
                enc.setBuffer(s1, 0, 1);
                enc.setBuffer(w3, 0, 2);
                enc.setBuffer(s3, 0, 3);
                enc.setBuffer(if (use_bf16_x) xb else xr, 0, 4);
                enc.setBuffer(tbl, 0, 5);
                enc.setBuffer(sl, 0, 6);
                enc.setBuffer(nsl, 0, 7);
                enc.setBuffer(pa, 0, 8);
                enc.setBuffer(wt, 0, 9);
                enc.setBuffer(sn, 0, 10);
                enc.setBuffer(sn, 0, 11);
                enc.setBuffer(sn, 0, 12);
                enc.setBuffer(ar, 0, 13);
                enc.setBytes(std.mem.asBytes(&ua), 14);
                enc.setBuffer(lut, 0, 15);
                enc.setBuffer(ar, 0, 16);
                enc.setBuffer(tbl, 0, 17);
                enc.dispatchGroups(mtl.Size.of(N / 128, E, 1), mtl.Size.of(tg_x, 1, 1));

                enc.setPipeline(pd);
                enc.setBuffer(w2, 0, 0);
                enc.setBuffer(s2, 0, 1);
                enc.setBuffer(ar, 0, 2);
                enc.setBuffer(tbl, 0, 3);
                enc.setBuffer(sl, 0, 4);
                enc.setBuffer(nsl, 0, 5);
                enc.setBuffer(sh, 0, 6);
                enc.setBuffer(eo, 0, 7);
                enc.setBytes(std.mem.asBytes(&da), 8);
                enc.setBuffer(lut, 0, 9);
                enc.setBuffer(tbl, 0, 10);
                enc.dispatchGroups(mtl.Size.of(H / 128, E, 1), mtl.Size.of(tg_x, 1, 1));
                enc.end();
                cb.commit();
                cb.wait();
                if (it >= warmup) total_s += cb.gpuSeconds();
            }
            return (total_s / @as(f64, @floatFromInt(iters))) * 1e6; // microseconds
        }
    };

    // 1. Decode (rows=1, 6 active experts): CPT-I8 16b ALU vs CPT_LUT12 + direct BF16
    {
        const sl = slots.slice(u32, E * 3);
        const pa = pairs.slice(u32, MAX_ROWS * TOPK);
        for (0..E) |e| {
            sl[3 * e + 0] = @intCast(e);
            sl[3 * e + 1] = @intCast(e);
            sl[3 * e + 2] = 1;
            pa[e] = @intCast(e);
        }
        const us_alu = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, 1, 16, false, false);
        const us_lut = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, 1, 12, false, false);
        const us_lut_nobf = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, 1, 12, true, false);
        std.debug.print("\nBENCH dsv41 decode (rows=1, 6 experts, H=5120, N=2304, NW=10): CPT16_ALU={d:.1}us | CPT_LUT12={d:.1}us ({d:.2}x) | CPT_LUT12+BF16_direct={d:.1}us ({d:.2}x)\n", .{
            us_alu, us_lut, us_alu / us_lut, us_lut_nobf, us_alu / us_lut_nobf,
        });
    }

    // 2. Prefill (count=16 & count=32 per expert across 6 experts): scalar rn=1..4 vs simdgroup_matrix MMA
    for ([_]u32{ 16, 32 }) |cnt| {
        const sl = slots.slice(u32, E * 3);
        const pa = pairs.slice(u32, MAX_ROWS * TOPK);
        for (0..E) |e| {
            sl[3 * e + 0] = @intCast(e);
            sl[3 * e + 1] = @intCast(e * cnt);
            sl[3 * e + 2] = cnt;
            for (0..cnt) |r| pa[e * cnt + r] = @intCast(r * TOPK + e);
        }
        const us_scalar16 = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 16, false, false);
        const us_scalar12 = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 12, true, false);
        const us_mma12 = Bench.run(q, p_fwht, p_up_mma, p_dn_mma, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 12, true, true);
        const us_up_only = Bench.run(q, p_fwht, p_up_mma, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 12, true, true);
        const us_dn_only = Bench.run(q, p_fwht, p_up, p_dn_mma, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 12, true, true);
        std.debug.print("BENCH dsv41 prefill (count={d}, 6 experts, H=5120, N=2304, NW=10): scalar_CPT16={d:.1}us | scalar_LUT12={d:.1}us ({d:.2}x) | MMA_LUT12={d:.1}us (up_mma+dn_sc={d:.1}us, up_sc+dn_mma={d:.1}us)\n", .{
            cnt, us_scalar16, us_scalar12, us_scalar16 / us_scalar12, us_mma12, us_up_only, us_dn_only,
        });
    }
}

test "dsv41 sioq_dynamoe cold header parser rejects corrupt and mismatched headers fail-closed" {
    const t = std.testing;
    const makeValid = struct {
        fn build(shard_idx: u32, shard_count: u32) sioq.FileHeader {
            var h = std.mem.zeroes(sioq.FileHeader);
            h.magic = sioq.MAGIC_V9;
            h.version_major = sioq.VERSION_MAJOR_V9;
            h.header_bytes = @sizeOf(sioq.FileHeader);
            h.shard_count = shard_count;
            h.shard_index = shard_idx;
            h.layout_abi = @backingInt(sioq.LayoutAbi.apple_nax);
            h.payload_align_bytes = 16384;
            h.header_crc32 = computeHeaderCrc(&h);
            return h;
        }
    }.build;

    // Valid shard 0 and shard 1 pass
    const h0 = makeValid(0, 2);
    const parsed0 = try validateColdShardHeader(std.mem.asBytes(&h0), 0, null);
    try t.expectEqual(h0.layout_abi, parsed0.layout_abi);
    try t.expectEqual(@as(u32, 16384), parsed0.payload_align_bytes);
    const h1 = makeValid(1, 2);
    _ = try validateColdShardHeader(std.mem.asBytes(&h1), 1, &parsed0);

    // Valid v8 + canonical ABI + 65536 align passes
    var h_v8 = makeValid(0, 1);
    h_v8.version_major = sioq.VERSION_MAJOR_V8;
    h_v8.layout_abi = @backingInt(sioq.LayoutAbi.canonical);
    h_v8.payload_align_bytes = 65536;
    h_v8.header_crc32 = computeHeaderCrc(&h_v8);
    _ = try validateColdShardHeader(std.mem.asBytes(&h_v8), 0, null);

    // Truncated header
    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&h0)[0..128], 0, null));

    // Bad magic
    var bad_magic = h0;
    bad_magic.magic ^= 1;
    bad_magic.header_crc32 = computeHeaderCrc(&bad_magic);
    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&bad_magic), 0, null));

    // Unsupported version (< V8 or > V9)
    var bad_ver_lo = h0;
    bad_ver_lo.version_major = sioq.VERSION_MAJOR_V7;
    bad_ver_lo.header_crc32 = computeHeaderCrc(&bad_ver_lo);
    try t.expectError(error.Unsupported, validateColdShardHeader(std.mem.asBytes(&bad_ver_lo), 0, null));
    var bad_ver_hi = h0;
    bad_ver_hi.version_major = sioq.VERSION_MAJOR_V9 + 1;
    bad_ver_hi.header_crc32 = computeHeaderCrc(&bad_ver_hi);
    try t.expectError(error.Unsupported, validateColdShardHeader(std.mem.asBytes(&bad_ver_hi), 0, null));

    // Corrupt CRC
    var bad_crc = h0;
    bad_crc.header_crc32 ^= 0x1;
    try t.expectError(error.BadCrc, validateColdShardHeader(std.mem.asBytes(&bad_crc), 0, null));

    // Invalid layout_abi (gap value 14 and out-of-range 99)
    for ([_]u32{ 14, 15, 99 }) |abi| {
        var bad_abi = h0;
        bad_abi.layout_abi = abi;
        bad_abi.header_crc32 = computeHeaderCrc(&bad_abi);
        try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&bad_abi), 0, null));
    }

    // Unknown abi_flags
    var bad_flags = h0;
    bad_flags.abi_flags = ~sioq.AbiFlags.KNOWN_MASK;
    bad_flags.header_crc32 = computeHeaderCrc(&bad_flags);
    try t.expectError(error.Unsupported, validateColdShardHeader(std.mem.asBytes(&bad_flags), 0, null));

    // Zero or non-power-of-2 payload_align_bytes
    for ([_]u32{ 0, 3, 1000, 12288, 24576 }) |al| {
        var bad_align = h0;
        bad_align.payload_align_bytes = al;
        bad_align.header_crc32 = computeHeaderCrc(&bad_align);
        try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&bad_align), 0, null));
    }

    // Cross-shard mismatches (layout_abi, payload_align_bytes, version_major, shard_index)
    var mis_abi = h1;
    mis_abi.layout_abi = @backingInt(sioq.LayoutAbi.nv_sm12x);
    mis_abi.header_crc32 = computeHeaderCrc(&mis_abi);
    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&mis_abi), 1, &parsed0));

    var mis_align = h1;
    mis_align.payload_align_bytes = 4096;
    mis_align.header_crc32 = computeHeaderCrc(&mis_align);
    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&mis_align), 1, &parsed0));

    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&h1), 0, null));
}

test "dsv41 metal sioq_dynamoe parseMixedExpertAux validation" {
    const t = std.testing;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const cb: u32 = @backingInt(sioq.Codebook.cpt_fp8);
    const sm: u32 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128);
    const min_sc = try expectedExpertScaleBytes(rows, cols, sm);
    const rates = [_]u16{ 8, 10, 12 };
    var entries: [3]sioq.ExpertTierEntry = undefined;
    var d_off: u64 = 0;
    var s_off: u64 = 0;
    for (rates, 0..) |rq, i| {
        const db: u64 = expectedExpertDataBytes(rows, cols, rq);
        entries[i] = .{
            .expert_id = @intCast(i),
            .sub_tier = @backingInt(sioq.Tier.trellis_i8),
            .codebook = @intCast(cb),
            .rate_q4 = rq,
            .flags = 0,
            .data_rel_off = d_off,
            .data_bytes = @intCast(db),
            .scale_rel_off = @intCast(s_off),
            .scale_bytes = @intCast(min_sc),
        };
        d_off += (db + 127) & ~@as(u64, 127);
        s_off += (min_sc + 1) & ~@as(u64, 1);
    }

    const parsed = try parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), 3, 0, 3, rows, cols, cb, sm, d_off, s_off);
    defer t.allocator.free(parsed);
    try t.expectEqual(@as(usize, 3), parsed.len);
    try t.expectEqual(@as(u16, 8), parsed[0].rate_q4);
    try t.expectEqual(@as(u16, 10), parsed[1].rate_q4);
    try t.expectEqual(@as(u16, 12), parsed[2].rate_q4);
    try t.expectEqual(entries[2].data_rel_off, parsed[2].data_rel_off);

    // Reject truncated aux table
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries)[0..32], 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject bad expert_id
    var bad = entries;
    bad[1].expert_id = 9;
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject odd rate_q4
    bad = entries;
    bad[0].rate_q4 = 9;
    bad[0].data_bytes = @intCast(expectedExpertDataBytes(rows, cols, 9));
    try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject wrong sub_tier
    bad = entries;
    bad[0].sub_tier = @backingInt(sioq.Tier.prq_i8);
    try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject mixed codebook
    bad = entries;
    bad[0].codebook = @backingInt(sioq.Codebook.cpt_i8);
    try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject misaligned data_rel_off
    bad = entries;
    bad[1].data_rel_off += 4;
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off + 128, s_off));

    // Reject OOB data_bytes / scale_bytes
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), 3, 0, 3, rows, cols, cb, sm, d_off - 1, s_off));
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), 3, 0, 3, rows, cols, cb, sm, d_off, s_off - 1));
}
