//! Host-only tests for TFQ low-rate descriptors, SMEM aliasing bounds, and MoE dispatch grids.
const std = @import("std");
const tfq6 = @import("tfq3_format.zig").tfq6;
const moe = @import("tfq6_moe.zig");
const launch = @import("tfq6_moe_launch.zig");
const moe_plan = @import("tfq6_moe_plan.zig");

const LaneDesc = struct { widx_lo: u32, widx_hi: u32, off: u32, tw: u32 };

fn makeLaneDescRef(r2: u32, lane: u32) LaneDesc {
    const ks: u32 = if (r2 <= 2) (r2 << 1) else if ((r2 & 1) != 0) 6 else 8;
    const fb: u32 = if (r2 <= 2) 0 else (r2 - 3) >> 1;
    const wc: u32 = ks << 1;
    const tw: u32 = wc + fb * 8;
    const b_lo: u32 = 14 + (lane + 1) * ks;
    const widx_lo: u32 = b_lo >> 5;
    const off: u32 = b_lo & 31;
    const widx_hi: u32 = widx_lo + ks;
    return .{ .widx_lo = widx_lo, .widx_hi = widx_hi, .off = off, .tw = tw };
}

test "CUDA TFQ v6: rate_x2 1..2 specs, lane descriptors, and zero-bias dot identity hold" {
    try std.testing.expect(!tfq6.validRateX2(0));
    try std.testing.expect(!tfq6.validRateX2(13));
    try std.testing.expectError(error.InvalidTfq6Rate, tfq6.rateSpec(0));
    try std.testing.expectError(error.InvalidTfq6Rate, tfq6.rateSpec(13));

    const r1 = try tfq6.rateSpec(1);
    try std.testing.expectEqual(@as(u8, 2), r1.k_sc);
    try std.testing.expectEqual(@as(u8, 0), r1.f_bits);
    try std.testing.expectEqual(@as(u8, 98), r1.bias_byte);
    try std.testing.expectEqual(@as(u8, 4), r1.w_tot);
    try std.testing.expectEqual(@as(u32, 0x3D99999A), r1.unit_u32);
    try std.testing.expectEqual(@as(u64, 256), try tfq6.tensorU32Words(128, 128, 1));

    const r2 = try tfq6.rateSpec(2);
    try std.testing.expectEqual(@as(u8, 4), r2.k_sc);
    try std.testing.expectEqual(@as(u8, 0), r2.f_bits);
    try std.testing.expectEqual(@as(u8, 98), r2.bias_byte);
    try std.testing.expectEqual(@as(u8, 8), r2.w_tot);
    try std.testing.expectEqual(@as(u32, 0x3DC28F5C), r2.unit_u32);
    try std.testing.expectEqual(@as(u64, 512), try tfq6.tensorU32Words(128, 128, 2));

    for (1..13) |r_usize| {
        const r: u32 = @intCast(r_usize);
        try std.testing.expect(tfq6.validRateX2(r));
        const spec = try tfq6.rateSpec(r);
        for (0..32) |lane_usize| {
            const d = makeLaneDescRef(r, @intCast(lane_usize));
            try std.testing.expectEqual(@as(u32, spec.w_tot), d.tw);
            try std.testing.expect(d.widx_lo < d.tw);
            try std.testing.expect(d.widx_hi <= d.tw);
            try std.testing.expect(d.off < 32);
        }
    }

    var prng = std.Random.DefaultPrng.init(0x51A8F001);
    const rng = prng.random();
    for ([_]u32{ 1, 2 }) |r| {
        var words: [8]u32 = @splat(0);
        const w_tot: usize = (try tfq6.rateSpec(r)).w_tot;
        for (0..w_tot) |i| words[i] = rng.int(u32);
        var tile_i8: [256]i8 = undefined;
        try tfq6.decodeTileI8(words[0..w_tot], r, &tile_i8, null);
        var direct: i64 = 0;
        var nb_dot: i64 = 0;
        var sum_x: i64 = 0;
        for (tile_i8) |w| {
            const wi: i32 = w;
            try std.testing.expect(wi >= -30 and wi <= 30);
            const s4: i64 = wi + 30;
            const xv: i64 = rng.int(i8);
            direct += @as(i64, wi) * xv;
            nb_dot += s4 * xv;
            sum_x += xv;
        }
        try std.testing.expectEqual(direct, nb_dot - 30 * sum_x);
    }
}

test "CUDA TFQ v6: SMEM dedup aliasing fits 10,256 B (4 CTAs/SM) without gate/up overlap" {
    try std.testing.expectEqual(@as(usize, 10256), launch.smem_gu_dedup_bytes);
    try std.testing.expectEqual(@as(usize, 8208), launch.smem_down_dedup_bytes);
    try std.testing.expect(launch.smem_gu_dedup_bytes * 4 <= 48 * 1024);
    // Pass 0 writes s_yg at [2048..2560); Pass 1 uses s_w[2][1024] at [0..2048) then writes s_yu at [0..512).
    const sw_u32: usize = 2 * 1024;
    const sy_u32: usize = 4 * 128;
    try std.testing.expectEqual(sw_u32, launch.smem_gu_dedup_yg_u32_off);
    try std.testing.expect(launch.smem_gu_dedup_yg_u32_off + sy_u32 == launch.smem_gu_dedup_u32);
    try std.testing.expect(sy_u32 <= sw_u32);
    // Multi-bc staging buffers fit within each 1024-word bank for r2=1 (4*256), r2=2 (2*512), r2=3..4 (1*1024).
    for ([_]struct { r2: u32, bpc: u32 }{ .{ .r2 = 1, .bpc = 4 }, .{ .r2 = 2, .bpc = 2 }, .{ .r2 = 3, .bpc = 1 }, .{ .r2 = 4, .bpc = 1 } }) |c| {
        const tw: u32 = (try tfq6.rateSpec(c.r2)).w_tot;
        try std.testing.expect(c.bpc * (tw << 6) <= 1024);
    }
}

test "CUDA TFQ v6: MoE dispatch planner selects solo, dedup, prefill A8 MMA, and fallbacks" {
    const l: moe.MoeLayer = .{
        .words = 0x1000,
        .scales = 0x2000,
        .su_sv = 0x3000,
        .metas = 0x4000,
        .dims = 5120,
        .inter = 2048,
        .experts = 256,
        .has_gate = true,
        .prefers_a8 = true,
    };
    const big_ws: usize = 256 << 20;

    const p1 = launch.planMoeDispatch(l, 1, 6, big_ws, true, true);
    try std.testing.expectEqual(launch.MoeDispatchKind.smem_solo, p1.kind);
    try std.testing.expectEqual(@as(u32, 1), p1.tile_bm);
    try std.testing.expectEqual(@as(u32, 10), p1.prep_grid_x);
    try std.testing.expectEqual(@as(u32, 16), p1.gu_grid_x);
    try std.testing.expectEqual(@as(u32, 40), p1.down_grid_x);

    const p4 = launch.planMoeDispatch(l, 4, 6, big_ws, true, true);
    try std.testing.expectEqual(launch.MoeDispatchKind.smem_dedup, p4.kind);
    try std.testing.expectEqual(@as(u32, 4), p4.tile_bm);

    // Experts to 1,024 wide run a slot a block to eight rows, like one row, and share from nine.
    var narrow = l;
    narrow.inter = 1024;
    for ([_]usize{ 2, 8, 9 }, [_]launch.MoeDispatchKind{ .smem_solo, .smem_solo, .smem_dedup }) |rows, kind| {
        try std.testing.expectEqual(kind, launch.planMoeDispatch(narrow, rows, 6, big_ws, true, true).kind);
    }
    narrow.inter = 1152;
    try std.testing.expectEqual(launch.MoeDispatchKind.smem_dedup, launch.planMoeDispatch(narrow, 2, 6, big_ws, true, true).kind);

    const p16 = launch.planMoeDispatch(l, 16, 6, big_ws, true, true);
    try std.testing.expectEqual(launch.MoeDispatchKind.smem_dedup, p16.kind);

    const p32 = launch.planMoeDispatch(l, 32, 6, big_ws, true, true);
    try std.testing.expectEqual(launch.MoeDispatchKind.a8_32_pre, p32.kind);
    try std.testing.expectEqual(@as(u32, 32), p32.tile_bm);
    try std.testing.expectEqual(@as(usize, 0), p32.act_i8_bytes % 256);
    try std.testing.expectEqual(@as(usize, 0), p32.gx_i8_bytes % 256);

    // Workspace big enough for act_i8+act_sc only falls back cleanly from a8_32_pre to a8_32.
    const tight_ws = p32.act_i8_bytes + p32.act_sc_bytes;
    const p32_tight = launch.planMoeDispatch(l, 32, 6, tight_ws, true, true);
    try std.testing.expectEqual(launch.MoeDispatchKind.a8_32, p32_tight.kind);

    // Tight workspace at M=16 (786,432 B < 1,216,512 B SMEM scratch) stays on batch_a8, never batch_a16.
    const p16_tight = launch.planMoeDispatch(l, 16, 6, 786432, true, true);
    try std.testing.expectEqual(launch.MoeDispatchKind.batch_a8, p16_tight.kind);

    // BF16 intermediate workspace keeps batch_a8 so fused FP32 quantization never skips BF16 rounding.
    try std.testing.expectEqual(launch.MoeDispatchKind.batch_a8, launch.planMoeDispatch(l, 4, 6, big_ws, false, true).kind);
    try std.testing.expectEqual(launch.MoeDispatchKind.batch_a8, launch.planMoeDispatch(l, 32, 6, big_ws, false, true).kind);
    for (1..65) |take| {
        for ([_]usize{ 0, 786432, 1 << 20, big_ws }) |ws| {
            for ([_]bool{ false, true }) |fp32| {
                for ([_]bool{ false, true }) |cb| {
                    const dp = launch.planMoeDispatch(l, take, 6, ws, fp32, cb);
                    try std.testing.expect(dp.kind != .batch_a16);
                    if (!fp32) try std.testing.expect(dp.kind == .batch_a8 or dp.kind == .solo);
                }
            }
        }
    }

    // Non-A8 layer preserves A16 solo (M <= 4) and batched (M >= 5) dispatch.
    var l_a16 = l;
    l_a16.prefers_a8 = false;
    try std.testing.expectEqual(launch.MoeDispatchKind.solo, launch.planMoeDispatch(l_a16, 4, 6, big_ws, true, true).kind);
    try std.testing.expectEqual(launch.MoeDispatchKind.batch_a16, launch.planMoeDispatch(l_a16, 5, 6, big_ws, true, true).kind);
}

test "CUDA TFQ v6: A8 decode int32 reduction matches MMA bit-for-bit on witness and multi-bc vectors" {
    const unit_r3: f32 = @bitCast((try tfq6.rateSpec(3)).unit_u32);
    const parts = [4]i32{ -3810, 90, 90, 90 };
    const fsc_w: f32 = (@as(f32, @floatCast(@as(f16, 1.0))) * unit_r3) * 1.0;
    const sum_i32: i32 = parts[0] + parts[1] + parts[2] + parts[3];
    const mma_res: f32 = @mulAdd(f32, @floatFromInt(sum_i32), fsc_w, 0.0);
    var p_acc: [4]f32 = undefined;
    for (0..4) |t| p_acc[t] = @mulAdd(f32, @floatFromInt(parts[t]), fsc_w, 0.0);
    const bad_shfl: f32 = (p_acc[0] + p_acc[1]) + (p_acc[2] + p_acc[3]);
    try std.testing.expectEqual(@as(u32, 0xc3b56ccd), @as(u32, @bitCast(mma_res)));
    try std.testing.expectEqual(@as(u32, 0xc3b56ccc), @as(u32, @bitCast(bad_shfl)));

    // Exact lane-XOR int32 reduction reproduces MMA binary32 bits across all rates and multi-bc chains.
    var prng = std.Random.DefaultPrng.init(0xA8F0D3D4);
    const rng = prng.random();
    for (1..13) |r_u| {
        const spec = try tfq6.rateSpec(@intCast(r_u));
        const unit: f32 = @bitCast(spec.unit_u32);
        var acc_mma: f32 = 0.0;
        var acc_nb: f32 = 0.0;
        var acc_dp4a: f32 = 0.0;
        for (0..40) |_| {
            const rsc_f16: f16 = @floatCast(0.25 + rng.float(f32) * 1.75);
            const xsc: f32 = 0.1 + rng.float(f32) * 2.5;
            const fsc: f32 = (@as(f32, @floatCast(rsc_f16)) * unit) * xsc;
            var dot_mma: i32 = 0;
            var lane_s4: [4]i32 = @splat(0);
            var lane_sx: [4]i32 = @splat(0);
            var lane_dp: [4]i32 = @splat(0);
            for (0..128) |k| {
                const w: i32 = if (r_u <= 4) @as(i32, rng.intRangeAtMost(i8, -30, 30)) else @as(i32, rng.intRangeAtMost(i8, -125, 125));
                const x: i32 = rng.intRangeAtMost(i8, -127, 127);
                const t = (k >> 2) & 3;
                dot_mma += w * x;
                lane_dp[t] += w * x;
                if (r_u <= 4) {
                    lane_s4[t] += (w + 30) * x;
                    lane_sx[t] += x;
                }
            }
            var red_dp: i32 = (lane_dp[0] + lane_dp[1]) + (lane_dp[2] + lane_dp[3]);
            acc_mma = @mulAdd(f32, @floatFromInt(dot_mma), fsc, acc_mma);
            acc_dp4a = @mulAdd(f32, @floatFromInt(red_dp), fsc, acc_dp4a);
            if (r_u <= 4) {
                var d: [4]i32 = undefined;
                for (0..4) |t| d[t] = lane_s4[t] - 30 * lane_sx[t];
                red_dp = (d[0] + d[1]) + (d[2] + d[3]);
                acc_nb = @mulAdd(f32, @floatFromInt(red_dp), fsc, acc_nb);
            } else {
                acc_nb = acc_dp4a;
            }
        }
        try std.testing.expectEqual(@as(u32, @bitCast(acc_mma)), @as(u32, @bitCast(acc_dp4a)));
        try std.testing.expectEqual(@as(u32, @bitCast(acc_mma)), @as(u32, @bitCast(acc_nb)));
    }
}

fn buildSingleExpertShard(alloc: std.mem.Allocator) ![]u8 {
    const wc: usize = @intCast(try tfq6.tensorU32Words(128, 128, 2));
    var metas: [3]tfq6.Tfp6TensorMeta = undefined;
    const names = [3][]const u8{ "e000.gate", "e000.up", "e000.down" };
    const total_w: usize = 3 * wc;
    const words = try alloc.alloc(u32, total_w);
    defer alloc.free(words);
    @memset(words, 0x12345678);
    const scales = try alloc.alloc(u16, 3);
    defer alloc.free(scales);
    @memset(scales, @bitCast(@as(f16, 1.0)));
    const susv = try alloc.alloc(u16, 128);
    defer alloc.free(susv);
    @memset(susv, @bitCast(@as(f16, 1.0)));
    for (0..3) |i| {
        var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
        @memcpy(m.name[0..names[i].len], names[i]);
        m.r = 128;
        m.c = 128;
        m.orig_r = 128;
        m.orig_c = 128;
        m.rate_x2 = 2;
        m.flags = tfq6.flag_has_su | tfq6.flag_has_sv | tfq6.flag_a8_hadamard;
        m.sc_off = @intCast(i);
        m.su_off = 0;
        m.sv_off = 0;
        m.word_off = @intCast(i * wc);
        m.word_count = @intCast(wc);
        m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words[i * wc ..][0..wc]));
        metas[i] = m;
    }
    const off_meta: u64 = 64;
    const off_scales: u64 = tfq6.alignUp16k(off_meta + 3 * 128);
    const off_su_sv: u64 = tfq6.alignUp16k(off_scales + 3 * 2);
    const off_weights: u64 = tfq6.alignUp16k(off_su_sv + 128 * 2);
    const size: usize = @intCast(tfq6.alignUp16k(off_weights + @as(u64, total_w) * 4));
    const buf = try alloc.alloc(u8, size);
    @memset(buf, 0);
    const hdr: tfq6.Tfp6Header = .{
        .magic = tfq6.magic_tfp6,
        .version = tfq6.format_version,
        .num_tensors = 3,
        .flags = tfq6.flag_a8_hadamard,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = 3,
        .total_weight_words = total_w,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[@intCast(off_meta)..][0 .. 3 * 128], std.mem.sliceAsBytes(&metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. 3 * 2], std.mem.sliceAsBytes(scales));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. 128 * 2], std.mem.sliceAsBytes(susv));
    @memcpy(buf[@intCast(off_weights)..][0 .. total_w * 4], std.mem.sliceAsBytes(words));
    return buf;
}

test "CUDA TFQ v6: uploadMoeBytesFullFast runs full shard validation before any CUDA call" {
    const a = std.testing.allocator;
    const good = try buildSingleExpertShard(a);
    defer a.free(good);
    _ = try tfq6.validateTfp6Shard(good);

    var pin_buf: [64]u8 align(16) = @splat(0);
    const h = std.mem.bytesToValue(tfq6.Tfp6Header, good[0..64]);

    // Corrupted weight checksum is refused before any device allocation.
    const bad_ck = try a.dupe(u8, good);
    defer a.free(bad_ck);
    bad_ck[@intCast(h.off_weights)] ^= 0xFF;
    try std.testing.expectError(error.Tfq6ChecksumMismatch, moe.uploadMoeBytesFullFast(a, undefined, &pin_buf, "test.tfp6", bad_ck, 1, 128, 128));

    // Out-of-bounds per-tensor word_off is refused.
    const bad_wo = try a.dupe(u8, good);
    defer a.free(bad_wo);
    var m_wo = std.mem.bytesToValue(tfq6.Tfp6TensorMeta, bad_wo[@intCast(h.off_meta)..][0..128]);
    m_wo.word_off = h.total_weight_words;
    @memcpy(bad_wo[@intCast(h.off_meta)..][0..128], std.mem.asBytes(&m_wo));
    try std.testing.expectError(error.InvalidTfq6Shard, moe.uploadMoeBytesFullFast(a, undefined, &pin_buf, "test.tfp6", bad_wo, 1, 128, 128));

    // Unaligned S_u offset is refused.
    const bad_su = try a.dupe(u8, good);
    defer a.free(bad_su);
    var m_su = std.mem.bytesToValue(tfq6.Tfp6TensorMeta, bad_su[@intCast(h.off_meta)..][0..128]);
    m_su.su_off = 1;
    @memcpy(bad_su[@intCast(h.off_meta)..][0..128], std.mem.asBytes(&m_su));
    try std.testing.expectError(error.InvalidTfq6Shard, moe.uploadMoeBytesFullFast(a, undefined, &pin_buf, "test.tfp6", bad_su, 1, 128, 128));

    // Non-finite scale value (+inf f16 = 0x7C00) is refused.
    const bad_sc = try a.dupe(u8, good);
    defer a.free(bad_sc);
    const inf_half: u16 = 0x7C00;
    @memcpy(bad_sc[@intCast(h.off_scales)..][0..2], std.mem.asBytes(&inf_half));
    try std.testing.expectError(error.InvalidTfq6Shard, moe.uploadMoeBytesFullFast(a, undefined, &pin_buf, "test.tfp6", bad_sc, 1, 128, 128));

    // Header section overflow is refused with Tfq6Overflow.
    const bad_ov = try a.dupe(u8, good);
    defer a.free(bad_ov);
    var h_ov = h;
    h_ov.total_weight_words = std.math.maxInt(u64);
    @memcpy(bad_ov[0..64], std.mem.asBytes(&h_ov));
    try std.testing.expectError(error.Tfq6Overflow, moe.uploadMoeBytesFullFast(a, undefined, &pin_buf, "test.tfp6", bad_ov, 1, 128, 128));
}

test "CUDA TFQ v6: MoE down_a8_64 prefill tile fits 48 KiB SMEM and activates at 3072+ rows" {
    try std.testing.expectEqual(@as(usize, 27136), moe_plan.smem_pre64_stage_bytes);
    try std.testing.expectEqual(@as(usize, 32768), moe_plan.smem_pre64_y_bytes);
    try std.testing.expectEqual(@as(usize, 33024), moe_plan.smem_down_a8_64_bytes);
    try std.testing.expect(moe_plan.smem_down_a8_64_bytes <= 49152);

    const layer: moe.MoeLayer = .{
        .words = 0x1000,
        .scales = 0x2000,
        .su_sv = 0x3000,
        .metas = 0x4000,
        .dims = 5120,
        .inter = 2048,
        .experts = 256,
        .has_gate = true,
        .prefers_a8 = true,
    };
    const big_ws: usize = 512 * 1024 * 1024;
    const p2048 = moe_plan.planMoeDispatch(layer, 2048, 8, big_ws, true, true);
    try std.testing.expectEqual(moe_plan.MoeDispatchKind.a8_32_pre, p2048.kind);
    try std.testing.expectEqual(@as(u32, 32), p2048.tile_bm);
    try std.testing.expectEqual(@as(u32, 32), p2048.down_tile_bm);

    const p3072 = moe_plan.planMoeDispatch(layer, 3072, 8, big_ws, true, true);
    try std.testing.expectEqual(moe_plan.MoeDispatchKind.a8_32_pre, p3072.kind);
    try std.testing.expectEqual(@as(u32, 32), p3072.tile_bm);
    try std.testing.expectEqual(@as(u32, 64), p3072.down_tile_bm);

    const p3840 = moe_plan.planMoeDispatch(layer, 3840, 8, big_ws, true, true);
    try std.testing.expectEqual(@as(u32, 64), p3840.down_tile_bm);

    const mt32 = try moe.maxTiles(3840, 8, 256, 32);
    const mt64 = try moe.maxTiles(3840, 8, 256, 64);
    try std.testing.expect(mt64 < mt32);
}

test "CUDA TFQ v6: aheadBytes is the room the launch lays out, and one byte less is refused" {
    // 512 rows of 8 picks, a model 6,144 wide, experts cut to 1,024: int8 codes, and a 4-byte scale per 128 of them.
    const room = moe_plan.aheadBytes(4096, 1024, 6144);
    try std.testing.expectEqual(@as(usize, 2 * (4096 * 6144 + 4096 * 48 * 4) + 4096 * 1024 + 4096 * 8 * 4), room);
    const l: moe.MoeLayer = .{ .words = 0x1000, .scales = 0x2000, .su_sv = 0x3000, .metas = 0x4000, .dims = 6144, .inter = 1024, .experts = 256, .has_gate = true, .prefers_a8 = true };
    const p = moe_plan.planMoeDispatch(l, 512, 8, room, true, true);
    try std.testing.expectEqual(moe_plan.MoeDispatchKind.a8_32_pre, p.kind);
    try std.testing.expectEqual(room, 2 * (p.gx_i8_bytes + p.gx_sc_bytes) + p.act_i8_bytes + p.act_sc_bytes);
    try std.testing.expectEqual(moe_plan.MoeDispatchKind.a8_32, moe_plan.planMoeDispatch(l, 512, 8, room - 1, true, true).kind);
}
