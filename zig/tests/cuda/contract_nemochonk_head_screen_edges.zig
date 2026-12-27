// Edge-case exactness proofs: min_p FMA lo boundary, real 1e-23 FP64 xnorm, and K=3072 deep-subnormal 2^-133.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const main_c = @import("contract_nemochonk_head_screen.zig");

const blk_rows: u32 = 32;
const cap_blocks: u32 = 512;
const fallback_parts: u32 = 1024;
const bf16 = main_c.bf16;
const bf16ToF32 = main_c.bf16ToF32;
const exactDotRow = main_c.exactDotRow;
const launch1d = main_c.launch1d;

fn checkDeepSubnormal3072(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, hs: anytype) !void {
    const K: u32 = 3072;
    const V: u32 = 64;
    const lo_n: u32 = 32;
    const hi_n: u32 = V - lo_n;
    const nb: u32 = (V + blk_rows - 1) / blk_rows;
    const groups: u32 = K / 64;

    const x_h = try a.alloc(u16, K);
    defer a.free(x_h);
    const w_h = try a.alloc(u16, @as(usize, V) * K);
    defer a.free(w_h);
    @memset(w_h, 0);
    // Deep-subnormal BF16 row |x_i| = 2^-133: row 5 all 1.5*2^-17 beats row 45 (2^-16 in 43/48 groups).
    const x_sub: u16 = 0x0001;
    const w_r5 = bf16(@as(f32, std.math.ldexp(@as(f32, 1.5), -17)));
    const w_r45 = bf16(@as(f32, std.math.ldexp(@as(f32, 1.0), -16)));
    for (0..K) |j| {
        x_h[j] = x_sub;
        w_h[5 * K + j] = w_r5;
        if ((j / 64) < 43) w_h[45 * K + j] = w_r45;
    }
    const want5 = exactDotRow(x_h, w_h[5 * K ..][0..K], K);
    const want45 = exactDotRow(x_h, w_h[45 * K ..][0..K], K);
    try check.expect(want5 > want45, "deep-subnormal setup requires row 5 > row 45", .{});

    var d_x = try cuda.DeviceBuffer.alloc(gpu.d, K * 2);
    defer d_x.free();
    var d_wlo = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, lo_n) * K * 2);
    defer d_wlo.free();
    var d_whi = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, hi_n) * K * 2);
    defer d_whi.free();
    try d_x.upload(0, std.mem.sliceAsBytes(x_h));
    try d_wlo.upload(0, std.mem.sliceAsBytes(w_h[0 .. @as(usize, lo_n) * K]));
    try d_whi.upload(0, std.mem.sliceAsBytes(w_h[@as(usize, lo_n) * K ..]));

    var d_q4 = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, V) * (K / 2));
    defer d_q4.free();
    var d_sb = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, V) * groups * 4);
    defer d_sb.free();
    var d_en = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, V) * 4);
    defer d_en.free();
    var d_sc = try cuda.DeviceBuffer.alloc(gpu.d, 65536);
    defer d_sc.free();

    const off_xn: usize = 0;
    const off_bp: usize = 256;
    const off_bs: usize = 512;
    const off_bu: usize = 768;
    const off_sv: usize = 1024;
    const off_lo: usize = 1792;
    const off_rfb: usize = 2048;
    const off_fba: usize = 2304;
    const off_uni: usize = 2560;
    const off_um: usize = 2816;
    const off_uc: usize = 3072;
    const off_bu64: usize = 3328;
    const off_out_id: usize = 4864;
    const off_out_v: usize = 5120;
    const off_parts: usize = 8192;

    try launch1d(hs.f_pack, s, (lo_n + 3) / 4, 128, .{ d_wlo.ptr, lo_n, K, @as(u32, 0), @as(f32, 1.0), d_q4.ptr, d_sb.ptr, d_en.ptr });
    try launch1d(hs.f_pack, s, (hi_n + 3) / 4, 128, .{ d_whi.ptr, hi_n, K, lo_n, @as(f32, 1.0), d_q4.ptr, d_sb.ptr, d_en.ptr });
    try launch1d(hs.f_xnorm, s, 1, 256, .{ d_x.ptr, K, K, @as(u32, 1), d_sc.ptr + off_xn, d_sc.ptr + off_rfb, d_sc.ptr + off_fba, d_sc.ptr + off_uc, d_sc.ptr + off_bu64, @as(u64, 0) });
    try launch1d(hs.f_scan_r1, s, nb, 128, .{ d_x.ptr, d_q4.ptr, d_sb.ptr, d_en.ptr, d_sc.ptr + off_xn, V, K, d_sc.ptr + off_bp, d_sc.ptr + off_bs, d_sc.ptr + off_bu });
    try launch1d(hs.f_seed, s, 1, 256, .{ d_x.ptr, d_wlo.ptr, lo_n, d_whi.ptr, d_sc.ptr + off_bp, d_sc.ptr + off_bs, nb, K, K, @as(u32, 1), d_sc.ptr + off_sv, d_sc.ptr + off_bu64, d_sc.ptr + off_rfb, d_sc.ptr + off_fba });
    try launch1d(hs.f_filter, s, 1, 1024, .{ d_sc.ptr + off_bu, d_sc.ptr + off_sv, @as(u64, 0), @as(u64, 0), nb, @as(u32, 1), cap_blocks, @as(f32, 24.0), d_sc.ptr + off_rfb, d_sc.ptr + off_fba, d_sc.ptr + off_lo, d_sc.ptr + off_uni, d_sc.ptr + off_um, d_sc.ptr + off_uc });
    try launch1d(hs.f_rescore, s, nb, 128, .{ d_x.ptr, d_wlo.ptr, lo_n, d_whi.ptr, d_sc.ptr + off_uni, d_sc.ptr + off_um, d_sc.ptr + off_uc, @as(u64, 0), d_sc.ptr + off_lo, V, K, K, @as(u32, 0), @as(u32, 0), d_sc.ptr + off_bu64, @as(u64, 0), @as(u64, 0), @as(u64, 0), d_sc.ptr + off_rfb, d_sc.ptr + off_fba });
    try launch1d(hs.f_fallback, s, fallback_parts, 128, .{ d_x.ptr, d_wlo.ptr, lo_n, d_whi.ptr, d_sc.ptr + off_fba, d_sc.ptr + off_rfb, V, K, K, @as(u32, 1), d_sc.ptr + off_parts });
    try launch1d(hs.f_finalize, s, 1, 256, .{ d_sc.ptr + off_bu64, d_sc.ptr + off_rfb, d_sc.ptr + off_parts, fallback_parts, @as(u32, 1), d_sc.ptr + off_out_id, d_sc.ptr + off_out_v });
    try s.synchronize();
    var got_id: u32 = 0xFFFFFFFF;
    var got_v: f32 = 0.0;
    try d_sc.download(off_out_id, std.mem.asBytes(&got_id));
    try d_sc.download(off_out_v, std.mem.asBytes(&got_v));
    try check.expect(got_id == 5 and @as(u32, @bitCast(got_v)) == @as(u32, @bitCast(want5)), "deep-subnormal K=3072 2^-133: got=({d},0x{x}) want=(5,0x{x})", .{ got_id, @as(u32, @bitCast(got_v)), @as(u32, @bitCast(want5)) });
    var got_fba: u32 = 0;
    var got_rfb: u32 = 0;
    try d_sc.download(off_fba, std.mem.asBytes(&got_fba));
    try d_sc.download(off_rfb, std.mem.asBytes(&got_rfb));
    try check.expect(got_fba == 1 and got_rfb == 1, "deep-subnormal K=3072 must trigger xn < 2^-105 fallback: fba={d} rfb0={d}", .{ got_fba, got_rfb });
    // Pin the 4*K*2^-149 additive slack in f_scan_r1 directly with true ||x||_2 = sqrt(3072)*2^-133.
    const true_xn: f32 = 0x1.bb67bp-128;
    try d_sc.upload(off_xn, std.mem.asBytes(&true_xn));
    try launch1d(hs.f_scan_r1, s, nb, 128, .{ d_x.ptr, d_q4.ptr, d_sb.ptr, d_en.ptr, d_sc.ptr + off_xn, V, K, d_sc.ptr + off_bp, d_sc.ptr + off_bs, d_sc.ptr + off_bu });
    try s.synchronize();
    var bu0: f32 = -std.math.inf(f32);
    try d_sc.download(off_bu, std.mem.asBytes(&bu0));
    try check.expect(bu0 >= want5, "deep-subnormal K=3072 slack bound failed: bu0={e} < want5={e}", .{ bu0, want5 });
}

pub fn checkEdgeCases(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, hs: anytype) !void {
    const K: u32 = 256;
    const V: u32 = 64;
    const lo_n: u32 = 32;
    const hi_n: u32 = V - lo_n;
    const nb: u32 = (V + blk_rows - 1) / blk_rows;
    const groups: u32 = K / 64;
    const sc: u32 = 64;

    // 1. Min-p cutoff exact lo boundary: pick (sv, it, ml) where FMA contraction > two-rounding lo by 1 ULP.
    const it: f32 = 1.0 / 0.7;
    const ml: f32 = @log(@as(f32, 0.05));
    var sv: f32 = 0.0;
    var lo_two: f32 = 0.0;
    var vb: f32 = 0.0;
    var seed_w: [3]u16 = .{ 0, 0, 0 };
    var bnd_w: [3]u16 = .{ 0, 0, 0 };
    var found = false;
    var cand_i: u32 = 128;
    while (cand_i < 4096 and !found) : (cand_i += 1) {
        const w0 = bf16(@as(f32, @floatFromInt(cand_i)) / 64.0);
        const s_val = bf16ToF32(w0) * 4.0;
        const ms = s_val * it;
        const lo2 = @max(ms + ml, ms - 24.0);
        const lo_fma = @max(@mulAdd(f32, s_val, it, ml), ms - 24.0);
        if (lo_fma > lo2) {
            const base_v = lo2 / it;
            const u_bits: u32 = @bitCast(base_v);
            var step_i: i32 = -4;
            while (step_i <= 4) : (step_i += 1) {
                const v2: f32 = @bitCast(@as(u32, @intCast(@as(i64, u_bits) + step_i)));
                const t0 = bf16(v2);
                const r1 = v2 - bf16ToF32(t0);
                const t1 = bf16(r1);
                const r2 = r1 - bf16ToF32(t1);
                const t2 = bf16(r2);
                const exact_v = (bf16ToF32(t0) + bf16ToF32(t1)) + bf16ToF32(t2);
                if (exact_v * it >= lo2 and exact_v * it < lo_fma) {
                    sv = s_val;
                    lo_two = lo2;
                    vb = exact_v;
                    seed_w = .{ w0, w0, bf16(bf16ToF32(w0) * 2.0) };
                    bnd_w = .{ t0, t1, t2 };
                    found = true;
                    break;
                }
            }
        }
    }
    try check.expect(found, "min_p boundary search must find an FMA-sensitive BF16 pair", .{});

    const x_h = try a.alloc(u16, K);
    defer a.free(x_h);
    const w_h = try a.alloc(u16, @as(usize, V) * K);
    defer a.free(w_h);
    @memset(x_h, 0);
    @memset(w_h, 0);
    for (0..3) |j| {
        x_h[j] = bf16(1.0);
        w_h[5 * K + j] = seed_w[j];
        w_h[37 * K + j] = bnd_w[j];
    }

    var d_x = try cuda.DeviceBuffer.alloc(gpu.d, K * 2);
    defer d_x.free();
    var d_wlo = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, lo_n) * K * 2);
    defer d_wlo.free();
    var d_whi = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, hi_n) * K * 2);
    defer d_whi.free();
    try d_x.upload(0, std.mem.sliceAsBytes(x_h));
    try d_wlo.upload(0, std.mem.sliceAsBytes(w_h[0 .. @as(usize, lo_n) * K]));
    try d_whi.upload(0, std.mem.sliceAsBytes(w_h[@as(usize, lo_n) * K ..]));

    var d_q4 = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, V) * (K / 2));
    defer d_q4.free();
    var d_sb = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, V) * groups * 4);
    defer d_sb.free();
    var d_en = try cuda.DeviceBuffer.alloc(gpu.d, @as(usize, V) * 4);
    defer d_en.free();
    var d_sc = try cuda.DeviceBuffer.alloc(gpu.d, 65536);
    defer d_sc.free();

    const off_xn: usize = 0;
    const off_bp: usize = 256;
    const off_bs: usize = 512;
    const off_bu: usize = 768;
    const off_sv: usize = 1024;
    const off_it: usize = 1280;
    const off_ml: usize = 1536;
    const off_lo: usize = 1792;
    const off_rfb: usize = 2048;
    const off_fba: usize = 2304;
    const off_uni: usize = 2560;
    const off_um: usize = 2816;
    const off_uc: usize = 3072;
    const off_bu64: usize = 3328;
    const off_sids: usize = 3584;
    const off_svals: usize = 4096;
    const off_scnt: usize = 4608;
    const off_out_id: usize = 4864;
    const off_out_v: usize = 5120;
    const off_parts: usize = 8192;

    try launch1d(hs.f_pack, s, (lo_n + 3) / 4, 128, .{ d_wlo.ptr, lo_n, K, @as(u32, 0), @as(f32, 1.0), d_q4.ptr, d_sb.ptr, d_en.ptr });
    try launch1d(hs.f_pack, s, (hi_n + 3) / 4, 128, .{ d_whi.ptr, hi_n, K, lo_n, @as(f32, 1.0), d_q4.ptr, d_sb.ptr, d_en.ptr });
    try d_sc.upload(off_it, std.mem.asBytes(&it));
    try d_sc.upload(off_ml, std.mem.asBytes(&ml));
    try launch1d(hs.f_xnorm, s, 1, 256, .{ d_x.ptr, K, K, @as(u32, 1), d_sc.ptr + off_xn, d_sc.ptr + off_rfb, d_sc.ptr + off_fba, d_sc.ptr + off_uc, d_sc.ptr + off_bu64, d_sc.ptr + off_scnt });
    try launch1d(hs.f_scan_r1, s, nb, 128, .{ d_x.ptr, d_q4.ptr, d_sb.ptr, d_en.ptr, d_sc.ptr + off_xn, V, K, d_sc.ptr + off_bp, d_sc.ptr + off_bs, d_sc.ptr + off_bu });
    try launch1d(hs.f_seed, s, 1, 256, .{ d_x.ptr, d_wlo.ptr, lo_n, d_whi.ptr, d_sc.ptr + off_bp, d_sc.ptr + off_bs, nb, K, K, @as(u32, 1), d_sc.ptr + off_sv, d_sc.ptr + off_bu64, d_sc.ptr + off_rfb, d_sc.ptr + off_fba });
    try launch1d(hs.f_filter, s, 1, 1024, .{ d_sc.ptr + off_bu, d_sc.ptr + off_sv, d_sc.ptr + off_it, d_sc.ptr + off_ml, nb, @as(u32, 1), cap_blocks, @as(f32, 24.0), d_sc.ptr + off_rfb, d_sc.ptr + off_fba, d_sc.ptr + off_lo, d_sc.ptr + off_uni, d_sc.ptr + off_um, d_sc.ptr + off_uc });
    try launch1d(hs.f_rescore, s, nb, 128, .{ d_x.ptr, d_wlo.ptr, lo_n, d_whi.ptr, d_sc.ptr + off_uni, d_sc.ptr + off_um, d_sc.ptr + off_uc, d_sc.ptr + off_it, d_sc.ptr + off_lo, V, K, K, @as(u32, 1), sc, d_sc.ptr + off_bu64, d_sc.ptr + off_sids, d_sc.ptr + off_svals, d_sc.ptr + off_scnt, d_sc.ptr + off_rfb, d_sc.ptr + off_fba });
    try s.synchronize();

    var got_lo: f32 = 0.0;
    var got_cnt: u32 = 0;
    var got_fb: u32 = 1;
    try d_sc.download(off_lo, std.mem.asBytes(&got_lo));
    try d_sc.download(off_scnt, std.mem.asBytes(&got_cnt));
    try d_sc.download(off_fba, std.mem.asBytes(&got_fb));
    try check.expect(got_fb == 0 and @as(u32, @bitCast(got_lo)) == @as(u32, @bitCast(lo_two)), "min_p lo mismatch: got=0x{x} want=0x{x}", .{ @as(u32, @bitCast(got_lo)), @as(u32, @bitCast(lo_two)) });
    try check.expect(got_cnt > 0 and got_cnt <= sc, "min_p survivor count out of range: {d}", .{got_cnt});
    var ids: [64]u32 = undefined;
    var vals: [64]f32 = undefined;
    try d_sc.download(off_sids, std.mem.sliceAsBytes(ids[0..got_cnt]));
    try d_sc.download(off_svals, std.mem.sliceAsBytes(vals[0..got_cnt]));
    var saw_bnd = false;
    for (ids[0..got_cnt], vals[0..got_cnt]) |id, v| {
        if (id == 37 and @as(u32, @bitCast(v)) == @as(u32, @bitCast(vb))) saw_bnd = true;
    }
    try check.expect(saw_bnd, "min_p boundary token 37 at exact lo dropped (FMA contraction bug)", .{});

    // 2. Real tiny-norm FP64 xnorm test: |x_i|=1e-23 (FP32 x^2==0) vs FP16-range weights (finite err_norm, screened).
    const tiny_x = bf16(1.0e-23);
    const w_hi_out = bf16(15.0);
    const w_r5 = bf16(0.45);
    const w_r45 = bf16(0.25);
    @memset(w_h, 0);
    for (0..K) |j| {
        x_h[j] = if ((j & 63) == 0) 0 else tiny_x;
        w_h[5 * K + j] = if ((j & 63) == 0) w_hi_out else w_r5;
        w_h[45 * K + j] = if ((j & 63) == 0) 0 else w_r45;
    }
    const want5 = exactDotRow(x_h, w_h[5 * K ..][0..K], K);
    try d_x.upload(0, std.mem.sliceAsBytes(x_h));
    try d_wlo.upload(0, std.mem.sliceAsBytes(w_h[0 .. @as(usize, lo_n) * K]));
    try d_whi.upload(0, std.mem.sliceAsBytes(w_h[@as(usize, lo_n) * K ..]));
    try launch1d(hs.f_pack, s, (lo_n + 3) / 4, 128, .{ d_wlo.ptr, lo_n, K, @as(u32, 0), @as(f32, 1.0), d_q4.ptr, d_sb.ptr, d_en.ptr });
    try launch1d(hs.f_pack, s, (hi_n + 3) / 4, 128, .{ d_whi.ptr, hi_n, K, lo_n, @as(f32, 1.0), d_q4.ptr, d_sb.ptr, d_en.ptr });
    try launch1d(hs.f_xnorm, s, 1, 256, .{ d_x.ptr, K, K, @as(u32, 1), d_sc.ptr + off_xn, d_sc.ptr + off_rfb, d_sc.ptr + off_fba, d_sc.ptr + off_uc, d_sc.ptr + off_bu64, @as(u64, 0) });
    try launch1d(hs.f_scan_r1, s, nb, 128, .{ d_x.ptr, d_q4.ptr, d_sb.ptr, d_en.ptr, d_sc.ptr + off_xn, V, K, d_sc.ptr + off_bp, d_sc.ptr + off_bs, d_sc.ptr + off_bu });
    try launch1d(hs.f_seed, s, 1, 256, .{ d_x.ptr, d_wlo.ptr, lo_n, d_whi.ptr, d_sc.ptr + off_bp, d_sc.ptr + off_bs, nb, K, K, @as(u32, 1), d_sc.ptr + off_sv, d_sc.ptr + off_bu64, d_sc.ptr + off_rfb, d_sc.ptr + off_fba });
    try launch1d(hs.f_filter, s, 1, 1024, .{ d_sc.ptr + off_bu, d_sc.ptr + off_sv, @as(u64, 0), @as(u64, 0), nb, @as(u32, 1), cap_blocks, @as(f32, 24.0), d_sc.ptr + off_rfb, d_sc.ptr + off_fba, d_sc.ptr + off_lo, d_sc.ptr + off_uni, d_sc.ptr + off_um, d_sc.ptr + off_uc });
    try launch1d(hs.f_rescore, s, nb, 128, .{ d_x.ptr, d_wlo.ptr, lo_n, d_whi.ptr, d_sc.ptr + off_uni, d_sc.ptr + off_um, d_sc.ptr + off_uc, @as(u64, 0), d_sc.ptr + off_lo, V, K, K, @as(u32, 0), @as(u32, 0), d_sc.ptr + off_bu64, @as(u64, 0), @as(u64, 0), @as(u64, 0), d_sc.ptr + off_rfb, d_sc.ptr + off_fba });
    try launch1d(hs.f_finalize, s, 1, 256, .{ d_sc.ptr + off_bu64, d_sc.ptr + off_rfb, d_sc.ptr + off_parts, @as(u32, 1), @as(u32, 1), d_sc.ptr + off_out_id, d_sc.ptr + off_out_v });
    try s.synchronize();
    var en5: f32 = std.math.inf(f32);
    var en45: f32 = std.math.inf(f32);
    var got_xn: f32 = 0.0;
    var tiny_fb: u32 = 1;
    var got_id: u32 = 0xFFFFFFFF;
    var got_v: f32 = 0.0;
    try d_en.download(5 * 4, std.mem.asBytes(&en5));
    try d_en.download(45 * 4, std.mem.asBytes(&en45));
    try d_sc.download(off_xn, std.mem.asBytes(&got_xn));
    try d_sc.download(off_fba, std.mem.asBytes(&tiny_fb));
    try d_sc.download(off_out_id, std.mem.asBytes(&got_id));
    try d_sc.download(off_out_v, std.mem.asBytes(&got_v));
    try check.expect(std.math.isFinite(en5) and std.math.isFinite(en45), "tiny-norm test must keep err_norm finite: en5={d} en45={d}", .{ en5, en45 });
    try check.expect(tiny_fb == 0 and got_xn > 0.0, "tiny-norm 1e-23 must run screened with xn > 0: fb={d} xn={e}", .{ tiny_fb, got_xn });
    try check.expect(got_id == 5 and @as(u32, @bitCast(got_v)) == @as(u32, @bitCast(want5)), "tiny-norm 1e-23: got=({d},0x{x}) want=(5,0x{x})", .{ got_id, @as(u32, @bitCast(got_v)), @as(u32, @bitCast(want5)) });

    // 3. Deep-subnormal K=3072 |x_i|=2^-133 adversarial certificate proof.
    try checkDeepSubnormal3072(gpu, s, a, hs);
    std.debug.print("PASS edges cuda nemochonk_head_screen: min_p lo (0x{x}, bnd=37 kept), screened 1e-23 FP64 xnorm (en5={d:.2}, xn={e:.2}, id=5), deep-subnormal K=3072 2^-133 (id=5, fba=1, slack ok)\n", .{ @as(u32, @bitCast(lo_two)), en5, got_xn });
}
