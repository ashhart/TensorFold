//! Helper math and standalone micro-benchmark routines for Qwen-Image-2.1 DiT on CUDA.
const std = @import("std");
const cfg = @import("config.zig");
const ks = @import("cuda_kernels.zig");
const fp4 = @import("cuda_nvfp4.zig");

const H = cfg.hidden;
const F = cfg.mlp_width;
const D = cfg.head_dim;
const heads = cfg.heads;
const half = D / 2;

pub fn seconds() f64 {
    const c = @import("sys").c;
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    const rounded = u +% 0x7FFF +% lsb;
    return @truncate(rounded >> 16);
}

pub fn makeTimestepEmb(t: f32, out_bf16: *[cfg.time_dim]u16) void {
    const tf: f32 = 1000.0 * t;
    const h: usize = cfg.time_dim / 2;
    const log_mp = @log(@as(f64, 10000.0));
    for (0..h) |i| {
        const freq = @exp(-log_mp * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(h)));
        const arg: f32 = tf * @as(f32, @floatCast(freq));
        out_bf16[i] = f32ToBf16(@cos(arg));
        out_bf16[i + h] = f32ToBf16(@sin(arg));
    }
}

pub fn fillRopeTable(pos_t: []const f32, pos_h: []const f32, pos_w: []const f32, cos_out: []f32, sin_out: []f32) void {
    const axes = cfg.axes;
    var omegas: [half]f64 = undefined;
    var off: usize = 0;
    for (axes) |ax| {
        const pairs = ax / 2;
        for (0..pairs) |j| {
            const exp_val = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(ax));
            omegas[off + j] = 1.0 / std.math.pow(f64, @as(f64, cfg.theta), exp_val);
        }
        off += pairs;
    }
    const n = pos_t.len;
    for (0..n) |r| {
        const p0 = pos_t[r];
        const p1 = pos_h[r];
        const p2 = pos_w[r];
        var j: usize = 0;
        for (0..axes[0] / 2) |_| {
            const ang: f32 = p0 * @as(f32, @floatCast(omegas[j]));
            cos_out[r * half + j] = @cos(ang);
            sin_out[r * half + j] = @sin(ang);
            j += 1;
        }
        for (0..axes[1] / 2) |_| {
            const ang: f32 = p1 * @as(f32, @floatCast(omegas[j]));
            cos_out[r * half + j] = @cos(ang);
            sin_out[r * half + j] = @sin(ang);
            j += 1;
        }
        for (0..axes[2] / 2) |_| {
            const ang: f32 = p2 * @as(f32, @floatCast(omegas[j]));
            cos_out[r * half + j] = @cos(ang);
            sin_out[r * half + j] = @sin(ang);
            j += 1;
        }
    }
}

pub fn simpleFluxSigmas(gpa: std.mem.Allocator, steps: usize, shift: f64) ![]f32 {
    const total: usize = 10000;
    const base = try gpa.alloc(f64, total);
    defer gpa.free(base);
    const e_shift = @exp(shift);
    for (0..total) |i| {
        const ts = @as(f64, @floatFromInt(i + 1)) / @as(f64, @floatFromInt(total));
        base[i] = e_shift / (e_shift + (1.0 / ts - 1.0));
    }
    const sigmas = try gpa.alloc(f32, steps + 1);
    const ss = @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(steps));
    for (0..steps) |x| {
        const idx_back = 1 + @as(usize, @intFromFloat(@as(f64, @floatFromInt(x)) * ss));
        sigmas[x] = @floatCast(base[total - idx_back]);
    }
    sigmas[steps] = 0.0;
    return sigmas;
}

pub fn profileStep(m: anytype, img_lh: usize, img_lw: usize, precision: fp4.Precision) !void {
    _ = precision;
    const n = img_lh * img_lw;
    const rows = 2 * n;
    try m.ensureScratch(n, 76);
    try m.computeModulation(&.{1.0});
    const mod_s1 = m.mod_buf.ptr;
    const mod_g1 = m.mod_buf.ptr + H * 2;
    const scale = @as(f32, @floatCast(1.0 / @sqrt(@as(f64, D))));
    const b = m.w.blocks[0];
    const kc_c = m.k_cache_c.ptr;
    const vc_c = m.v_cache_c.ptr;
    const kc_u = m.k_cache_u.ptr;
    const vc_u = m.v_cache_u.ptr;
    const cos_ptr = m.rope_tgt.ptr;
    const sin_ptr = m.rope_tgt.ptr + 2 * n * half * 4;

    // Warmup 1 pass
    if (b.qkv_fp4 != null) {
        try m.quant.?.qk.runModNormAbsmax(m.d, m.stream, m.h_buf.ptr, mod_s1, m.xn_buf.ptr, m.quant.?.amax_u32_buf.ptr, rows, H, n, 0, cfg.eps);
    } else {
        try ks.modNorm(&m.k, m.stream, m.h_buf.ptr, mod_s1, m.xn_buf.ptr, rows, H, n, 0, cfg.eps);
    }
    try m.runBlock(0, rows, n, 0, cos_ptr, sin_ptr, kc_c, vc_c, kc_u, vc_u, 76, 23, false, false, false, 0, 0);
    try m.stream.synchronize();

    const iters: usize = 32;
    var t0 = seconds();
    for (0..iters) |_| {
        if (b.qkv_fp4) |w| {
            try m.quant.?.qk.runModNormAbsmax(m.d, m.stream, m.h_buf.ptr, mod_s1, m.xn_buf.ptr, m.quant.?.amax_u32_buf.ptr, rows, H, n, 0, cfg.eps);
            try m.fp4MatmulQuantized(m.xn_buf.ptr, w, m.qkv_buf.ptr, rows, false, m.quant.?.amax_u32_buf.ptr);
        } else {
            try ks.modNorm(&m.k, m.stream, m.h_buf.ptr, mod_s1, m.xn_buf.ptr, rows, H, n, 0, cfg.eps);
            try m.gemms.run(m.stream, m.xn_buf.ptr, b.qkv, m.qkv_buf.ptr, rows, 3 * H, H, .bf16);
        }
    }
    try m.stream.synchronize();
    const t_qkv = (seconds() - t0) * 1000.0;

    t0 = seconds();
    for (0..iters) |_| try ks.qkRope(&m.k, m.stream, m.qkv_buf.ptr, b.norm_q, b.norm_k, cos_ptr, sin_ptr, m.q_buf.ptr, kc_c, vc_c, kc_u, vc_u, rows, n, heads, 76, 23, cfg.eps);
    try m.stream.synchronize();
    const t_rope = (seconds() - t0) * 1000.0;

    t0 = seconds();
    for (0..iters) |_| {
        try ks.runFa2Rect(&m.k, m.stream, m.q_buf.ptr, kc_c, vc_c, m.attn_out.ptr, 0, 76, n, heads, scale, true);
        try ks.runFa2Rect(&m.k, m.stream, m.q_buf.ptr + n * H * 2, kc_u, vc_u, m.attn_out.ptr + n * H * 2, 0, 23, n, heads, scale, true);
    }
    try m.stream.synchronize();
    const t_attn = (seconds() - t0) * 1000.0;

    t0 = seconds();
    for (0..iters) |_| {
        if (b.to_out_fp4) |w| try m.fp4MatmulQuantized(m.attn_out.ptr, w, m.proj_buf.ptr, rows, true, m.quant.?.amax_u32_buf.ptr) else try m.gemms.run(m.stream, m.attn_out.ptr, b.to_out, m.proj_buf.ptr, rows, H, H, .bf16);
        try ks.gateAdd(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g1, rows, H, n, 0);
    }
    try m.stream.synchronize();
    const t_out = (seconds() - t0) * 1000.0;

    t0 = seconds();
    for (0..iters) |_| {
        if (b.gate_up_fp4) |w| {
            try m.quant.?.qk.runModNormAbsmax(m.d, m.stream, m.h_buf.ptr, mod_s1, m.xn_buf.ptr, m.quant.?.amax_u32_buf.ptr, rows, H, n, 0, cfg.eps);
            try m.fp4MatmulQuantized(m.xn_buf.ptr, w, m.gu_buf.ptr, rows, false, m.quant.?.amax_u32_buf.ptr);
        } else {
            try ks.modNorm(&m.k, m.stream, m.h_buf.ptr, mod_s1, m.xn_buf.ptr, rows, H, n, 0, cfg.eps);
            try m.gemms.run(m.stream, m.xn_buf.ptr, b.gate_up, m.gu_buf.ptr, rows, 2 * F, H, .bf16);
        }
    }
    try m.stream.synchronize();
    const t_gu = (seconds() - t0) * 1000.0;

    t0 = seconds();
    for (0..iters) |_| {
        if (b.mlp_out_fp4) |w| {
            try m.quant.?.qk.runSwigluAbsmax(m.d, m.stream, m.gu_buf.ptr, m.act_buf.ptr, m.quant.?.amax_u32_buf.ptr, rows, F);
            try m.fp4MatmulQuantized(m.act_buf.ptr, w, m.proj_buf.ptr, rows, false, m.quant.?.amax_u32_buf.ptr);
        } else {
            try ks.swiglu(&m.k, m.stream, m.gu_buf.ptr, m.act_buf.ptr, rows, F);
            try m.gemms.run(m.stream, m.act_buf.ptr, b.mlp_out, m.proj_buf.ptr, rows, H, F, .bf16);
        }
        try ks.gateAdd(&m.k, m.stream, m.h_buf.ptr, m.proj_buf.ptr, mod_g1, rows, H, n, 0);
    }
    try m.stream.synchronize();
    const t_mo = (seconds() - t0) * 1000.0;

    std.debug.print("[STEP BREAKDOWN (32x, ms/step)] qkv={d:.1}ms rope={d:.1}ms attn={d:.1}ms to_out={d:.1}ms gate_up={d:.1}ms mlp_out={d:.1}ms | SUM={d:.1}ms\n", .{
        t_qkv, t_rope, t_attn, t_out, t_gu, t_mo, t_qkv + t_rope + t_attn + t_out + t_gu + t_mo,
    });
}
