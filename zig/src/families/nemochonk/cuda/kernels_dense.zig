// Exact native BF16 & bit-exact LBF11 GEMV/cuBLAS/MMA projections, fused Gate+Down, and fused LM-head argmax.
const std = @import("std");
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");

const Stream = cuda.Stream;
const Args = cuda.Args;
const launch = cuda.launch.launch;
const Ref = kt.Ref;
const DenseWeight = kt.DenseWeight;
const Lbf11Weight = kt.Lbf11Weight;
const DenseArgs = kt.DenseArgs;
const GateDownArgs = kt.GateDownArgs;

fn rbBucket(rows: u32) usize {
    return switch (rows) {
        0, 1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        else => 5,
    };
}

pub const Ops = struct {
    pub fn lbf11Hist(k: anytype, s: Stream, src: Ref, hist: Ref, total: u32) !void {
        var a = Args{};
        a.add(src.ptr);
        a.add(hist.ptr);
        a.add(total);
        const grid_x = @min((total + 1023) / 1024, 1024);
        try launch(k.lbf11_hist, .{ .grid = .{ .x = @max(grid_x, 1) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn lbf11Count(k: anytype, s: Stream, src: Ref, blk_counts: Ref, num_blks: u32, e_base: u32) !void {
        var a = Args{};
        a.add(src.ptr);
        a.add(blk_counts.ptr);
        a.add(num_blks);
        a.add(e_base);
        try launch(k.lbf11_count, .{ .grid = .{ .x = (num_blks + 3) / 4 }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn lbf11Pack(k: anytype, s: Stream, src: Ref, sm: Ref, bp: Ref, esc_off: Ref, esc: Ref, num_blks: u32, e_base: u32) !void {
        var a = Args{};
        a.add(src.ptr);
        a.add(sm.ptr);
        a.add(bp.ptr);
        a.add(esc_off.ptr);
        a.add(esc.ptr);
        a.add(num_blks);
        a.add(e_base);
        try launch(k.lbf11_pack, .{ .grid = .{ .x = (num_blks + 3) / 4 }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn lbf11UnpackBf16(k: anytype, s: Stream, w: Lbf11Weight, dst_bf16: Ref) !void {
        const num_blks: u32 = w.N * (w.K >> 8);
        var a = Args{};
        a.add(w.sm.ptr);
        a.add(w.bp.ptr);
        a.add(w.esc_off.ptr);
        a.add(w.esc.ptr);
        a.add(dst_bf16.ptr);
        a.add(num_blks);
        a.add(w.e_base);
        try launch(k.lbf11_unpack_bf16, .{ .grid = .{ .x = (num_blks + 3) / 4 }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn lbf11GatherLutBf16(k: anytype, s: Stream, lo: Lbf11Weight, hi: Lbf11Weight, row_lut: Ref, dst_bf16: Ref, n_rows: u32, half_v: u32) !void {
        const num_blks: u32 = n_rows * (lo.K >> 8);
        var a = Args{};
        a.add(lo.sm.ptr);
        a.add(lo.bp.ptr);
        a.add(lo.esc_off.ptr);
        a.add(lo.esc.ptr);
        a.add(lo.e_base);
        a.add(hi.sm.ptr);
        a.add(hi.bp.ptr);
        a.add(hi.esc_off.ptr);
        a.add(hi.esc.ptr);
        a.add(hi.e_base);
        a.add(row_lut.ptr);
        a.add(dst_bf16.ptr);
        a.add(n_rows);
        a.add(lo.K);
        a.add(half_v);
        try launch(k.lbf11_gather_lut_bf16, .{ .grid = .{ .x = (num_blks + 3) / 4 }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn canUseCublasPrefill(da: DenseArgs) bool {
        return da.rows >= 32 and da.K % 64 == 0 and da.clamp_scale == 0.0;
    }

    fn runBf16Prefill(k: anytype, s: Stream, x: Ref, w_ptr: u64, y: Ref, out_f32: bool, da: DenseArgs) !void {
        // Clamped projections use fused FP32-accumulating MMA so prefill and decode share one rounding boundary.
        if (canUseCublasPrefill(da)) {
            if (k.cublas) |cb| {
                if (cb.gemmBf16(s, x.ptr, w_ptr, y.ptr, out_f32, da)) return;
            }
        }
        const f = if (out_f32) k.bf16.mma_f32 else k.bf16.mma_bf16;
        var args = Args{};
        args.add(x.ptr);
        args.add(w_ptr);
        args.add(y.ptr);
        args.add(da);
        try launch(f, .{
            .grid = .{ .x = (da.N + 127) / 128, .y = (da.rows + 63) / 64 },
            .block = .{ .x = 256 },
        }, s, &args);
    }

    pub fn denseMat(k: anytype, s: Stream, x: Ref, w: DenseWeight, y: Ref, tmp_bf16: ?Ref, out_f32: bool, da: DenseArgs) !void {
        if (da.rows >= 16 and da.K % 64 == 0) {
            switch (w) {
                .bf16 => |p| {
                    try runBf16Prefill(k, s, x, p.w.ptr, y, out_f32, da);
                    return;
                },
                .lbf11 => |p| {
                    if (tmp_bf16) |tmp| {
                        try lbf11UnpackBf16(k, s, p, tmp);
                        try runBf16Prefill(k, s, x, tmp.ptr, y, out_f32, da);
                        return;
                    }
                },
            }
        }

        const bi = rbBucket(da.rows);
        switch (w) {
            .bf16 => |p| {
                const f = if (out_f32) k.bf16.f32[bi] else k.bf16.bf16[bi];
                const rpb: u32 = if (da.K <= 768) 16 else if (bi == 0) 16 else if (bi <= 4) 8 else 4;
                var args = Args{};
                args.add(x.ptr);
                args.add(p.w.ptr);
                args.add(y.ptr);
                args.add(da);
                try launch(f, .{ .grid = .{ .x = (da.N + rpb - 1) / rpb }, .block = .{ .x = 128 } }, s, &args);
            },
            .lbf11 => |p| {
                const use_1rw = (bi <= 4 and da.N <= 4096);
                const f = if (use_1rw)
                    (if (out_f32) k.lbf11.f32_1rw[bi] else k.lbf11.bf16_1rw[bi])
                else
                    (if (out_f32) k.lbf11.f32[bi] else k.lbf11.bf16[bi]);
                const rpb: u32 = if (use_1rw or bi > 4) 4 else 8;
                var args = Args{};
                args.add(x.ptr);
                args.add(p.sm.ptr);
                args.add(p.bp.ptr);
                args.add(p.esc_off.ptr);
                args.add(p.esc.ptr);
                args.add(y.ptr);
                args.add(da);
                args.add(p.e_base);
                try launch(f, .{ .grid = .{ .x = (da.N + rpb - 1) / rpb }, .block = .{ .x = 128 } }, s, &args);
            },
        }
    }

    pub fn gateDown(k: anytype, s: Stream, x: Ref, w: DenseWeight, y_gate: Ref, y_down: Ref, ga: GateDownArgs) !void {
        const bi = rbBucket(ga.rows);
        const total_N = ga.N_gate + ga.N_down;
        switch (w) {
            .bf16 => |p| {
                const rpb: u32 = if (bi == 0) 16 else 8;
                var args = Args{};
                args.add(x.ptr);
                args.add(p.w.ptr);
                args.add(y_gate.ptr);
                args.add(y_down.ptr);
                args.add(ga);
                try launch(k.bf16_gate_down[bi], .{ .grid = .{ .x = (total_N + rpb - 1) / rpb }, .block = .{ .x = 128 } }, s, &args);
            },
            .lbf11 => |p| {
                const rpb: u32 = 8;
                var args = Args{};
                args.add(x.ptr);
                args.add(p.sm.ptr);
                args.add(p.bp.ptr);
                args.add(p.esc_off.ptr);
                args.add(p.esc.ptr);
                args.add(y_gate.ptr);
                args.add(y_down.ptr);
                args.add(ga);
                args.add(p.e_base);
                try launch(k.lbf11_gate_down[bi], .{ .grid = .{ .x = (total_N + rpb - 1) / rpb }, .block = .{ .x = 128 } }, s, &args);
            },
        }
    }

    pub fn lmheadArgmaxR1(
        k: anytype,
        s: Stream,
        x: Ref,
        w_lo: DenseWeight,
        w_hi: ?DenseWeight,
        row_lut: ?Ref,
        parts: Ref,
        out_tok: Ref,
        da: DenseArgs,
    ) !bool {
        if (da.rows != 1 or da.K > 4096) return false;
        const lut_ptr: u64 = if (row_lut) |r| r.ptr else 0;
        switch (w_lo) {
            .bf16 => |p0| {
                if (w_hi) |wh| {
                    const p1 = wh.bf16;
                    var a0 = Args{};
                    var da0 = da;
                    da0.N = p0.N;
                    a0.add(x.ptr);
                    a0.add(p0.w.ptr);
                    a0.add(parts.ptr);
                    a0.add(da0);
                    a0.add(@as(u32, 0));
                    try launch(k.bf16_lmhead_argmax_r1, .{ .grid = .{ .x = 64 }, .block = .{ .x = 256 } }, s, &a0);

                    var a1 = Args{};
                    var da1 = da;
                    da1.N = p1.N;
                    a1.add(x.ptr);
                    a1.add(p1.w.ptr);
                    a1.add(parts.at(64 * 8).ptr);
                    a1.add(da1);
                    a1.add(p0.N);
                    try launch(k.bf16_lmhead_argmax_r1, .{ .grid = .{ .x = 64 }, .block = .{ .x = 256 } }, s, &a1);
                } else {
                    var a = Args{};
                    a.add(x.ptr);
                    a.add(p0.w.ptr);
                    a.add(parts.ptr);
                    a.add(da);
                    a.add(@as(u32, 0));
                    try launch(k.bf16_lmhead_argmax_r1, .{ .grid = .{ .x = 128 }, .block = .{ .x = 256 } }, s, &a);
                }
            },
            .lbf11 => |p0| {
                const n_parts: u32 = if (w_hi != null) 2048 else 512;
                if (w_hi) |wh| {
                    const p1 = wh.lbf11;
                    var a0 = Args{};
                    var da0 = da;
                    da0.N = p0.N;
                    a0.add(x.ptr);
                    a0.add(p0.sm.ptr);
                    a0.add(p0.bp.ptr);
                    a0.add(p0.esc_off.ptr);
                    a0.add(p0.esc.ptr);
                    a0.add(lut_ptr);
                    a0.add(parts.ptr);
                    a0.add(da0);
                    a0.add(p0.e_base);
                    a0.add(@as(u32, 0));
                    try launch(k.lbf11_lmhead_argmax_r1, .{ .grid = .{ .x = 1024 }, .block = .{ .x = 128 } }, s, &a0);

                    var a1 = Args{};
                    var da1 = da;
                    da1.N = p1.N;
                    a1.add(x.ptr);
                    a1.add(p1.sm.ptr);
                    a1.add(p1.bp.ptr);
                    a1.add(p1.esc_off.ptr);
                    a1.add(p1.esc.ptr);
                    a1.add(lut_ptr);
                    a1.add(parts.at(1024 * 8).ptr);
                    a1.add(da1);
                    a1.add(p1.e_base);
                    a1.add(p0.N);
                    try launch(k.lbf11_lmhead_argmax_r1, .{ .grid = .{ .x = 1024 }, .block = .{ .x = 128 } }, s, &a1);
                } else {
                    var a = Args{};
                    a.add(x.ptr);
                    a.add(p0.sm.ptr);
                    a.add(p0.bp.ptr);
                    a.add(p0.esc_off.ptr);
                    a.add(p0.esc.ptr);
                    a.add(lut_ptr);
                    a.add(parts.ptr);
                    a.add(da);
                    a.add(p0.e_base);
                    a.add(@as(u32, 0));
                    try launch(k.lbf11_lmhead_argmax_r1, .{ .grid = .{ .x = 512 }, .block = .{ .x = 128 } }, s, &a);
                }
                var aj = Args{};
                aj.add(parts.ptr);
                aj.add(out_tok.ptr);
                aj.add(n_parts);
                try launch(k.lbf11_lmhead_argmax_join, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &aj);
                return true;
            },
        }
        var aj = Args{};
        aj.add(parts.ptr);
        aj.add(out_tok.ptr);
        try launch(k.argmax_join, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, s, &aj);
        return true;
    }
};

fn testF32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    return @intCast((bits +% 0x7FFF +% lsb) >> 16);
}

fn testBf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn testClampedRelu2(x: f32, clamp_scale: f32) f32 {
    const t: f32 = @floatCast(@as(f64, clamp_scale) * std.math.tanh(@as(f64, x) / @as(f64, clamp_scale)));
    const c = testBf16ToF32(testF32ToBf16(t));
    const r = if (c > 0.0) c else 0.0;
    return r * r;
}

test "clamped prefill projections never take BF16-prerounded cuBLAS path" {
    const base = DenseArgs{ .K = 1024, .N = 4096, .rows = 64, .x_stride = 1024, .y_stride = 4096 };
    try std.testing.expect(Ops.canUseCublasPrefill(base));
    var clamped = base;
    clamped.clamp_scale = 16.0;
    try std.testing.expect(!Ops.canUseCublasPrefill(clamped));
    var small = base;
    small.rows = 16;
    try std.testing.expect(!Ops.canUseCublasPrefill(small));

    // Exact FP32 sum 1.0 + 3/256 = 1.01171875 activates to 0x3f82, while BF16 pre-rounding diverges to 0x3f84.
    const acc = testBf16ToF32(0x3f80) + testBf16ToF32(0x3c40);
    const fused = testF32ToBf16(testClampedRelu2(acc, 16.0));
    const prerounded = testF32ToBf16(testClampedRelu2(testBf16ToF32(testF32ToBf16(acc)), 16.0));
    try std.testing.expectEqual(@as(u16, 0x3f82), fused);
    try std.testing.expectEqual(@as(u16, 0x3f84), prerounded);
}
