// Exact native BF16 & bit-exact LBF11 GEMV/Split-K/MMA/cuBLAS projections, fused Gate+Down, and fused LM-head argmax.
const std = @import("std");
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");
const tp_k = @import("kernels_tp.zig");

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

pub fn kPdl(k: anytype) bool {
    const T = switch (@typeInfo(@TypeOf(k))) {
        .pointer => |p| p.child,
        else => @TypeOf(k),
    };
    return if (@hasField(T, "pdl")) k.pdl else false;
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

    fn runBf16Prefill(k: anytype, s: Stream, x: Ref, w_ptr: u64, y: Ref, out_f32: bool, da: DenseArgs) !void {
        if (da.N < 64 and da.K % 8 == 0) {
            const f = if (out_f32) k.bf16.thin_n_f32 else k.bf16.thin_n_bf16;
            var args = Args{};
            args.add(x.ptr);
            args.add(w_ptr);
            args.add(y.ptr);
            args.add(da);
            try launch(f, .{ .grid = .{ .x = (da.rows + 3) / 4 }, .block = .{ .x = 128 } }, s, &args);
            return;
        }
        if (da.rows >= 32 and da.K % 64 == 0) {
            if (k.cublas) |cb| {
                const can_cublas = (da.clamp_scale == 0.0);
                if (can_cublas and cb.gemmBf16(s, x.ptr, w_ptr, y.ptr, out_f32, da)) {
                    if (da.clamp_scale > 0.0) {
                        const elems = da.rows * da.N;
                        var ca = Args{};
                        ca.add(y.ptr);
                        ca.add(elems);
                        ca.add(da.clamp_scale);
                        try launch(k.clamped_relu2_inplace, .{
                            .grid = .{ .x = ((elems >> 3) + 255) / 256 },
                            .block = .{ .x = 256 },
                            .pdl = kPdl(k),
                        }, s, &ca);
                    }
                    return;
                }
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

    pub fn lbf11Mma(k: anytype, s: Stream, x: Ref, p: Lbf11Weight, y: Ref, out_f32: bool, da: DenseArgs) !void {
        const f = if (out_f32) k.lbf11.mma_f32 else k.lbf11.mma_bf16;
        var args = Args{};
        args.add(x.ptr);
        args.add(p.sm.ptr);
        args.add(p.bp.ptr);
        args.add(p.esc_off.ptr);
        args.add(p.esc.ptr);
        args.add(y.ptr);
        args.add(da);
        args.add(p.e_base);
        try launch(f, .{
            .grid = .{ .x = (da.N + 15) / 16, .y = (da.rows + 15) / 16 },
            .block = .{ .x = 256 },
        }, s, &args);
    }

    pub fn denseMat(k: anytype, s: Stream, x: Ref, w: DenseWeight, y: Ref, tmp_bf16: ?Ref, out_f32: bool, da: DenseArgs) !void {
        switch (w) {
            .bf16 => |p| {
                if (da.rows >= 17 and (da.K % 64 == 0 or (da.N < 64 and da.K % 8 == 0))) {
                    try runBf16Prefill(k, s, x, p.w.ptr, y, out_f32, da);
                    return;
                }
                const bi = rbBucket(da.rows);
                const f = if (out_f32) k.bf16.f32[bi] else k.bf16.bf16[bi];
                const rpb: u32 = if (da.K <= 768) 16 else if (bi == 0) 16 else if (bi <= 4) 8 else 4;
                var args = Args{};
                args.add(x.ptr);
                args.add(p.w.ptr);
                args.add(y.ptr);
                args.add(da);
                try launch(f, .{ .grid = .{ .x = (da.N + rpb - 1) / rpb }, .block = .{ .x = 128 }, .pdl = kPdl(k) }, s, &args);
            },
            .lbf11 => |p| {
                // Keep r=1..16 on 0-ULP register GEMV so concurrent/draft verify matches r=1 bit-for-bit.
                if (da.rows >= 17 and da.K % 64 == 0) {
                    if (tmp_bf16) |tmp| {
                        try lbf11UnpackBf16(k, s, p, tmp);
                        try runBf16Prefill(k, s, x, tmp.ptr, y, out_f32, da);
                        return;
                    }
                    if (da.K % 256 == 0) {
                        try lbf11Mma(k, s, x, p, y, out_f32, da);
                        return;
                    }
                }
                const bi = rbBucket(da.rows);
                const G = da.K >> 8;
                // Intra-block Split-K LBF11 GEMV for r=1..8 (bf16 outputs): 0-ULP invariant with r=1 across r=1..8!
                if (!out_f32 and bi <= 5 and da.N <= 16384) {
                    const sk: u32 = if (G == 3)
                        3
                    else if (G >= 16 and G % 4 == 0 and da.N <= 4096)
                        4
                    else if (G >= 6 and G % 2 == 0 and da.N <= 14336)
                        2
                    else
                        1;
                    if (sk > 1) {
                        const f = switch (sk) {
                            2 => k.lbf11.sk2[bi],
                            3 => k.lbf11.sk3[bi],
                            else => k.lbf11.sk4[bi],
                        };
                        var args = Args{};
                        args.add(x.ptr);
                        args.add(p.sm.ptr);
                        args.add(p.bp.ptr);
                        args.add(p.esc_off.ptr);
                        args.add(p.esc.ptr);
                        args.add(y.ptr);
                        args.add(da);
                        args.add(p.e_base);
                        try launch(f, .{ .grid = .{ .x = da.N }, .block = .{ .x = sk * 32 } }, s, &args);
                        return;
                    }
                }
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
            .exl3 => return error.UnsupportedExl3DenseDispatch,
        }
    }

    pub fn gateDown(k: anytype, s: Stream, x: Ref, w: DenseWeight, y_gate: Ref, y_down: Ref, tmp_bf16: ?Ref, ga: GateDownArgs) !void {
        const total_N = ga.N_gate + ga.N_down;
        switch (w) {
            .bf16 => |p| {
                if (ga.rows >= 17 and ga.K % 32 == 0) {
                    var args = Args{};
                    args.add(x.ptr);
                    args.add(p.w.ptr);
                    args.add(y_gate.ptr);
                    args.add(y_down.ptr);
                    args.add(ga);
                    try launch(k.bf16.mma_gd, .{ .grid = .{ .x = (total_N + 127) / 128, .y = (ga.rows + 63) / 64 }, .block = .{ .x = 256 } }, s, &args);
                    return;
                }
                const bi = rbBucket(ga.rows);
                const rpb: u32 = if (bi == 0) 16 else 8;
                var args = Args{};
                args.add(x.ptr);
                args.add(p.w.ptr);
                args.add(y_gate.ptr);
                args.add(y_down.ptr);
                args.add(ga);
                try launch(k.bf16_gate_down[bi], .{ .grid = .{ .x = (total_N + rpb - 1) / rpb }, .block = .{ .x = 128 }, .pdl = kPdl(k) }, s, &args);
            },
            .lbf11 => |p| {
                if (ga.rows >= 17 and ga.K % 64 == 0) {
                    if (tmp_bf16) |tmp| {
                        try lbf11UnpackBf16(k, s, p, tmp);
                        if (ga.rows >= 32) {
                            if (k.cublas) |cb| {
                                const da_g = DenseArgs{ .K = ga.K, .N = ga.N_gate, .rows = ga.rows, .x_stride = ga.K, .y_stride = ga.N_gate };
                                const da_d = DenseArgs{ .K = ga.K, .N = ga.N_down, .rows = ga.rows, .x_stride = ga.K, .y_stride = ga.N_down };
                                const w_d = tmp.at(@as(usize, ga.N_gate) * ga.K * 2).ptr;
                                if (cb.gemmBf16(s, x.ptr, tmp.ptr, y_gate.ptr, true, da_g) and
                                    cb.gemmBf16(s, x.ptr, w_d, y_down.ptr, false, da_d)) return;
                            }
                        }
                        var args = Args{};
                        args.add(x.ptr);
                        args.add(tmp.ptr);
                        args.add(y_gate.ptr);
                        args.add(y_down.ptr);
                        args.add(ga);
                        try launch(k.bf16.mma_gd, .{ .grid = .{ .x = (total_N + 127) / 128, .y = (ga.rows + 63) / 64 }, .block = .{ .x = 256 } }, s, &args);
                        return;
                    }
                }
                const bi = rbBucket(ga.rows);
                if (bi <= 5 and (ga.K >> 8) >= 4 and ((ga.K >> 8) % 4) == 0) {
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
                    try launch(k.lbf11.sk4_gd[bi], .{ .grid = .{ .x = total_N }, .block = .{ .x = 128 } }, s, &args);
                    return;
                }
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
                try launch(k.lbf11_gate_down[bi], .{ .grid = .{ .x = (total_N + 7) / 8 }, .block = .{ .x = 128 } }, s, &args);
            },
            .exl3 => return error.UnsupportedExl3DenseDispatch,
        }
    }

    pub fn lmheadArgmaxMr(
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
        if (da.rows == 0 or da.rows > 16 or da.K % 256 != 0) return false;
        if (w_lo != .lbf11) return false;
        const p0 = w_lo.lbf11;
        const lut_ptr: u64 = if (row_lut) |r| r.ptr else 0;
        const blks_per: u32 = if (w_hi != null) 1024 else 512;
        const total_parts: u32 = if (w_hi != null) (blks_per * 2) else blks_per;
        const fn_lmh = switch (da.rows) {
            1, 2 => k.lbf11.lmh_reg[0],
            3 => k.lbf11.lmh_reg[1],
            4 => k.lbf11.lmh_reg[2],
            5 => k.lbf11.lmh_reg[3],
            else => k.lbf11.lmh_reg[4],
        };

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
        a0.add(@as(u32, 0));
        a0.add(total_parts);
        try launch(fn_lmh, .{ .grid = .{ .x = blks_per }, .block = .{ .x = 128 } }, s, &a0);

        if (w_hi) |wh| {
            const p1 = wh.lbf11;
            var a1 = Args{};
            var da1 = da;
            da1.N = p1.N;
            a1.add(x.ptr);
            a1.add(p1.sm.ptr);
            a1.add(p1.bp.ptr);
            a1.add(p1.esc_off.ptr);
            a1.add(p1.esc.ptr);
            a1.add(lut_ptr);
            a1.add(parts.ptr);
            a1.add(da1);
            a1.add(p1.e_base);
            a1.add(p0.N);
            a1.add(blks_per);
            a1.add(total_parts);
            try launch(fn_lmh, .{ .grid = .{ .x = blks_per }, .block = .{ .x = 128 } }, s, &a1);
        }

        var aj = Args{};
        aj.add(parts.ptr);
        aj.add(out_tok.ptr);
        aj.add(total_parts);
        try launch(k.lbf11.lmh_join_mr, .{ .grid = .{ .x = da.rows }, .block = .{ .x = 256 } }, s, &aj);
        return true;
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
                    try launch(k.bf16_lmhead_argmax_r1, .{ .grid = .{ .x = 64 }, .block = .{ .x = 256 }, .pdl = kPdl(k) }, s, &a0);

                    var a1 = Args{};
                    var da1 = da;
                    da1.N = p1.N;
                    a1.add(x.ptr);
                    a1.add(p1.w.ptr);
                    a1.add(parts.at(64 * 8).ptr);
                    a1.add(da1);
                    a1.add(p0.N);
                    try launch(k.bf16_lmhead_argmax_r1, .{ .grid = .{ .x = 64 }, .block = .{ .x = 256 }, .pdl = kPdl(k) }, s, &a1);
                } else {
                    var a = Args{};
                    a.add(x.ptr);
                    a.add(p0.w.ptr);
                    a.add(parts.ptr);
                    a.add(da);
                    a.add(@as(u32, 0));
                    try launch(k.bf16_lmhead_argmax_r1, .{ .grid = .{ .x = 128 }, .block = .{ .x = 256 }, .pdl = kPdl(k) }, s, &a);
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
            .exl3 => return false,
        }
        var aj = Args{};
        aj.add(parts.ptr);
        aj.add(out_tok.ptr);
        try launch(k.argmax_join, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, s, &aj);
        return true;
    }

    /// Vocab-sharded local LM-head argmax for TP=2: writes per-rank best (val, global_id) pairs [rows].
    pub fn lmheadArgmaxLocalPairs(
        k: anytype,
        s: Stream,
        x: Ref,
        w_local: DenseWeight,
        vocab_off: u32,
        row_lut: ?Ref,
        parts: Ref,
        local_pairs: Ref,
        da: DenseArgs,
    ) !bool {
        if (da.rows == 0 or da.rows > 16 or da.K % 256 != 0) return false;
        const lut_ptr: u64 = if (row_lut) |r| r.ptr else 0;
        switch (w_local) {
            .lbf11 => |p| {
                if (da.rows == 1) {
                    const n_parts: u32 = if (p.N <= 16384) 256 else 1024;
                    var a = Args{};
                    a.add(x.ptr);
                    a.add(p.sm.ptr);
                    a.add(p.bp.ptr);
                    a.add(p.esc_off.ptr);
                    a.add(p.esc.ptr);
                    a.add(lut_ptr);
                    a.add(parts.ptr);
                    a.add(da);
                    a.add(p.e_base);
                    a.add(vocab_off);
                    try launch(k.lbf11_lmhead_argmax_r1, .{ .grid = .{ .x = n_parts }, .block = .{ .x = 128 } }, s, &a);
                    try tp_k.Ops.argmaxPartsToPairs(&k.tp, s, parts, local_pairs, 1, n_parts);
                    return true;
                }
                const blks: u32 = 1024;
                const fn_lmh = switch (da.rows) {
                    1, 2 => k.lbf11.lmh_reg[0],
                    3 => k.lbf11.lmh_reg[1],
                    4 => k.lbf11.lmh_reg[2],
                    5 => k.lbf11.lmh_reg[3],
                    else => k.lbf11.lmh_reg[4],
                };
                var a = Args{};
                a.add(x.ptr);
                a.add(p.sm.ptr);
                a.add(p.bp.ptr);
                a.add(p.esc_off.ptr);
                a.add(p.esc.ptr);
                a.add(lut_ptr);
                a.add(parts.ptr);
                a.add(da);
                a.add(p.e_base);
                a.add(vocab_off);
                a.add(@as(u32, 0));
                a.add(blks);
                try launch(fn_lmh, .{ .grid = .{ .x = blks }, .block = .{ .x = 128 } }, s, &a);
                try tp_k.Ops.argmaxPartsToPairs(&k.tp, s, parts, local_pairs, da.rows, blks);
                return true;
            },
            .bf16 => |p| {
                if (da.rows != 1 or da.K > 4096 or row_lut != null) return false;
                var a = Args{};
                a.add(x.ptr);
                a.add(p.w.ptr);
                a.add(parts.ptr);
                a.add(da);
                a.add(vocab_off);
                try launch(k.bf16_lmhead_argmax_r1, .{ .grid = .{ .x = 128 }, .block = .{ .x = 256 }, .pdl = kPdl(k) }, s, &a);
                try tp_k.Ops.argmaxPartsToPairs(&k.tp, s, parts, local_pairs, 1, 128);
                return true;
            },
            .exl3 => return false,
        }
    }
};

test "kernels_dense kPdl reads optional pdl field and rbBucket maps rows" {
    const WithPdl = struct { pdl: bool };
    const WithoutPdl = struct { dummy: u32 = 0 };
    const on = WithPdl{ .pdl = true };
    const off = WithPdl{ .pdl = false };
    const plain = WithoutPdl{};
    try std.testing.expect(kPdl(&on));
    try std.testing.expect(!kPdl(&off));
    try std.testing.expect(!kPdl(&plain));
    try std.testing.expect(kPdl(on));
    try std.testing.expectEqual(@as(usize, 0), rbBucket(1));
    try std.testing.expectEqual(@as(usize, 4), rbBucket(5));
    try std.testing.expectEqual(@as(usize, 5), rbBucket(8));
}
