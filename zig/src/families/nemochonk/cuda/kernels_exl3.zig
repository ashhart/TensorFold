// CUDA SM12.1 4.0/3.0 bpw EXL3 (mcg) dense, fused FFN, and pruned MoE kernel handles & wrappers.
const std = @import("std");
const cuda = @import("cuda");
const opts = @import("nemochonk_cuda_options");
const kt = @import("kernel_types.zig");

const Driver = cuda.Driver;
const Module = cuda.Module;
const Function = cuda.Function;
const Stream = cuda.Stream;
const Args = cuda.Args;
const launch = cuda.launch.launch;
const Ref = kt.Ref;
const Exl3DenseWeight = kt.Exl3DenseWeight;
const Exl3MoeWeight = kt.Exl3MoeWeight;
const Exl3ScratchRefs = kt.Exl3ScratchRefs;
const Exl3MoeScratchRefs = kt.Exl3MoeScratchRefs;

fn loadAligned(gpa: std.mem.Allocator, d: *const Driver, raw: []const u8) !Module {
    if (@intFromPtr(raw.ptr) % 8 == 0) return Module.load(d, raw);
    const aligned = try gpa.alignedAlloc(u8, .@"8", raw.len);
    defer gpa.free(aligned);
    @memcpy(aligned, raw);
    return Module.load(d, aligned);
}

pub const Loaded = struct {
    mods: [3]Module,
    funcs: Funcs,

    pub fn load(gpa: std.mem.Allocator, d: *const Driver) !Loaded {
        if (!opts.with_kernels) return error.KernelsNotEmbedded;
        const blobs = [_][]const u8{
            @embedFile("nemochonk_fatbin_exl3_dense"),
            @embedFile("nemochonk_fatbin_exl3_moe_dec"),
            @embedFile("nemochonk_fatbin_exl3_moe_prefill"),
        };
        var mods: [3]Module = undefined;
        var n: usize = 0;
        errdefer for (mods[0..n]) |*m| m.unload();
        for (blobs, 0..) |b, i| {
            mods[i] = try loadAligned(gpa, d, b);
            n += 1;
        }
        return .{ .mods = mods, .funcs = try Funcs.load(mods[0], mods[1], mods[2]) };
    }

    pub fn deinit(l: *Loaded) void {
        for (&l.mods) |*m| m.unload();
    }
};

pub const Funcs = struct {
    rot_in: Function,
    rot_out: Function,
    rot_out_relu2_rot_in: Function,
    k4_small_m4: Function,
    k4_small_m8: Function,
    k4_small: Function,
    k4_deq_f16: Function,
    k3_small_m4: Function,
    k3_small_m8: Function,
    k3_small: Function,
    k3_deq_f16: Function,
    xp_bucket: Function,
    xp_gather_x: Function,
    xp_act_rot_in: Function,
    xp_w2_out: Function,
    xp_combine_local: Function,
    xp_w2_out_combine: Function,
    xp_w1_m4: Function,
    xp_w1_m8: Function,
    xp_w1_m16: Function,
    xp_w2_m4: Function,
    xp_w2_m8: Function,
    xp_w2_m16: Function,
    xp_k3_w1_m4: Function,
    xp_k3_w1_m8: Function,
    xp_k3_w1_m16: Function,
    xp_k3_w2_m4: Function,
    xp_k3_w2_m8: Function,
    xp_k3_w2_m16: Function,
    xp_w1_p64: Function,
    xp_w2_p64: Function,
    xp_k3_w1_p64: Function,
    xp_k3_w2_p64: Function,
    rms_norm_f32_to_bf16: Function,

    pub fn load(m_dense: Module, m_moe_dec: Module, m_moe_prefill: Module) !Funcs {
        return .{
            .rot_in = try m_dense.function("nc_exl3_rot_in"),
            .rot_out = try m_dense.function("nc_exl3_rot_out"),
            .rot_out_relu2_rot_in = try m_dense.function("nc_exl3_rot_out_relu2_rot_in"),
            .k4_small_m4 = try m_dense.function("nc_exl3_k4_small_m4"),
            .k4_small_m8 = try m_dense.function("nc_exl3_k4_small_m8"),
            .k4_small = try m_dense.function("nc_exl3_k4_small"),
            .k4_deq_f16 = try m_dense.function("nc_exl3_k4_deq_f16"),
            .k3_small_m4 = try m_dense.function("nc_exl3_k3_small_m4"),
            .k3_small_m8 = try m_dense.function("nc_exl3_k3_small_m8"),
            .k3_small = try m_dense.function("nc_exl3_k3_small"),
            .k3_deq_f16 = try m_dense.function("nc_exl3_k3_deq_f16"),
            .xp_bucket = try m_moe_dec.function("nc_xp_exl3_bucket"),
            .xp_gather_x = try m_moe_dec.function("nc_xp_exl3_gather_x"),
            .xp_act_rot_in = try m_moe_dec.function("nc_xp_exl3_act_rot_in"),
            .xp_w2_out = try m_moe_dec.function("nc_xp_exl3_w2_out"),
            .xp_combine_local = try m_moe_dec.function("nc_xp_exl3_combine_local"),
            .xp_w2_out_combine = try m_moe_dec.function("nc_xp_exl3_w2_out_combine"),
            .xp_w1_m4 = try m_moe_dec.function("nc_xp_exl3_w1_m4"),
            .xp_w1_m8 = try m_moe_dec.function("nc_xp_exl3_w1_m8"),
            .xp_w1_m16 = try m_moe_dec.function("nc_xp_exl3_w1_m16"),
            .xp_w2_m4 = try m_moe_dec.function("nc_xp_exl3_w2_m4"),
            .xp_w2_m8 = try m_moe_dec.function("nc_xp_exl3_w2_m8"),
            .xp_w2_m16 = try m_moe_dec.function("nc_xp_exl3_w2_m16"),
            .xp_k3_w1_m4 = try m_moe_dec.function("nc_xp_exl3_k3_w1_m4"),
            .xp_k3_w1_m8 = try m_moe_dec.function("nc_xp_exl3_k3_w1_m8"),
            .xp_k3_w1_m16 = try m_moe_dec.function("nc_xp_exl3_k3_w1_m16"),
            .xp_k3_w2_m4 = try m_moe_dec.function("nc_xp_exl3_k3_w2_m4"),
            .xp_k3_w2_m8 = try m_moe_dec.function("nc_xp_exl3_k3_w2_m8"),
            .xp_k3_w2_m16 = try m_moe_dec.function("nc_xp_exl3_k3_w2_m16"),
            .xp_w1_p64 = try m_moe_prefill.function("nc_xp_exl3_w1_p64"),
            .xp_w2_p64 = try m_moe_prefill.function("nc_xp_exl3_w2_p64"),
            .xp_k3_w1_p64 = try m_moe_prefill.function("nc_xp_exl3_k3_w1_p64"),
            .xp_k3_w2_p64 = try m_moe_prefill.function("nc_xp_exl3_k3_w2_p64"),
            .rms_norm_f32_to_bf16 = try m_moe_dec.function("nc_rms_norm_f32_to_bf16"),
        };
    }
};

pub const Ops = struct {
    pub fn rotIn(f: *const Funcs, s: Stream, x: Ref, suh: Ref, x_rot: Ref, rows: u32, K: u32, x_stride: u32) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(suh.ptr);
        args.add(x_rot.ptr);
        args.add(kt.Exl3RotInArgs{ .rows = rows, .k = K, .x_stride = x_stride });
        const gx = ((K >> 7) + 3) / 4;
        try launch(f.rot_in, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn rotOut(f: *const Funcs, s: Stream, sums: Ref, svh: Ref, y: Ref, rows: u32, N: u32, y_stride: u32, splits: u32) !void {
        var args = Args{};
        args.add(sums.ptr);
        args.add(svh.ptr);
        args.add(y.ptr);
        args.add(kt.Exl3RotOutArgs{ .rows = rows, .n = N, .y_stride = y_stride, .splits = splits });
        const gx = ((N >> 7) + 3) / 4;
        try launch(f.rot_out, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn rotOutRelu2RotIn(f: *const Funcs, s: Stream, sums: Ref, svh_w1: Ref, suh_w2: Ref, act_rot: Ref, rows: u32, N: u32, splits: u32, clamp_scale: f32) !void {
        var args = Args{};
        args.add(sums.ptr);
        args.add(svh_w1.ptr);
        args.add(suh_w2.ptr);
        args.add(act_rot.ptr);
        args.add(kt.Exl3Relu2RotArgs{ .rows = rows, .n = N, .splits = splits, .clamp_scale = clamp_scale });
        const gx = ((N >> 7) + 3) / 4;
        try launch(f.rot_out_relu2_rot_in, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 128 } }, s, &args);
    }

    fn chooseSplits(N: u32, K: u32) u32 {
        const k_tiles = K >> 4;
        if (N >= 4096) return 1;
        if (N >= 2048 and k_tiles >= 8) return 2;
        if (k_tiles >= 16) return 4;
        return 1;
    }

    fn runMatmulSmall(f: *const Funcs, s: Stream, x_rot: Ref, w: Exl3DenseWeight, sums: Ref, rows: u32, splits: u32) !void {
        var args = Args{};
        args.add(x_rot.ptr);
        args.add(w.trellis.ptr);
        args.add(sums.ptr);
        args.add(kt.Exl3DenseArgs{ .rows = rows, .n = w.N, .k = w.K, .splits = splits, .ks = w.ks, .ns = w.ns });
        const fn_k = if (w.bits == 3)
            (if (rows <= 4) f.k3_small_m4 else if (rows <= 8) f.k3_small_m8 else f.k3_small)
        else
            (if (rows <= 4) f.k4_small_m4 else if (rows <= 8) f.k4_small_m8 else f.k4_small);
        try launch(fn_k, .{ .grid = .{ .x = w.N >> 5, .y = 1, .z = splits }, .block = .{ .x = 128 } }, s, &args);
    }

    fn runDequantF16(f: *const Funcs, s: Stream, w: Exl3DenseWeight, deq_w: Ref) !void {
        var args = Args{};
        args.add(w.trellis.ptr);
        args.add(deq_w.ptr);
        args.add(kt.Exl3DenseArgs{ .rows = 0, .n = w.N, .k = w.K, .splits = 1, .ks = w.ks, .ns = w.ns });
        const fn_k = if (w.bits == 3) f.k3_deq_f16 else f.k4_deq_f16;
        try launch(fn_k, .{ .grid = .{ .x = w.N >> 4, .y = ((w.K >> 4) + 3) / 4 }, .block = .{ .x = 128 } }, s, &args);
    }

    const prefill_f32_strip: u32 = 1024;

    /// Dense EXL3 projection: BF16 X[rows, x_stride] -> BF16 Y[rows, y_stride].
    pub fn dense(k: anytype, s: Stream, x: Ref, w: Exl3DenseWeight, y: Ref, scr: Exl3ScratchRefs, rows: u32, x_stride: u32, y_stride: u32) !void {
        if (rows == 0) return;
        const f = k.exl3Funcs() orelse return error.Exl3KernelsNotLoaded;
        try rotIn(f, s, x, w.suh, scr.x_rot, rows, w.K, x_stride);
        if (rows <= 16) {
            const splits = chooseSplits(w.N, w.K);
            try runMatmulSmall(f, s, scr.x_rot, w, scr.sums, rows, splits);
            try rotOut(f, s, scr.sums, w.svh, y, rows, w.N, y_stride, splits);
            return;
        }
        // Pad M to 8 for 16B-aligned FP16 Tensor Core cuBLAS with FP32 sums (no FP16 overflow).
        if (rows > 48) {
            if (k.cublas) |cb| {
                try runDequantF16(f, s, w, scr.deq_w);
                var r0: u32 = 0;
                var ok = true;
                while (r0 < rows) {
                    const chunk = @min(prefill_f32_strip, rows - r0);
                    const m_pad: u32 = (chunk + 7) & ~@as(u32, 7);
                    const x_ptr = scr.x_rot.at(@as(usize, r0) * w.K * 2).ptr;
                    if (!cb.gemmF16ToF32(s, x_ptr, scr.deq_w.ptr, scr.sums.ptr, m_pad, w.N, w.K)) {
                        ok = false;
                        break;
                    }
                    try rotOut(f, s, scr.sums, w.svh, y.at(@as(usize, r0) * y_stride * 2), chunk, w.N, y_stride, 1);
                    r0 += chunk;
                }
                if (ok) return;
            }
        }
        const splits = chooseSplits(w.N, w.K);
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk = @min(@as(u32, 16), rows - r0);
            try runMatmulSmall(f, s, scr.x_rot.at(@as(usize, r0) * w.K * 2), w, scr.sums, chunk, splits);
            try rotOut(f, s, scr.sums, w.svh, y.at(@as(usize, r0) * y_stride * 2), chunk, w.N, y_stride, splits);
            r0 += chunk;
        }
    }

    /// Fused DenseFFN / Shared-Expert EXL3: X -> W1 -> rot_out+clamped_relu2+rot_in -> W2 -> Y.
    pub fn denseFfn(
        k: anytype,
        s: Stream,
        x: Ref,
        w1: Exl3DenseWeight,
        w2: Exl3DenseWeight,
        y: Ref,
        scr: Exl3ScratchRefs,
        act_rot: Ref,
        rows: u32,
        clamp_scale: f32,
    ) !void {
        if (rows == 0) return;
        const f = k.exl3Funcs() orelse return error.Exl3KernelsNotLoaded;
        try rotIn(f, s, x, w1.suh, scr.x_rot, rows, w1.K, w1.K);
        if (rows <= 16) {
            const sp1 = chooseSplits(w1.N, w1.K);
            try runMatmulSmall(f, s, scr.x_rot, w1, scr.sums, rows, sp1);
            try rotOutRelu2RotIn(f, s, scr.sums, w1.svh, w2.suh, act_rot, rows, w1.N, sp1, clamp_scale);
            const sp2 = chooseSplits(w2.N, w2.K);
            try runMatmulSmall(f, s, act_rot, w2, scr.sums, rows, sp2);
            try rotOut(f, s, scr.sums, w2.svh, y, rows, w2.N, w2.N, sp2);
            return;
        }
        if (rows > 48) {
            if (k.cublas) |cb| {
                try runDequantF16(f, s, w1, scr.deq_w);
                var ok = true;
                var r0: u32 = 0;
                while (r0 < rows) {
                    const chunk = @min(prefill_f32_strip, rows - r0);
                    const m_pad: u32 = (chunk + 7) & ~@as(u32, 7);
                    const x_ptr = scr.x_rot.at(@as(usize, r0) * w1.K * 2).ptr;
                    if (!cb.gemmF16ToF32(s, x_ptr, scr.deq_w.ptr, scr.sums.ptr, m_pad, w1.N, w1.K)) {
                        ok = false;
                        break;
                    }
                    try rotOutRelu2RotIn(f, s, scr.sums, w1.svh, w2.suh, act_rot.at(@as(usize, r0) * w1.N * 2), chunk, w1.N, 1, clamp_scale);
                    r0 += chunk;
                }
                if (ok) {
                    try runDequantF16(f, s, w2, scr.deq_w);
                    r0 = 0;
                    while (r0 < rows) {
                        const chunk = @min(prefill_f32_strip, rows - r0);
                        const m_pad: u32 = (chunk + 7) & ~@as(u32, 7);
                        const a_ptr = act_rot.at(@as(usize, r0) * w2.K * 2).ptr;
                        if (!cb.gemmF16ToF32(s, a_ptr, scr.deq_w.ptr, scr.sums.ptr, m_pad, w2.N, w2.K)) {
                            ok = false;
                            break;
                        }
                        try rotOut(f, s, scr.sums, w2.svh, y.at(@as(usize, r0) * w2.N * 2), chunk, w2.N, w2.N, 1);
                        r0 += chunk;
                    }
                    if (ok) return;
                }
            }
        }
        const sp1 = chooseSplits(w1.N, w1.K);
        const sp2 = chooseSplits(w2.N, w2.K);
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk = @min(@as(u32, 16), rows - r0);
            try runMatmulSmall(f, s, scr.x_rot.at(@as(usize, r0) * w1.K * 2), w1, scr.sums, chunk, sp1);
            try rotOutRelu2RotIn(f, s, scr.sums, w1.svh, w2.suh, act_rot, chunk, w1.N, sp1, clamp_scale);
            try runMatmulSmall(f, s, act_rot, w2, scr.sums, chunk, sp2);
            try rotOut(f, s, scr.sums, w2.svh, y.at(@as(usize, r0) * w2.N * 2), chunk, w2.N, w2.N, sp2);
            r0 += chunk;
        }
    }

    /// Dead-neuron-pruned EXL3 routed experts: produces FP32 scr.lat_sum[rows, L].
    pub fn routedMoeLocal(
        k: anytype,
        s: Stream,
        lat_in: Ref,
        tids: Ref,
        tw: Ref,
        mw: *const Exl3MoeWeight,
        scr: Exl3MoeScratchRefs,
        rows: u32,
        latent: u32,
        experts: u32,
        topk: u32,
        clamp_scale: f32,
    ) !void {
        const f = k.exl3Funcs() orelse return error.Exl3KernelsNotLoaded;
        const pairs = rows * topk;
        const max_i = mw.max_padded_i;
        const ma = kt.Exl3MoeArgs{
            .rows = rows,
            .latent = latent,
            .max_inter = max_i,
            .experts = experts,
            .topk = topk,
            .e_lo = mw.e_lo,
            .e_count = mw.e_count,
            .clamp_scale = clamp_scale,
        };
        const tbl = Ref.fromBuf(mw.table);

        try rotIn(f, s, lat_in, mw.w1_suh, scr.x_rot, rows, latent, latent);
        {
            var args = Args{};
            args.add(tids.ptr);
            args.add(scr.buckets.ptr);
            args.add(scr.bpairs.ptr);
            args.add(scr.where.ptr);
            args.add(scr.bcount.ptr);
            args.add(ma);
            try launch(f.xp_bucket, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &args);
        }

        const is_prefill = (rows > 16);
        if (is_prefill) {
            var args = Args{};
            args.add(scr.x_rot.ptr);
            args.add(scr.bpairs.ptr);
            args.add(scr.bcount.ptr);
            args.add(scr.x_sorted.ptr);
            args.add(ma);
            try launch(f.xp_gather_x, .{ .grid = .{ .x = (pairs + 3) / 4 }, .block = .{ .x = 128 } }, s, &args);
        }

        const max_bkt: u32 = if (is_prefill) @min(mw.e_count + pairs / 64 + 16, pairs) else @min(mw.e_count, pairs);
        const is_k3 = (mw.bits == 3);

        if (is_prefill) {
            var args = Args{};
            args.add(scr.x_sorted.ptr);
            args.add(tbl.ptr);
            args.add(scr.buckets.ptr);
            args.add(scr.bcount.ptr);
            args.add(scr.act_rot.ptr);
            args.add(ma);
            const fn_w1 = if (is_k3) f.xp_k3_w1_p64 else f.xp_w1_p64;
            try launch(fn_w1, .{ .grid = .{ .x = (max_i + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &args);
        } else {
            {
                var args = Args{};
                args.add(scr.x_rot.ptr);
                args.add(tbl.ptr);
                args.add(scr.buckets.ptr);
                args.add(scr.bpairs.ptr);
                args.add(scr.bcount.ptr);
                args.add(scr.sums.ptr);
                args.add(ma);
                const w1_fn = if (is_k3)
                    (if (rows <= 4) f.xp_k3_w1_m4 else if (rows <= 8) f.xp_k3_w1_m8 else f.xp_k3_w1_m16)
                else
                    (if (rows <= 4) f.xp_w1_m4 else if (rows <= 8) f.xp_w1_m8 else f.xp_w1_m16);
                try launch(w1_fn, .{ .grid = .{ .x = max_i >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &args);
            }
            {
                var args = Args{};
                args.add(scr.sums.ptr);
                args.add(tbl.ptr);
                args.add(tids.ptr);
                args.add(scr.bpairs.ptr);
                args.add(scr.bcount.ptr);
                args.add(scr.act_rot.ptr);
                args.add(ma);
                try launch(f.xp_act_rot_in, .{ .grid = .{ .x = ((max_i >> 7) + 3) / 4, .y = pairs }, .block = .{ .x = 128 } }, s, &args);
            }
        }

        if (is_prefill) {
            {
                var args = Args{};
                args.add(scr.act_rot.ptr);
                args.add(tbl.ptr);
                args.add(scr.buckets.ptr);
                args.add(scr.bcount.ptr);
                args.add(scr.xp_out.ptr);
                args.add(ma);
                const fn_w2 = if (is_k3) f.xp_k3_w2_p64 else f.xp_w2_p64;
                try launch(fn_w2, .{ .grid = .{ .x = (latent + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &args);
            }
            {
                var args = Args{};
                args.add(scr.xp_out.ptr);
                args.add(scr.where.ptr);
                args.add(tw.ptr);
                args.add(scr.lat_sum.ptr);
                args.add(rows);
                args.add(latent);
                args.add(topk);
                try launch(f.xp_combine_local, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
            }
        } else {
            {
                var args = Args{};
                args.add(scr.act_rot.ptr);
                args.add(tbl.ptr);
                args.add(scr.buckets.ptr);
                args.add(scr.bcount.ptr);
                args.add(scr.sums.ptr);
                args.add(ma);
                const w2_fn = if (is_k3)
                    (if (rows <= 4) f.xp_k3_w2_m4 else if (rows <= 8) f.xp_k3_w2_m8 else f.xp_k3_w2_m16)
                else
                    (if (rows <= 4) f.xp_w2_m4 else if (rows <= 8) f.xp_w2_m8 else f.xp_w2_m16);
                try launch(w2_fn, .{ .grid = .{ .x = latent >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &args);
            }
            {
                var args = Args{};
                args.add(scr.sums.ptr);
                args.add(tbl.ptr);
                args.add(tids.ptr);
                args.add(scr.where.ptr);
                args.add(tw.ptr);
                args.add(scr.lat_sum.ptr);
                args.add(ma);
                try launch(f.xp_w2_out_combine, .{ .grid = .{ .x = rows, .y = latent >> 7 }, .block = .{ .x = 32 } }, s, &args);
            }
        }
    }

    pub fn rmsNormF32ToBf16(f: *const Funcs, s: Stream, x: Ref, w: Ref, y: Ref, rows: u32, D: u32, out_off: u32, out_len: u32, eps: f32) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(w.ptr);
        args.add(y.ptr);
        args.add(rows);
        args.add(D);
        args.add(out_off);
        args.add(out_len);
        args.add(eps);
        try launch(f.rms_norm_f32_to_bf16, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
    }
};

test "exl3 CUDA ABI struct sizes match nc_exl3_dense.cu and nc_exl3_moe_common.cuh" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(kt.Exl3RotInArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(kt.Exl3RotOutArgs));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(kt.Exl3Relu2RotArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(kt.Exl3DenseArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(kt.Exl3ExpertDesc));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(kt.Exl3MoeArgs));
}
