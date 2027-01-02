// CUDA SM12.1 EXL3 (mcg) and FITQ 2.0 (fq3 dense, fq2p5 MoE) kernel handles & wrappers.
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

pub fn supportsPdl(sm: u32) bool {
    return sm >= 90;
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
        var funcs = try Funcs.load(mods[0], mods[1], mods[2]);
        funcs.pdl = supportsPdl(d.currentCapability() catch 0);
        return .{ .mods = mods, .funcs = funcs };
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
    k4_p64: Function,
    k3_small_m4: Function,
    k3_small_m8: Function,
    k3_small: Function,
    k3_p64: Function,
    fq2_rot_out: Function,
    fq2_rot_out_relu2_rot_in: Function,
    fq2_k3_small_m4: Function,
    fq2_k3_small_m8: Function,
    fq2_k3_small: Function,
    fq2_k3_p64: Function,
    xp_bucket: Function,
    xp_gather_x: Function,
    xp_act_rot_in: Function,
    xp_w2_out: Function,
    xp_combine_local: Function,
    xp_w2_out_combine: Function,
    xp_fq2_act_rot_in: Function,
    xp_fq2_w2_out: Function,
    xp_fq2_w2_out_combine: Function,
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
    xp_fq2_k2p5_w1_m4: Function,
    xp_fq2_k2p5_w1_m8: Function,
    xp_fq2_k2p5_w1_m16: Function,
    xp_fq2_k2p5_w2_m4: Function,
    xp_fq2_k2p5_w2_m8: Function,
    xp_fq2_k2p5_w2_m16: Function,
    xp_w1_p64: Function,
    xp_w2_p64: Function,
    xp_k3_w1_p64: Function,
    xp_k3_w2_p64: Function,
    xp_fq2_k2p5_w1_p64: Function,
    xp_fq2_k2p5_w2_p64: Function,
    rms_norm_f32_to_bf16: Function,
    pdl: bool = false,

    pub fn load(m_dense: Module, m_moe_dec: Module, m_moe_prefill: Module) !Funcs {
        return .{
            .rot_in = try m_dense.function("nc_exl3_rot_in"),
            .rot_out = try m_dense.function("nc_exl3_rot_out"),
            .rot_out_relu2_rot_in = try m_dense.function("nc_exl3_rot_out_relu2_rot_in"),
            .k4_small_m4 = try m_dense.function("nc_exl3_k4_small_m4"),
            .k4_small_m8 = try m_dense.function("nc_exl3_k4_small_m8"),
            .k4_small = try m_dense.function("nc_exl3_k4_small"),
            .k4_p64 = try m_dense.function("nc_exl3_k4_p64"),
            .k3_small_m4 = try m_dense.function("nc_exl3_k3_small_m4"),
            .k3_small_m8 = try m_dense.function("nc_exl3_k3_small_m8"),
            .k3_small = try m_dense.function("nc_exl3_k3_small"),
            .k3_p64 = try m_dense.function("nc_exl3_k3_p64"),
            .fq2_rot_out = try m_dense.function("nc_fq2_rot_out"),
            .fq2_rot_out_relu2_rot_in = try m_dense.function("nc_fq2_rot_out_relu2_rot_in"),
            .fq2_k3_small_m4 = try m_dense.function("nc_fq2_k3_small_m4"),
            .fq2_k3_small_m8 = try m_dense.function("nc_fq2_k3_small_m8"),
            .fq2_k3_small = try m_dense.function("nc_fq2_k3_small"),
            .fq2_k3_p64 = try m_dense.function("nc_fq2_k3_p64"),
            .xp_bucket = try m_moe_dec.function("nc_xp_exl3_bucket"),
            .xp_gather_x = try m_moe_dec.function("nc_xp_exl3_gather_x"),
            .xp_act_rot_in = try m_moe_dec.function("nc_xp_exl3_act_rot_in"),
            .xp_w2_out = try m_moe_dec.function("nc_xp_exl3_w2_out"),
            .xp_combine_local = try m_moe_dec.function("nc_xp_exl3_combine_local"),
            .xp_w2_out_combine = try m_moe_dec.function("nc_xp_exl3_w2_out_combine"),
            .xp_fq2_act_rot_in = try m_moe_dec.function("nc_xp_fq2_act_rot_in"),
            .xp_fq2_w2_out = try m_moe_dec.function("nc_xp_fq2_w2_out"),
            .xp_fq2_w2_out_combine = try m_moe_dec.function("nc_xp_fq2_w2_out_combine"),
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
            .xp_fq2_k2p5_w1_m4 = try m_moe_dec.function("nc_xp_fq2_k2p5_w1_m4"),
            .xp_fq2_k2p5_w1_m8 = try m_moe_dec.function("nc_xp_fq2_k2p5_w1_m8"),
            .xp_fq2_k2p5_w1_m16 = try m_moe_dec.function("nc_xp_fq2_k2p5_w1_m16"),
            .xp_fq2_k2p5_w2_m4 = try m_moe_dec.function("nc_xp_fq2_k2p5_w2_m4"),
            .xp_fq2_k2p5_w2_m8 = try m_moe_dec.function("nc_xp_fq2_k2p5_w2_m8"),
            .xp_fq2_k2p5_w2_m16 = try m_moe_dec.function("nc_xp_fq2_k2p5_w2_m16"),
            .xp_w1_p64 = try m_moe_prefill.function("nc_xp_exl3_w1_p64"),
            .xp_w2_p64 = try m_moe_prefill.function("nc_xp_exl3_w2_p64"),
            .xp_k3_w1_p64 = try m_moe_prefill.function("nc_xp_exl3_k3_w1_p64"),
            .xp_k3_w2_p64 = try m_moe_prefill.function("nc_xp_exl3_k3_w2_p64"),
            .xp_fq2_k2p5_w1_p64 = try m_moe_prefill.function("nc_xp_fq2_k2p5_w1_p64"),
            .xp_fq2_k2p5_w2_p64 = try m_moe_prefill.function("nc_xp_fq2_k2p5_w2_p64"),
            .rms_norm_f32_to_bf16 = try m_moe_dec.function("nc_rms_norm_f32_to_bf16"),
        };
    }
};

pub const Ops = struct {
    pub fn rotConfig(dim: u32, grid_y: u32, small_batch: bool, pdl: bool) cuda.Config {
        const tiles = @max(dim >> 7, 1);
        return if (small_batch)
            .{ .grid = .{ .x = tiles, .y = grid_y }, .block = .{ .x = 32 }, .pdl = pdl }
        else
            .{ .grid = .{ .x = (tiles + 3) / 4, .y = grid_y }, .block = .{ .x = 128 }, .pdl = pdl };
    }

    pub fn rotIn(f: *const Funcs, s: Stream, x: Ref, suh: Ref, x_rot: Ref, rows: u32, K: u32, x_stride: u32) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(suh.ptr);
        args.add(x_rot.ptr);
        args.add(kt.Exl3RotInArgs{ .rows = rows, .k = K, .x_stride = x_stride });
        try launch(f.rot_in, rotConfig(K, rows, rows <= 16, f.pdl), s, &args);
    }

    pub fn rotOut(f: *const Funcs, s: Stream, sums: Ref, w: Exl3DenseWeight, y: Ref, rows: u32, y_stride: u32, splits: u32) !void {
        const is_fq2 = (w.bits >= 100);
        if (is_fq2 and w.srow.ptr == 0) return error.MissingFq2Srow;
        var args = Args{};
        args.add(sums.ptr);
        if (is_fq2) args.add(w.srow.ptr);
        args.add(w.svh.ptr);
        args.add(y.ptr);
        args.add(kt.Exl3RotOutArgs{ .rows = rows, .n = w.N, .y_stride = y_stride, .splits = splits });
        const fk = if (is_fq2) f.fq2_rot_out else f.rot_out;
        try launch(fk, rotConfig(w.N, rows, rows <= 16, f.pdl), s, &args);
    }

    pub fn rotOutRelu2RotIn(f: *const Funcs, s: Stream, sums: Ref, w1: Exl3DenseWeight, suh_w2: Ref, act_rot: Ref, rows: u32, splits: u32, clamp_scale: f32) !void {
        const is_fq2 = (w1.bits >= 100);
        if (is_fq2 and w1.srow.ptr == 0) return error.MissingFq2Srow;
        var args = Args{};
        args.add(sums.ptr);
        if (is_fq2) args.add(w1.srow.ptr);
        args.add(w1.svh.ptr);
        args.add(suh_w2.ptr);
        args.add(act_rot.ptr);
        args.add(kt.Exl3Relu2RotArgs{ .rows = rows, .n = w1.N, .splits = splits, .clamp_scale = clamp_scale });
        const fk = if (is_fq2) f.fq2_rot_out_relu2_rot_in else f.rot_out_relu2_rot_in;
        try launch(fk, rotConfig(w1.N, rows, rows <= 16, f.pdl), s, &args);
    }

    pub fn chooseSplits(N: u32, K: u32) u32 {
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
        const fn_k = switch (w.bits) {
            103 => if (rows <= 4) f.fq2_k3_small_m4 else if (rows <= 8) f.fq2_k3_small_m8 else f.fq2_k3_small,
            3 => if (rows <= 4) f.k3_small_m4 else if (rows <= 8) f.k3_small_m8 else f.k3_small,
            4 => if (rows <= 4) f.k4_small_m4 else if (rows <= 8) f.k4_small_m8 else f.k4_small,
            else => return error.UnsupportedExl3Bits,
        };
        try launch(fn_k, .{ .grid = .{ .x = w.N >> 5, .y = 1, .z = splits }, .block = .{ .x = 128 }, .pdl = f.pdl }, s, &args);
    }

    fn runMatmulP64(f: *const Funcs, s: Stream, x_rot: Ref, w: Exl3DenseWeight, sums: Ref, rows: u32, splits: u32) !void {
        var args = Args{};
        args.add(x_rot.ptr);
        args.add(w.trellis.ptr);
        args.add(sums.ptr);
        args.add(kt.Exl3DenseArgs{ .rows = rows, .n = w.N, .k = w.K, .splits = splits, .ks = w.ks, .ns = w.ns });
        const fn_k = switch (w.bits) {
            103 => f.fq2_k3_p64,
            3 => f.k3_p64,
            4 => f.k4_p64,
            else => return error.UnsupportedExl3Bits,
        };
        try launch(fn_k, .{ .grid = .{ .x = w.N >> 7, .y = (rows + 63) / 64, .z = splits }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
    }

    const prefill_f32_strip: u32 = 1024;

    /// Dense EXL3 / FITQ 2.0 projection: BF16 X[rows, x_stride] -> BF16 Y[rows, y_stride].
    pub fn dense(k: anytype, s: Stream, x: Ref, w: Exl3DenseWeight, y: Ref, scr: Exl3ScratchRefs, rows: u32, x_stride: u32, y_stride: u32) !void {
        if (rows == 0) return;
        const f = k.exl3Funcs() orelse return error.Exl3KernelsNotLoaded;
        const splits = chooseSplits(w.N, w.K);
        try rotIn(f, s, x, w.suh, scr.x_rot, rows, w.K, x_stride);
        if (rows <= 16) {
            try runMatmulSmall(f, s, scr.x_rot, w, scr.sums, rows, splits);
            try rotOut(f, s, scr.sums, w, y, rows, y_stride, splits);
            return;
        }
        // Bit-exact 64-row EXL3/FITQ2 MMA prefill matching nc_exl3_small_impl K-split and 4-warp reduction order.
        if (rows > 48) {
            const strip = prefill_f32_strip / splits;
            var r0: u32 = 0;
            while (r0 < rows) {
                const chunk = @min(strip, rows - r0);
                try runMatmulP64(f, s, scr.x_rot.at(@as(usize, r0) * w.K * 2), w, scr.sums, chunk, splits);
                try rotOut(f, s, scr.sums, w, y.at(@as(usize, r0) * y_stride * 2), chunk, y_stride, splits);
                r0 += chunk;
            }
            return;
        }
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk = @min(@as(u32, 16), rows - r0);
            try runMatmulSmall(f, s, scr.x_rot.at(@as(usize, r0) * w.K * 2), w, scr.sums, chunk, splits);
            try rotOut(f, s, scr.sums, w, y.at(@as(usize, r0) * y_stride * 2), chunk, y_stride, splits);
            r0 += chunk;
        }
    }

    /// Fused DenseFFN / Shared-Expert EXL3/FITQ2: X -> W1 -> rot_out+clamped_relu2+rot_in -> W2 -> Y.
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
        const sp1 = chooseSplits(w1.N, w1.K);
        const sp2 = chooseSplits(w2.N, w2.K);
        try rotIn(f, s, x, w1.suh, scr.x_rot, rows, w1.K, w1.K);
        if (rows <= 16) {
            try runMatmulSmall(f, s, scr.x_rot, w1, scr.sums, rows, sp1);
            try rotOutRelu2RotIn(f, s, scr.sums, w1, w2.suh, act_rot, rows, sp1, clamp_scale);
            try runMatmulSmall(f, s, act_rot, w2, scr.sums, rows, sp2);
            try rotOut(f, s, scr.sums, w2, y, rows, w2.N, sp2);
            return;
        }
        if (rows > 48) {
            const strip1 = prefill_f32_strip / sp1;
            var r0: u32 = 0;
            while (r0 < rows) {
                const chunk = @min(strip1, rows - r0);
                try runMatmulP64(f, s, scr.x_rot.at(@as(usize, r0) * w1.K * 2), w1, scr.sums, chunk, sp1);
                try rotOutRelu2RotIn(f, s, scr.sums, w1, w2.suh, act_rot.at(@as(usize, r0) * w1.N * 2), chunk, sp1, clamp_scale);
                r0 += chunk;
            }
            const strip2 = prefill_f32_strip / sp2;
            r0 = 0;
            while (r0 < rows) {
                const chunk = @min(strip2, rows - r0);
                try runMatmulP64(f, s, act_rot.at(@as(usize, r0) * w2.K * 2), w2, scr.sums, chunk, sp2);
                try rotOut(f, s, scr.sums, w2, y.at(@as(usize, r0) * w2.N * 2), chunk, w2.N, sp2);
                r0 += chunk;
            }
            return;
        }
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk = @min(@as(u32, 16), rows - r0);
            try runMatmulSmall(f, s, scr.x_rot.at(@as(usize, r0) * w1.K * 2), w1, scr.sums, chunk, sp1);
            try rotOutRelu2RotIn(f, s, scr.sums, w1, w2.suh, act_rot, chunk, sp1, clamp_scale);
            try runMatmulSmall(f, s, act_rot, w2, scr.sums, chunk, sp2);
            try rotOut(f, s, scr.sums, w2, y.at(@as(usize, r0) * w2.N * 2), chunk, w2.N, sp2);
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
            try launch(f.xp_bucket, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
        }

        const is_prefill = (rows > 16);
        if (is_prefill) {
            var args = Args{};
            args.add(scr.x_rot.ptr);
            args.add(scr.bpairs.ptr);
            args.add(scr.bcount.ptr);
            args.add(scr.x_sorted.ptr);
            args.add(ma);
            try launch(f.xp_gather_x, .{ .grid = .{ .x = (pairs + 3) / 4 }, .block = .{ .x = 128 }, .pdl = f.pdl }, s, &args);
        }

        const max_bkt: u32 = if (is_prefill) @min(mw.e_count + pairs / 64 + 16, pairs) else @min(mw.e_count, pairs);
        const is_fq2 = (mw.bits >= 100);

        if (is_prefill) {
            var args = Args{};
            args.add(scr.x_sorted.ptr);
            args.add(tbl.ptr);
            args.add(scr.buckets.ptr);
            args.add(scr.bcount.ptr);
            args.add(scr.act_rot.ptr);
            args.add(ma);
            const fn_w1 = switch (mw.bits) {
                125 => f.xp_fq2_k2p5_w1_p64,
                3 => f.xp_k3_w1_p64,
                4 => f.xp_w1_p64,
                else => return error.UnsupportedExl3Bits,
            };
            try launch(fn_w1, .{ .grid = .{ .x = (max_i + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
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
                const w1_fn = switch (mw.bits) {
                    125 => if (rows <= 4) f.xp_fq2_k2p5_w1_m4 else if (rows <= 8) f.xp_fq2_k2p5_w1_m8 else f.xp_fq2_k2p5_w1_m16,
                    3 => if (rows <= 4) f.xp_k3_w1_m4 else if (rows <= 8) f.xp_k3_w1_m8 else f.xp_k3_w1_m16,
                    4 => if (rows <= 4) f.xp_w1_m4 else if (rows <= 8) f.xp_w1_m8 else f.xp_w1_m16,
                    else => return error.UnsupportedExl3Bits,
                };
                try launch(w1_fn, .{ .grid = .{ .x = max_i >> 5, .y = max_bkt }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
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
                const fn_act = if (is_fq2) f.xp_fq2_act_rot_in else f.xp_act_rot_in;
                try launch(fn_act, rotConfig(max_i, pairs, true, f.pdl), s, &args);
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
                const fn_w2 = switch (mw.bits) {
                    125 => f.xp_fq2_k2p5_w2_p64,
                    3 => f.xp_k3_w2_p64,
                    4 => f.xp_w2_p64,
                    else => return error.UnsupportedExl3Bits,
                };
                try launch(fn_w2, .{ .grid = .{ .x = (latent + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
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
                try launch(f.xp_combine_local, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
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
                const w2_fn = switch (mw.bits) {
                    125 => if (rows <= 4) f.xp_fq2_k2p5_w2_m4 else if (rows <= 8) f.xp_fq2_k2p5_w2_m8 else f.xp_fq2_k2p5_w2_m16,
                    3 => if (rows <= 4) f.xp_k3_w2_m4 else if (rows <= 8) f.xp_k3_w2_m8 else f.xp_k3_w2_m16,
                    4 => if (rows <= 4) f.xp_w2_m4 else if (rows <= 8) f.xp_w2_m8 else f.xp_w2_m16,
                    else => return error.UnsupportedExl3Bits,
                };
                try launch(w2_fn, .{ .grid = .{ .x = latent >> 5, .y = max_bkt }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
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
                const fn_comb = if (is_fq2) f.xp_fq2_w2_out_combine else f.xp_w2_out_combine;
                try launch(fn_comb, .{ .grid = .{ .x = rows, .y = latent >> 7 }, .block = .{ .x = 32 }, .pdl = f.pdl }, s, &args);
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
        try launch(f.rms_norm_f32_to_bf16, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .pdl = f.pdl }, s, &args);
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

test "exl3 chooseSplits preserves baseline 0-ULP K-split grouping across all shapes" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 1), Ops.chooseSplits(12288, 3072));
    try t.expectEqual(@as(u32, 1), Ops.chooseSplits(6144, 4096));
    try t.expectEqual(@as(u32, 1), Ops.chooseSplits(4096, 4096));
    try t.expectEqual(@as(u32, 1), Ops.chooseSplits(5120, 4096));
    try t.expectEqual(@as(u32, 1), Ops.chooseSplits(4096, 128));
    try t.expectEqual(@as(u32, 2), Ops.chooseSplits(3072, 3072));
    try t.expectEqual(@as(u32, 2), Ops.chooseSplits(3072, 12288));
    try t.expectEqual(@as(u32, 2), Ops.chooseSplits(2048, 4096));
    try t.expectEqual(@as(u32, 4), Ops.chooseSplits(768, 3072));
    try t.expectEqual(@as(u32, 2), Ops.chooseSplits(3072, 768));
    try t.expectEqual(@as(u32, 1), Ops.chooseSplits(1024, 128));
}

test "exl3 rotConfig expands small-batch CTA grid and supportsPdl gates sm_90+" {
    const t = std.testing;
    const dec = Ops.rotConfig(4096, 1, true, true);
    try t.expectEqual(@as(u32, 32), dec.grid.x);
    try t.expectEqual(@as(u32, 1), dec.grid.y);
    try t.expectEqual(@as(u32, 32), dec.block.x);
    try t.expect(dec.pdl);

    const pre = Ops.rotConfig(4096, 64, false, false);
    try t.expectEqual(@as(u32, 8), pre.grid.x);
    try t.expectEqual(@as(u32, 64), pre.grid.y);
    try t.expectEqual(@as(u32, 128), pre.block.x);
    try t.expect(!pre.pdl);

    try t.expect(!supportsPdl(80));
    try t.expect(!supportsPdl(89));
    try t.expect(supportsPdl(90));
    try t.expect(supportsPdl(120));
    try t.expect(supportsPdl(121));
}
