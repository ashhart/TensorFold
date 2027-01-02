//! Metal 4 EXL3 (4.0/3.0 bpw mcg) pipelines and dense dispatchers for NemoChonk.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const loader = @import("kernels_load.zig");
const moe_k = @import("kernels_exl3_moe.zig");

pub const Ref = store.Ref;

pub const RotInArgs = extern struct {
    rows: u32,
    k: u32,
    x_stride: u32,
    pad: u32 = 0,
};

pub const RotOutArgs = extern struct {
    rows: u32,
    n: u32,
    y_stride: u32,
    splits: u32,
};

pub const Relu2RotArgs = extern struct {
    rows: u32,
    n: u32,
    splits: u32,
    pad: u32 = 0,
    clamp_scale: f32,
};

pub const DenseArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
    ks: u64,
    ns: u64,
};

pub const Fp16GemmArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    swz: u32,
    tn: u32,
    tm: u32,
    y_stride: u32 = 0,
    pad1: u32 = 0,
    clamp_scale: f32 = 0.0,
    pad2: u32 = 0,
};

pub const ExpertDesc = extern struct {
    w1_trellis: u64,
    w2_trellis: u64,
    w1_svh: u64,
    w2_suh: u64,
    w2_svh: u64,
    active_i: u32,
    padded_i: u32,
    w1_n_stride: u64,
    w2_n_stride: u64,
};

pub const MoeArgs = extern struct {
    rows: u32,
    latent: u32,
    max_inter: u32,
    experts: u32,
    topk: u32,
    bucketed: u32,
    clamp_scale: f32,
    pad: u32 = 0,
};

pub const DenseWeight = struct {
    trellis: Ref,
    suh: Ref,
    svh: Ref,
    srow: ?Ref = null,
    N: u32,
    K: u32,
    ks: u64,
    ns: u64,
    bits: u8 = 4,
};

pub const MoeWeight = struct {
    slab: mtl.Buffer,
    table: mtl.Buffer,
    w1_suh: Ref,
    max_padded_i: u32,
    bits: u8 = 4,
};

pub const ScratchRefs = struct {
    x_rot: Ref,
    sums: Ref,
    deq_w: Ref,
    xp_x_rot: Ref,
    xp_x_sorted: Ref,
    xp_act_rot: Ref,
    xp_out: Ref,
    xp_sums: Ref,
    buckets: Ref,
    bpairs: Ref,
    where: Ref,
    bcount: Ref,
    ind: Ref,
};

pub inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

pub const Pipelines = struct {
    rot_in: mtl.Pipeline,
    rot_out: mtl.Pipeline,
    rot_out_relu2_rot_in: mtl.Pipeline,
    fq2_rot_out: mtl.Pipeline,
    fq2_rot_out_relu2_rot_in: mtl.Pipeline,
    k4_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k4_sk4_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k4_deq_f16: ?mtl.Pipeline = null,
    k3_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k3_sk4_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k3_deq_f16: ?mtl.Pipeline = null,
    fq2_k3_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    fq2_k3_sk4_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    fq2_k3_deq_f16: ?mtl.Pipeline = null,
    fp16_gemm_out: ?mtl.Pipeline = null,
    fp16_gemm_relu2_rot: ?mtl.Pipeline = null,
    fq2_fp16_gemm_out: ?mtl.Pipeline = null,
    fq2_fp16_gemm_relu2_rot: ?mtl.Pipeline = null,

    xp_bucket: mtl.Pipeline,
    xp_gather_x: mtl.Pipeline,
    xp_w2_out: mtl.Pipeline,
    xp_fq2_w2_out: mtl.Pipeline,
    xp_combine_norm_bf16: mtl.Pipeline,
    xp_w1_act_m1: ?mtl.Pipeline = null,
    xp_w1_act_m8: ?mtl.Pipeline = null,
    xp_w1_act_m16: ?mtl.Pipeline = null,
    xp_w1_act_m32: ?mtl.Pipeline = null,
    xp_w1_p128_act: ?mtl.Pipeline = null,
    xp_w2_m1: ?mtl.Pipeline = null,
    xp_w2_m8: ?mtl.Pipeline = null,
    xp_w2_m16: ?mtl.Pipeline = null,
    xp_w2_m32: ?mtl.Pipeline = null,
    xp_w2_p128_out: ?mtl.Pipeline = null,
    xp_k3_w1_act_m1: ?mtl.Pipeline = null,
    xp_k3_w1_act_m8: ?mtl.Pipeline = null,
    xp_k3_w1_act_m16: ?mtl.Pipeline = null,
    xp_k3_w1_act_m32: ?mtl.Pipeline = null,
    xp_k3_w1_p128_act: ?mtl.Pipeline = null,
    xp_k3_w2_m1: ?mtl.Pipeline = null,
    xp_k3_w2_m8: ?mtl.Pipeline = null,
    xp_k3_w2_m16: ?mtl.Pipeline = null,
    xp_k3_w2_m32: ?mtl.Pipeline = null,
    xp_k3_w2_p128_out: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_act_m1: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_act_m8: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_act_m16: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_act_m32: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_p128_act: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_m1: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_m8: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_m16: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_m32: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_p128_out: ?mtl.Pipeline = null,

    const required_specs = .{
        .{ "rot_in", "nc_exl3_rot_in" },
        .{ "rot_out", "nc_exl3_rot_out" },
        .{ "rot_out_relu2_rot_in", "nc_exl3_rot_out_relu2_rot_in" },
        .{ "fq2_rot_out", "nc_fq2_rot_out" },
        .{ "fq2_rot_out_relu2_rot_in", "nc_fq2_rot_out_relu2_rot_in" },
        .{ "xp_bucket", "nc_xp_exl3_bucket" },
        .{ "xp_gather_x", "nc_xp_exl3_gather_x" },
        .{ "xp_w2_out", "nc_xp_exl3_w2_out" },
        .{ "xp_fq2_w2_out", "nc_xp_fq2_w2_out" },
        .{ "xp_combine_norm_bf16", "nc_xp_exl3_combine_norm_bf16" },
    };

    pub fn loadRequired(comptime PipelineT: type, device: anytype, lib: anytype) ![required_specs.len]PipelineT {
        var out: [required_specs.len]PipelineT = undefined;
        var built: usize = 0;
        errdefer for (out[0..built]) |pl| pl.deinit();
        inline for (required_specs, 0..) |spec, i| {
            out[i] = try PipelineT.init(device, lib, spec[1], false);
            built += 1;
        }
        return out;
    }

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        const req = try loadRequired(mtl.Pipeline, device, lib);
        var p = Pipelines{
            .rot_in = req[0],
            .rot_out = req[1],
            .rot_out_relu2_rot_in = req[2],
            .fq2_rot_out = req[3],
            .fq2_rot_out_relu2_rot_in = req[4],
            .xp_bucket = req[5],
            .xp_gather_x = req[6],
            .xp_w2_out = req[7],
            .xp_fq2_w2_out = req[8],
            .xp_combine_norm_bf16 = req[9],
        };
        const m_names = [_][]const u8{ "nc_exl3_k4_m1", "nc_exl3_k4_m2", "nc_exl3_k4_m4", "nc_exl3_k4_m8", "nc_exl3_k4_m16", "nc_exl3_k4_m32" };
        const sk_names = [_][]const u8{ "nc_exl3_k4_sk4_m1", "nc_exl3_k4_sk4_m2", "nc_exl3_k4_sk4_m4", "nc_exl3_k4_sk4_m8", "nc_exl3_k4_sk4_m16", "nc_exl3_k4_sk4_m32" };
        const m3_names = [_][]const u8{ "nc_exl3_k3_m1", "nc_exl3_k3_m2", "nc_exl3_k3_m4", "nc_exl3_k3_m8", "nc_exl3_k3_m16", "nc_exl3_k3_m32" };
        const sk3_names = [_][]const u8{ "nc_exl3_k3_sk4_m1", "nc_exl3_k3_sk4_m2", "nc_exl3_k3_sk4_m4", "nc_exl3_k3_sk4_m8", "nc_exl3_k3_sk4_m16", "nc_exl3_k3_sk4_m32" };
        const fq3_names = [_][]const u8{ "nc_fq2_k3_m1", "nc_fq2_k3_m2", "nc_fq2_k3_m4", "nc_fq2_k3_m8", "nc_fq2_k3_m16", "nc_fq2_k3_m32" };
        const fq3_sk_names = [_][]const u8{ "nc_fq2_k3_sk4_m1", "nc_fq2_k3_sk4_m2", "nc_fq2_k3_sk4_m4", "nc_fq2_k3_sk4_m8", "nc_fq2_k3_sk4_m16", "nc_fq2_k3_sk4_m32" };
        for (0..6) |i| {
            p.k4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, m_names[i]);
            p.k4_sk4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, sk_names[i]);
            p.k3_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, m3_names[i]);
            p.k3_sk4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, sk3_names[i]);
            p.fq2_k3_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, fq3_names[i]);
            p.fq2_k3_sk4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, fq3_sk_names[i]);
        }
        p.k4_deq_f16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_k4_deq_f16");
        p.k3_deq_f16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_k3_deq_f16");
        p.fq2_k3_deq_f16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_fq2_k3_deq_f16");
        p.fp16_gemm_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_fp16_gemm_out");
        p.fp16_gemm_relu2_rot = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_fp16_gemm_relu2_rot");
        p.fq2_fp16_gemm_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_fq2_fp16_gemm_out");
        p.fq2_fp16_gemm_relu2_rot = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_fq2_fp16_gemm_relu2_rot");

        p.xp_w1_act_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_act_m1");
        p.xp_w1_act_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_act_m8");
        p.xp_w1_act_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_act_m16");
        p.xp_w1_act_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_act_m32");
        p.xp_w1_p128_act = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_p128_act");
        p.xp_w2_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m1");
        p.xp_w2_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m8");
        p.xp_w2_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m16");
        p.xp_w2_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m32");
        p.xp_w2_p128_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_p128_out");

        p.xp_k3_w1_act_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_act_m1");
        p.xp_k3_w1_act_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_act_m8");
        p.xp_k3_w1_act_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_act_m16");
        p.xp_k3_w1_act_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_act_m32");
        p.xp_k3_w1_p128_act = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_p128_act");
        p.xp_k3_w2_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_m1");
        p.xp_k3_w2_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_m8");
        p.xp_k3_w2_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_m16");
        p.xp_k3_w2_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_m32");
        p.xp_k3_w2_p128_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_p128_out");

        p.xp_fq2_k2p5_w1_act_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_act_m1");
        p.xp_fq2_k2p5_w1_act_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_act_m8");
        p.xp_fq2_k2p5_w1_act_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_act_m16");
        p.xp_fq2_k2p5_w1_act_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_act_m32");
        p.xp_fq2_k2p5_w1_p128_act = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_p128_act");
        p.xp_fq2_k2p5_w2_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_m1");
        p.xp_fq2_k2p5_w2_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_m8");
        p.xp_fq2_k2p5_w2_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_m16");
        p.xp_fq2_k2p5_w2_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_m32");
        p.xp_fq2_k2p5_w2_p128_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_p128_out");
        return p;
    }

    /// True only when every Metal 4 NAX EXL3 dense and routed MoE pipeline compiled cleanly.
    pub fn hasNax(p: *const Pipelines) bool {
        inline for (@typeInfo(Pipelines).@"struct".field_names, @typeInfo(Pipelines).@"struct".field_types) |f, T| {
            if (T == ?mtl.Pipeline) if (@field(p, f) == null) return false;
            if (T == [6]?mtl.Pipeline) for (@field(p, f)) |opt| if (opt == null) return false;
        }
        return true;
    }

    pub fn deinit(p: *Pipelines) void {
        inline for (@typeInfo(Pipelines).@"struct".field_names, @typeInfo(Pipelines).@"struct".field_types) |f, T| {
            if (T == mtl.Pipeline) @field(p, f).deinit();
            if (T == ?mtl.Pipeline) if (@field(p, f)) |pl| pl.deinit();
            if (T == [6]?mtl.Pipeline) for (@field(p, f)) |opt| if (opt) |pl| pl.deinit();
        }
    }

    fn rowBucket(rows: u32) usize {
        if (rows <= 1) return 0;
        if (rows <= 2) return 1;
        if (rows <= 4) return 2;
        if (rows <= 8) return 3;
        if (rows <= 16) return 4;
        return 5;
    }

    pub fn useSk4(n: u32, k: u32) bool {
        return n <= 8192 and (k % 512 == 0) and k >= 2048;
    }

    fn encodeMatmulSmall(p: *const Pipelines, e: mtl.ComputeEncoder, x_rot: Ref, w: DenseWeight, sums: Ref, rows: u32) u32 {
        const rb = rowBucket(rows);
        const da = DenseArgs{ .rows = rows, .n = w.N, .k = w.K, .ks = w.ks, .ns = w.ns };
        if (useSk4(w.N, w.K)) {
            const pl = switch (w.bits) {
                103 => p.fq2_k3_sk4_m[rb].?,
                3 => p.k3_sk4_m[rb].?,
                else => p.k4_sk4_m[rb].?,
            };
            e.setPipeline(pl);
            e.setBuffer(x_rot.buf, x_rot.off, 0);
            e.setBuffer(w.trellis.buf, w.trellis.off, 1);
            e.setBuffer(sums.buf, sums.off, 2);
            e.setValue(da, 3);
            e.dispatchGroups(mtl.Size.of(w.N / 32, 1, 4), mtl.Size.of(256, 1, 1));
            return 4;
        }
        const pl = switch (w.bits) {
            103 => p.fq2_k3_m[rb].?,
            3 => p.k3_m[rb].?,
            else => p.k4_m[rb].?,
        };
        e.setPipeline(pl);
        e.setBuffer(x_rot.buf, x_rot.off, 0);
        e.setBuffer(w.trellis.buf, w.trellis.off, 1);
        e.setBuffer(sums.buf, sums.off, 2);
        e.setValue(da, 3);
        e.dispatchGroups(mtl.Size.of(w.N / 32, 1, 1), mtl.Size.of(256, 1, 1));
        return 1;
    }

    pub fn encodeRotIn(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, suh: Ref, dst: Ref, rows: u32, k: u32, x_stride: u32) void {
        e.setPipeline(p.rot_in);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(suh.buf, suh.off, 1);
        e.setBuffer(dst.buf, dst.off, 2);
        e.setValue(RotInArgs{ .rows = rows, .k = k, .x_stride = x_stride }, 3);
        e.dispatchGroups(mtl.Size.of((k / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn encodeRotOut(p: *const Pipelines, e: mtl.ComputeEncoder, sums: Ref, svh: Ref, y: Ref, rows: u32, n: u32, y_stride: u32, splits: u32) void {
        e.setPipeline(p.rot_out);
        e.setBuffer(sums.buf, sums.off, 0);
        e.setBuffer(svh.buf, svh.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(RotOutArgs{ .rows = rows, .n = n, .y_stride = y_stride, .splits = splits }, 3);
        e.dispatchGroups(mtl.Size.of((n / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn encodeRotOutW(p: *const Pipelines, e: mtl.ComputeEncoder, sums: Ref, w: DenseWeight, y: Ref, rows: u32, y_stride: u32, splits: u32) void {
        if (w.bits >= 100) {
            const sr = w.srow.?;
            e.setPipeline(p.fq2_rot_out);
            e.setBuffer(sums.buf, sums.off, 0);
            e.setBuffer(sr.buf, sr.off, 1);
            e.setBuffer(w.svh.buf, w.svh.off, 2);
            e.setBuffer(y.buf, y.off, 3);
            e.setValue(RotOutArgs{ .rows = rows, .n = w.N, .y_stride = y_stride, .splits = splits }, 4);
            e.dispatchGroups(mtl.Size.of((w.N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        p.encodeRotOut(e, sums, w.svh, y, rows, w.N, y_stride, splits);
    }

    fn prefillGrid(rows: u32, n: u32) struct { tn: u32, tm: u32, mb_log: u32, nb_log: u32, gx: u32, gy: u32 } {
        const tn: u32 = (n + 127) / 128;
        const tm: u32 = (rows + 63) / 64;
        const mb_log: u32 = if (tm >= 16) 4 else if (tm >= 8) 3 else if (tm >= 4) 2 else if (tm >= 2) 1 else 0;
        const nb_log: u32 = if (tn >= 8) 3 else if (tn >= 4) 2 else if (tn >= 2) 1 else 0;
        const mb: u32 = @as(u32, 1) << @intCast(mb_log);
        const nb: u32 = @as(u32, 1) << @intCast(nb_log);
        const n_blocks: u32 = (tn + nb - 1) >> @intCast(nb_log);
        const m_blocks: u32 = (tm + mb - 1) >> @intCast(mb_log);
        return .{ .tn = tn, .tm = tm, .mb_log = mb_log, .nb_log = nb_log, .gx = n_blocks << @intCast(mb_log + nb_log), .gy = m_blocks };
    }

    pub fn encodeDeqF16(p: *const Pipelines, e: mtl.ComputeEncoder, w: DenseWeight, deq_w: Ref) void {
        const da = DenseArgs{ .rows = 0, .n = w.N, .k = w.K, .ks = w.ks, .ns = w.ns };
        const pl = switch (w.bits) {
            103 => p.fq2_k3_deq_f16.?,
            3 => p.k3_deq_f16.?,
            else => p.k4_deq_f16.?,
        };
        e.setPipeline(pl);
        e.setBuffer(w.trellis.buf, w.trellis.off, 0);
        e.setBuffer(deq_w.buf, deq_w.off, 1);
        e.setValue(da, 2);
        e.dispatchGroups(mtl.Size.of(w.N / 32, (w.K / 16 + 3) / 4, 1), mtl.Size.of(128, 1, 1));
    }

    /// Wave 0 for dense EXL3: rot_in || deq_f16 (prefill rows > 32) in parallel before 1 sync.
    pub fn encodePrep(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, rows: u32, x_stride: u32, sr: ScratchRefs) void {
        p.encodeRotIn(e, x, w.suh, sr.x_rot, rows, w.K, x_stride);
        if (rows > 32) p.encodeDeqF16(e, w, sr.deq_w);
    }

    fn encodePrefillOut(p: *const Pipelines, e: mtl.ComputeEncoder, x_rot: Ref, w: DenseWeight, y: Ref, rows: u32, y_stride: u32, deq_w: Ref) void {
        const g = prefillGrid(rows, w.N);
        const ga = Fp16GemmArgs{
            .rows = rows,
            .n = w.N,
            .k = w.K,
            .swz = g.mb_log,
            .tn = g.tn,
            .tm = g.tm,
            .y_stride = y_stride,
            .pad1 = g.nb_log,
            .pad2 = if (useSk4(w.N, w.K)) 1 else 0,
        };
        if (w.bits >= 100) {
            const sr = w.srow.?;
            e.setPipeline(p.fq2_fp16_gemm_out.?);
            e.setBuffer(x_rot.buf, x_rot.off, 0);
            e.setBuffer(deq_w.buf, deq_w.off, 1);
            e.setBuffer(sr.buf, sr.off, 2);
            e.setBuffer(w.svh.buf, w.svh.off, 3);
            e.setBuffer(y.buf, y.off, 4);
            e.setValue(ga, 5);
        } else {
            e.setPipeline(p.fp16_gemm_out.?);
            e.setBuffer(x_rot.buf, x_rot.off, 0);
            e.setBuffer(deq_w.buf, deq_w.off, 1);
            e.setBuffer(w.svh.buf, w.svh.off, 2);
            e.setBuffer(y.buf, y.off, 3);
            e.setValue(ga, 4);
        }
        e.dispatchGroups(mtl.Size.of(g.gx, g.gy, 1), mtl.Size.of(256, 1, 1));
    }

    /// Launch matmul body after encodePrep + sync (returns 0 on fused prefill, splits on decode).
    pub fn denseBody(p: *const Pipelines, e: mtl.ComputeEncoder, w: DenseWeight, y: Ref, rows: u32, y_stride: u32, sr: ScratchRefs) u32 {
        if (rows > 32) {
            p.encodePrefillOut(e, sr.x_rot, w, y, rows, y_stride, sr.deq_w);
            return 0;
        }
        return p.encodeMatmulSmall(e, sr.x_rot, w, sr.sums, rows);
    }

    pub fn dense(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, y: Ref, rows: u32, x_stride: u32, y_stride: u32, sr: ScratchRefs) void {
        p.encodePrep(e, x, w, rows, x_stride, sr);
        sync(e);
        const splits = p.denseBody(e, w, y, rows, y_stride, sr);
        if (splits == 0) return;
        sync(e);
        p.encodeRotOutW(e, sr.sums, w, y, rows, y_stride, splits);
    }

    /// Launch W1 matmul body after encodePrep + sync (returns 0 on fused prefill, splits on decode).
    pub fn denseFfnW1Body(p: *const Pipelines, e: mtl.ComputeEncoder, w1: DenseWeight, w2: DenseWeight, rows: u32, clamp_scale: f32, sr: ScratchRefs) u32 {
        if (rows > 32) {
            const g = prefillGrid(rows, w1.N);
            const ga = Fp16GemmArgs{
                .rows = rows,
                .n = w1.N,
                .k = w1.K,
                .swz = g.mb_log,
                .tn = g.tn,
                .tm = g.tm,
                .pad1 = g.nb_log,
                .clamp_scale = clamp_scale,
                .pad2 = if (useSk4(w1.N, w1.K)) 1 else 0,
            };
            if (w1.bits >= 100) {
                const srow = w1.srow.?;
                e.setPipeline(p.fq2_fp16_gemm_relu2_rot.?);
                e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 0);
                e.setBuffer(sr.deq_w.buf, sr.deq_w.off, 1);
                e.setBuffer(srow.buf, srow.off, 2);
                e.setBuffer(w1.svh.buf, w1.svh.off, 3);
                e.setBuffer(w2.suh.buf, w2.suh.off, 4);
                e.setBuffer(sr.sums.buf, sr.sums.off, 5);
                e.setValue(ga, 6);
            } else {
                e.setPipeline(p.fp16_gemm_relu2_rot.?);
                e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 0);
                e.setBuffer(sr.deq_w.buf, sr.deq_w.off, 1);
                e.setBuffer(w1.svh.buf, w1.svh.off, 2);
                e.setBuffer(w2.suh.buf, w2.suh.off, 3);
                e.setBuffer(sr.sums.buf, sr.sums.off, 4);
                e.setValue(ga, 5);
            }
            e.dispatchGroups(mtl.Size.of(g.gx, g.gy, 1), mtl.Size.of(256, 1, 1));
            return 0;
        }
        return p.encodeMatmulSmall(e, sr.x_rot, w1, sr.sums, rows);
    }

    pub fn denseFfnW1Tail(p: *const Pipelines, e: mtl.ComputeEncoder, w1: DenseWeight, w2: DenseWeight, rows: u32, splits: u32, clamp_scale: f32, sr: ScratchRefs) void {
        if (w1.bits >= 100) {
            const srow = w1.srow.?;
            e.setPipeline(p.fq2_rot_out_relu2_rot_in);
            e.setBuffer(sr.sums.buf, sr.sums.off, 0);
            e.setBuffer(srow.buf, srow.off, 1);
            e.setBuffer(w1.svh.buf, w1.svh.off, 2);
            e.setBuffer(w2.suh.buf, w2.suh.off, 3);
            e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 4);
            e.setValue(Relu2RotArgs{ .rows = rows, .n = w1.N, .splits = splits, .clamp_scale = clamp_scale }, 5);
            e.dispatchGroups(mtl.Size.of((w1.N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        e.setPipeline(p.rot_out_relu2_rot_in);
        e.setBuffer(sr.sums.buf, sr.sums.off, 0);
        e.setBuffer(w1.svh.buf, w1.svh.off, 1);
        e.setBuffer(w2.suh.buf, w2.suh.off, 2);
        e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 3);
        e.setValue(Relu2RotArgs{ .rows = rows, .n = w1.N, .splits = splits, .clamp_scale = clamp_scale }, 4);
        e.dispatchGroups(mtl.Size.of((w1.N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
    }

    /// Stage 1 of split FFN: (rot_in || deq_f16) -> W1 -> fused rot_out + clamped_relu2 + W2 rot_in.
    pub fn denseFfnW1(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w1: DenseWeight, w2: DenseWeight, rows: u32, clamp_scale: f32, sr: ScratchRefs) void {
        p.encodePrep(e, x, w1, rows, w1.K, sr);
        sync(e);
        const s1 = p.denseFfnW1Body(e, w1, w2, rows, clamp_scale, sr);
        if (s1 == 0) return;
        sync(e);
        p.denseFfnW1Tail(e, w1, w2, rows, s1, clamp_scale, sr);
    }

    /// Launch W2 matmul body (caller must call encodeDeqF16 + sync on prefill).
    pub fn denseFfnW2Body(p: *const Pipelines, e: mtl.ComputeEncoder, w2: DenseWeight, y: Ref, rows: u32, sr: ScratchRefs) u32 {
        if (rows > 32) {
            p.encodePrefillOut(e, sr.sums, w2, y, rows, w2.N, sr.deq_w);
            return 0;
        }
        return p.encodeMatmulSmall(e, sr.x_rot, w2, sr.sums, rows);
    }

    /// Stage 2 of split FFN: W2(act_rot) -> rot_out -> y.
    pub fn denseFfnW2(p: *const Pipelines, e: mtl.ComputeEncoder, w2: DenseWeight, y: Ref, rows: u32, sr: ScratchRefs) void {
        if (rows > 32) {
            p.encodeDeqF16(e, w2, sr.deq_w);
            sync(e);
        }
        const s2 = p.denseFfnW2Body(e, w2, y, rows, sr);
        if (s2 == 0) return;
        sync(e);
        p.encodeRotOutW(e, sr.sums, w2, y, rows, w2.N, s2);
    }

    /// Fused W1 -> clamped_relu2 -> W2 (eliminates intermediate BF16 DRAM round-trip).
    pub fn denseFfn(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w1: DenseWeight, w2: DenseWeight, y: Ref, rows: u32, clamp_scale: f32, sr: ScratchRefs) void {
        p.denseFfnW1(e, x, w1, w2, rows, clamp_scale, sr);
        sync(e);
        p.denseFfnW2(e, w2, y, rows, sr);
    }

    pub const routedRotIn = moe_k.routedRotIn;
    pub const routedBucket = moe_k.routedBucket;
    pub const routedGather = moe_k.routedGather;
    pub const routedW1 = moe_k.routedW1;
    pub const routedW2 = moe_k.routedW2;
    pub const routedW2Out = moe_k.routedW2Out;
    pub const routedCombineBf16 = moe_k.routedCombineBf16;
    pub const routedOutCombine = moe_k.routedOutCombine;
};

test "exl3 Metal ABI struct sizes match exl3_common.h" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(RotInArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(RotOutArgs));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(Relu2RotArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DenseArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Fp16GemmArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(ExpertDesc));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(MoeArgs));
}
