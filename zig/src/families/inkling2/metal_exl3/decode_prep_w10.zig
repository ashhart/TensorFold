//! High-grid decode attention prep & Q=3 AR mix (rows <= 64, 0-ULP).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const state = @import("state.zig");
const loop = @import("loop.zig");

pub const max_rows: u32 = 64;
pub const Ref = state.Ref;

const PrepArArgs = extern struct { sources: u32, queries: u32, rows: u32, vec4: u32 = 0 };
const PrepGateArgs = extern struct { sources: u32, queries: u32, rows: u32, m_stride: u32, scratch_stride: u32, pad: u32 = 0 };

comptime {
    if (@sizeOf(PrepArArgs) != 16 or @sizeOf(PrepGateArgs) != 24) @compileError("DecodePrepW10 ABI drift");
}

pub fn canArMix(rows: usize, n_queries: usize) bool {
    return rows > 0 and rows <= max_rows and (n_queries == 1 or n_queries == 3);
}

pub const Pipelines = struct {
    lib: mtl.Library,
    ar_src: mtl.Pipeline,
    ar_src_bf16: mtl.Pipeline,
    ar_mix_q1: mtl.Pipeline,
    ar_mix_q1_bf16: mtl.Pipeline,
    ar_mix_q3: mtl.Pipeline,
    ar_mix_q3_bf16: mtl.Pipeline,
    ar_bf16_norm_par: mtl.Pipeline,
    norm_bf16: mtl.Pipeline,
    ar_mix_gates_par: mtl.Pipeline,
    ar_cells: mtl.Buffer,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, src.decode_prep_w10, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        errdefer lib.deinit();
        const ar_src = try initP(device, lib, "tf_ink2_w10_ar_src", 256);
        errdefer ar_src.deinit();
        const ar_src_bf16 = try initP(device, lib, "tf_ink2_w10_ar_src_bf16", 256);
        errdefer ar_src_bf16.deinit();
        const ar_mix_q1 = try initP(device, lib, "tf_ink2_w10_ar_mix_q1", 32);
        errdefer ar_mix_q1.deinit();
        const ar_mix_q1_bf16 = try initP(device, lib, "tf_ink2_w10_ar_mix_q1_bf16", 32);
        errdefer ar_mix_q1_bf16.deinit();
        const ar_mix_q3 = try initP(device, lib, "tf_ink2_w10_ar_mix_q3", 32);
        errdefer ar_mix_q3.deinit();
        const ar_mix_q3_bf16 = try initP(device, lib, "tf_ink2_w10_ar_mix_q3_bf16", 32);
        errdefer ar_mix_q3_bf16.deinit();
        const ar_bf16_norm_par = try initP(device, lib, "tf_ink2_w10_ar_bf16_norm_par", 1024);
        errdefer ar_bf16_norm_par.deinit();
        const norm_bf16 = try initP(device, lib, "tf_ink2_w10_norm_bf16", 256);
        errdefer norm_bf16.deinit();
        const ar_mix_gates_par = try initP(device, lib, "tf_ink2_w10_ar_mix_gates_par", 1024);
        errdefer ar_mix_gates_par.deinit();
        const ar_cells = try device.buffer(@as(usize, 3) * max_rows * 5 * 8, mtl.ResourceOptions.private);
        errdefer ar_cells.deinit();
        return .{
            .lib = lib,
            .ar_src = ar_src,
            .ar_src_bf16 = ar_src_bf16,
            .ar_mix_q1 = ar_mix_q1,
            .ar_mix_q1_bf16 = ar_mix_q1_bf16,
            .ar_mix_q3 = ar_mix_q3,
            .ar_mix_q3_bf16 = ar_mix_q3_bf16,
            .ar_bf16_norm_par = ar_bf16_norm_par,
            .norm_bf16 = norm_bf16,
            .ar_mix_gates_par = ar_mix_gates_par,
            .ar_cells = ar_cells,
        };
    }

    pub fn loadIf(device: mtl.Device, on: bool) !?Pipelines {
        if (!on) return null;
        return try load(device);
    }

    pub fn deinit(p: *Pipelines) void {
        p.ar_cells.deinit();
        p.ar_mix_gates_par.deinit();
        p.norm_bf16.deinit();
        p.ar_bf16_norm_par.deinit();
        p.ar_mix_q3_bf16.deinit();
        p.ar_mix_q3.deinit();
        p.ar_mix_q1_bf16.deinit();
        p.ar_mix_q1.deinit();
        p.ar_src_bf16.deinit();
        p.ar_src.deinit();
        p.lib.deinit();
        p.* = undefined;
    }

    fn initP(device: mtl.Device, lib: mtl.Library, name: [:0]const u8, min_t: usize) !mtl.Pipeline {
        const pipe = try mtl.Pipeline.init(device, lib, name, false);
        errdefer pipe.deinit();
        if (pipe.maxThreads() < min_t) return error.UnsupportedPipelineShape;
        return pipe;
    }

    pub fn encodeArMix(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        blocks: Ref,
        partial: Ref,
        queries: Ref,
        out: Ref,
        sources: u32,
        n_queries: u32,
        rows: u32,
        bf16: bool,
    ) void {
        std.debug.assert(sources > 0 and sources <= 5 and (n_queries == 1 or n_queries == 3) and rows > 0 and rows <= max_rows);
        const cells: Ref = .{ .buf = p.ar_cells, .off = 0 };
        const use_vec4: u32 = if (rows >= 4) 1 else 0;
        const args = PrepArArgs{ .sources = sources, .queries = n_queries, .rows = rows, .vec4 = use_vec4 };
        e.setPipeline(if (bf16) p.ar_src_bf16 else p.ar_src);
        inline for (.{ blocks, partial, queries, cells }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(sources, rows, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        const mix_pipe = if (n_queries == 3)
            (if (bf16) p.ar_mix_q3_bf16 else p.ar_mix_q3)
        else
            (if (bf16) p.ar_mix_q1_bf16 else p.ar_mix_q1);
        e.setPipeline(mix_pipe);
        inline for (.{ blocks, partial, cells, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(if (use_vec4 != 0) @as(usize, 18) else 72, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn encodeArBf16Norm(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        blocks: Ref,
        partial: Ref,
        queries: Ref,
        nws: [3]Ref,
        outs: [3]Ref,
        sources: u32,
        n_queries: u32,
        rows: u32,
    ) void {
        std.debug.assert(sources > 0 and sources <= 5 and (n_queries == 1 or n_queries == 3) and rows > 0 and rows <= max_rows);
        const args = PrepArArgs{ .sources = sources, .queries = n_queries, .rows = rows };
        e.setPipeline(p.ar_bf16_norm_par);
        inline for (.{ blocks, partial, queries, nws[0], nws[1], nws[2], outs[0], outs[1], outs[2] }, 0..) |ref, i|
            e.setBuffer(ref.buf, ref.off, i);
        e.setValue(args, 9);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn encodeNormBf16(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, nw: Ref, out: Ref, rows: u32) void {
        std.debug.assert(rows > 0 and rows <= max_rows);
        e.setPipeline(p.norm_bf16);
        inline for (.{ x, nw, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(PrepArArgs{ .sources = 1, .queries = 1, .rows = rows }, 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeArMixGates(
        p: *const Pipelines,
        lp: *const loop.Pipelines,
        e: mtl.ComputeEncoder,
        blocks: Ref,
        partial: Ref,
        queries: Ref,
        ar_out: Ref,
        m0: Ref,
        m1: Ref,
        m2: Ref,
        sources: u32,
        n_queries: u32,
        rows: u32,
        m_stride: u32,
    ) void {
        std.debug.assert(sources > 0 and sources <= 5 and (n_queries == 1 or n_queries == 3) and rows > 0 and rows <= max_rows);
        const norm_l = loop.normalizedRef(lp);
        const norm_ref = Ref{ .buf = norm_l.buf, .off = norm_l.off };
        const gate_args = PrepGateArgs{ .sources = sources, .queries = n_queries, .rows = rows, .m_stride = m_stride, .scratch_stride = loop.scratchStride(lp) };
        e.setPipeline(p.ar_mix_gates_par);
        inline for (.{ blocks, partial, queries, m0, m1, m2, ar_out, norm_ref }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(gate_args, 8);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }
};
