//! High-grid decode auxiliary and expert glue kernels (rows <= 64, 0-ULP).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const state = @import("state.zig");
pub const max_rows: u32 = 64;
pub const mlp_post_max_rows: u32 = 16;
pub const combine_8sg_max_rows: u32 = 32;
pub const Ref = state.Ref;
pub const RotInputs = struct {
    su_g: Ref,
    su_u: Ref,
    rot_g: Ref,
    rot_u: Ref,
    signs: bool,
};
pub const CombineOverride = struct { pipeline: mtl.Pipeline, threads: usize };

const GnrArgs = extern struct { sources: u32, rows: u32, has_rot: u32, signs: u32 };
const PostArgs = extern struct { raw_base: u64, width: u32, n_segs: u32, boundary: u32 = 0, pad: u32 = 0 };
const ArArgs = extern struct { sources: u32, queries: u32, rows: u32, pad: u32 = 0 };
const CombineArgs = extern struct { rows: u32, topk: u32, hidden: u32, experts: u32 };

comptime {
    if (@sizeOf(GnrArgs) != 16 or @sizeOf(PostArgs) != 24 or @sizeOf(ArArgs) != 16 or @sizeOf(CombineArgs) != 16)
        @compileError("DecodeAuxW9 ABI drift");
}

pub const Pipelines = struct {
    lib: mtl.Library,
    ar_norm_router_rot: mtl.Pipeline,
    stage_conv_mlp_partial: mtl.Pipeline,
    ar_src: mtl.Pipeline,
    ar_src_bf16: mtl.Pipeline,
    ar_mix: mtl.Pipeline,
    ar_mix_bf16: mtl.Pipeline,
    combine_4sg: mtl.Pipeline,
    combine_8sg: mtl.Pipeline,
    ar_cells: mtl.Buffer,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, src.decode_aux_w9, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        errdefer lib.deinit();
        const ar_norm_router_rot = try initP(device, lib, "tf_ink2_w9_ar_norm_router_rot", 1024);
        errdefer ar_norm_router_rot.deinit();
        const stage_conv_mlp_partial = try initP(device, lib, "tf_ink2_w9_stage_conv_mlp_partial", 32);
        errdefer stage_conv_mlp_partial.deinit();
        const ar_src = try initP(device, lib, "tf_ink2_w9_ar_src", 256);
        errdefer ar_src.deinit();
        const ar_src_bf16 = try initP(device, lib, "tf_ink2_w9_ar_src_bf16", 256);
        errdefer ar_src_bf16.deinit();
        const ar_mix = try initP(device, lib, "tf_ink2_w9_ar_mix", 32);
        errdefer ar_mix.deinit();
        const ar_mix_bf16 = try initP(device, lib, "tf_ink2_w9_ar_mix_bf16", 32);
        errdefer ar_mix_bf16.deinit();
        const combine_4sg = try initP(device, lib, "tf_ink2_w9_combine_4sg", 128);
        errdefer combine_4sg.deinit();
        const combine_8sg = try initP(device, lib, "tf_ink2_w9_combine_8sg", 256);
        errdefer combine_8sg.deinit();
        const ar_cells = try device.buffer(@as(usize, 3) * max_rows * 5 * 8, mtl.ResourceOptions.private);
        errdefer ar_cells.deinit();
        return .{
            .lib = lib,
            .ar_norm_router_rot = ar_norm_router_rot,
            .stage_conv_mlp_partial = stage_conv_mlp_partial,
            .ar_src = ar_src,
            .ar_src_bf16 = ar_src_bf16,
            .ar_mix = ar_mix,
            .ar_mix_bf16 = ar_mix_bf16,
            .combine_4sg = combine_4sg,
            .combine_8sg = combine_8sg,
            .ar_cells = ar_cells,
        };
    }

    pub fn loadIf(device: mtl.Device, on: bool) !?Pipelines {
        if (!on) return null;
        return try load(device);
    }

    pub fn deinit(p: *Pipelines) void {
        p.ar_cells.deinit();
        p.combine_8sg.deinit();
        p.combine_4sg.deinit();
        p.ar_mix_bf16.deinit();
        p.ar_mix.deinit();
        p.ar_src_bf16.deinit();
        p.ar_src.deinit();
        p.stage_conv_mlp_partial.deinit();
        p.ar_norm_router_rot.deinit();
        p.lib.deinit();
        p.* = undefined;
    }

    fn initP(device: mtl.Device, lib: mtl.Library, name: [:0]const u8, min_t: usize) !mtl.Pipeline {
        const pipe = try mtl.Pipeline.init(device, lib, name, false);
        errdefer pipe.deinit();
        if (pipe.maxThreads() < min_t) return error.UnsupportedPipelineShape;
        return pipe;
    }

    pub fn canArMix(rows: usize, n_queries: usize) bool {
        return rows > 0 and rows <= max_rows and (n_queries == 1 or rows <= 8);
    }

    pub fn canMlpPost(rows: usize) bool {
        return rows > 0 and rows <= mlp_post_max_rows;
    }

    pub fn combineFor(p: *const Pipelines, rows: u32) CombineOverride {
        if (rows <= combine_8sg_max_rows) return .{ .pipeline = p.combine_8sg, .threads = 256 };
        return .{ .pipeline = p.combine_4sg, .threads = 128 };
    }

    pub fn encodeArNormRouter(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        blocks: Ref,
        partial: Ref,
        queries: Ref,
        norm_w: Ref,
        r_weight: Ref,
        r_bias: Ref,
        mlp_normed: Ref,
        ids: Ref,
        weights: Ref,
        rot: ?RotInputs,
        sources: u32,
        rows: u32,
    ) void {
        std.debug.assert(rows > 0 and rows <= max_rows and sources > 0 and sources <= 5);
        const dummy = mlp_normed;
        const su_g = if (rot) |r| r.su_g else dummy;
        const su_u = if (rot) |r| r.su_u else dummy;
        const rot_g = if (rot) |r| r.rot_g else dummy;
        const rot_u = if (rot) |r| r.rot_u else dummy;
        e.setPipeline(p.ar_norm_router_rot);
        inline for (.{ blocks, partial, queries, norm_w, r_weight, r_bias, su_g, su_u, mlp_normed, ids, weights, rot_g, rot_u }, 0..) |ref, i|
            e.setBuffer(ref.buf, ref.off, i);
        e.setValue(GnrArgs{ .sources = sources, .rows = rows, .has_rot = @intFromBool(rot != null), .signs = if (rot) |r| @intFromBool(r.signs) else 0 }, 13);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn encodeStageConvMlpPartial(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        segs: Ref,
        weight: Ref,
        raw: Ref,
        partial: Ref,
        p_out: Ref,
        n_segs: usize,
        width: usize,
    ) void {
        std.debug.assert(n_segs > 0 and width == state.hidden);
        e.setPipeline(p.stage_conv_mlp_partial);
        inline for (.{ segs, weight, partial, p_out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(PostArgs{ .raw_base = raw.buf.gpuAddress() + raw.off, .width = @intCast(width), .n_segs = @intCast(n_segs) }, 4);
        e.dispatchGroups(mtl.Size.of(width / 32, n_segs, 1), mtl.Size.of(32, 1, 1));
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
        std.debug.assert(sources > 0 and sources <= 5 and n_queries > 0 and n_queries <= 3 and rows > 0 and rows <= max_rows);
        const cells: Ref = .{ .buf = p.ar_cells, .off = 0 };
        e.setPipeline(if (bf16) p.ar_src_bf16 else p.ar_src);
        inline for (.{ blocks, partial, queries, cells }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(ArArgs{ .sources = sources, .queries = n_queries, .rows = rows }, 4);
        e.dispatchGroups(mtl.Size.of(sources, rows, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(if (bf16) p.ar_mix_bf16 else p.ar_mix);
        inline for (.{ blocks, partial, cells, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(ArArgs{ .sources = sources, .queries = n_queries, .rows = rows }, 4);
        e.dispatchGroups(mtl.Size.of(72, n_queries, rows), mtl.Size.of(32, 1, 1));
    }

    pub fn encodeCombine(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        sums: Ref,
        desc: Ref,
        ids: Ref,
        gammas: Ref,
        out: Ref,
        rows: u32,
        topk: u32,
        hidden: u32,
        experts: u32,
    ) void {
        const ov = p.combineFor(rows);
        e.setPipeline(ov.pipeline);
        inline for (.{ sums, desc, ids, gammas, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(CombineArgs{ .rows = rows, .topk = topk, .hidden = hidden, .experts = experts }, 5);
        e.dispatchGroups(mtl.Size.of(hidden / 128, rows, 1), mtl.Size.of(ov.threads, 1, 1));
    }
};
