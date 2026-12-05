//! Inkling 2 Mini glue on Metal: the production shader and its real encoder dispatches.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");
pub const plan = @import("glue_plan.zig");

pub const hidden: u32 = 2304;
pub const experts: u32 = 128;
pub const intermediate: u32 = 1152;
pub const top: u32 = 8;
pub const max_rows: u32 = 4096;
pub const Ref = @import("inkling2_metal_ref").Ref;
const unit = mtl.Size.of(32, 1, 1);

pub const LoadOpts = struct {
    fuse_ungated_norm: bool = false,
    kv_conv_pair: bool = false,
};

pub const Pipelines = struct {
    embed_norm: mtl.Pipeline,
    embed_norm_fp8: mtl.Pipeline,
    embed_norm_quant: mtl.Pipeline,
    ar: mtl.Pipeline,
    ar_bf16: mtl.Pipeline,
    conv_static: mtl.Pipeline,
    conv_dynamic: mtl.Pipeline,
    conv_dynamic_segs: mtl.Pipeline,
    router: mtl.Pipeline,
    router_scores: mtl.Pipeline,
    router_pick: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    logits: mtl.Pipeline,
    logits_finish: mtl.Pipeline,
    argmax: mtl.Pipeline,
    expert_pick: mtl.Pipeline,
    expert_combine: mtl.Pipeline,
    norm_bf16: ?mtl.Pipeline = null,
    ar_norm_reg: ?mtl.Pipeline = null,
    ar_bf16_norm_reg: ?mtl.Pipeline = null,
    attn_partial_ar_norm: ?mtl.Pipeline = null,
    mlp_partial_ar_norm: ?mtl.Pipeline = null,
    kv_conv_static: ?mtl.Pipeline = null,
    kv_conv_dynamic: ?mtl.Pipeline = null,
    kv_conv_dynamic_segs: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadWith(device, .{});
    }
    pub fn loadWith(device: mtl.Device, opts: LoadOpts) !Pipelines {
        return loadSourceWith(device, sources.glue, opts);
    }
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        return loadSourceWith(device, text, .{});
    }
    pub fn loadSourceWith(device: mtl.Device, text: []const u8, opts: LoadOpts) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [17]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for ([_][]const u8{
            "tf_inkling2_embed_norm",
            "tf_inkling2_embed_norm_fp8",
            "tf_inkling2_embed_norm_quant",
            "tf_inkling2_ar",
            "tf_inkling2_ar_bf16",
            "tf_inkling2_conv_static",
            "tf_inkling2_conv_dynamic",
            "tf_inkling2_conv_dynamic_segs",
            "tf_inkling2_router",
            "tf_inkling2_router_scores",
            "tf_inkling2_router_pick",
            "tf_inkling2_swiglu",
            "tf_inkling2_logits",
            "tf_inkling2_logits_finish",
            "tf_inkling2_reduce_argmax",
            "tf_inkling2_expert_pick",
            "tf_inkling2_expert_combine",
        }, &pipes) |name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        var out: Pipelines = .{
            .embed_norm = pipes[0],
            .embed_norm_fp8 = pipes[1],
            .embed_norm_quant = pipes[2],
            .ar = pipes[3],
            .ar_bf16 = pipes[4],
            .conv_static = pipes[5],
            .conv_dynamic = pipes[6],
            .conv_dynamic_segs = pipes[7],
            .router = pipes[8],
            .router_scores = pipes[9],
            .router_pick = pipes[10],
            .swiglu = pipes[11],
            .logits = pipes[12],
            .logits_finish = pipes[13],
            .argmax = pipes[14],
            .expert_pick = pipes[15],
            .expert_combine = pipes[16],
        };
        errdefer out.deinitOptionals();
        if (opts.fuse_ungated_norm) {
            const nlib = try mtl.Library.fromSource(device, sources.glue_norm, mtl.CompileOptions.mlx());
            defer nlib.deinit();
            out.norm_bf16 = try mtl.Pipeline.init(device, nlib, "tf_inkling2_norm_bf16", false);
            out.ar_norm_reg = try mtl.Pipeline.init(device, nlib, "tf_inkling2_ar_norm_reg", false);
            out.ar_bf16_norm_reg = try mtl.Pipeline.init(device, nlib, "tf_inkling2_ar_bf16_norm_reg", false);
            out.attn_partial_ar_norm = try mtl.Pipeline.init(device, nlib, "tf_inkling2_attn_partial_ar_norm", false);
            out.mlp_partial_ar_norm = try mtl.Pipeline.init(device, nlib, "tf_inkling2_mlp_partial_ar_norm", false);
            inline for (.{ out.norm_bf16.?, out.ar_norm_reg.?, out.ar_bf16_norm_reg.?, out.attn_partial_ar_norm.?, out.mlp_partial_ar_norm.? }) |pipe| {
                if (pipe.maxThreads() < 256) return error.GlueThreads;
            }
        }
        if (opts.kv_conv_pair) {
            const klib = try mtl.Library.fromSource(device, sources.glue_kv_conv, mtl.CompileOptions.mlx());
            defer klib.deinit();
            out.kv_conv_static = try mtl.Pipeline.init(device, klib, "tf_inkling2_kv_conv_static", false);
            out.kv_conv_dynamic = try mtl.Pipeline.init(device, klib, "tf_inkling2_kv_conv_dynamic", false);
            out.kv_conv_dynamic_segs = try mtl.Pipeline.init(device, klib, "tf_inkling2_kv_conv_dynamic_segs", false);
            inline for (.{ out.kv_conv_static.?, out.kv_conv_dynamic.?, out.kv_conv_dynamic_segs.? }) |pipe| {
                if (pipe.maxThreads() < 32) return error.GlueThreads;
            }
        }
        return out;
    }
    fn deinitOptionals(p: *Pipelines) void {
        inline for (.{ "kv_conv_dynamic_segs", "kv_conv_dynamic", "kv_conv_static", "mlp_partial_ar_norm", "attn_partial_ar_norm", "ar_bf16_norm_reg", "ar_norm_reg", "norm_bf16" }) |name| {
            if (@field(p, name)) |pipe| {
                pipe.deinit();
                @field(p, name) = null;
            }
        }
    }
    pub fn deinit(p: *Pipelines) void {
        p.deinitOptionals();
        inline for (.{ "embed_norm", "embed_norm_fp8", "embed_norm_quant", "ar", "ar_bf16", "conv_static", "conv_dynamic", "conv_dynamic_segs", "router", "router_scores", "router_pick", "swiglu", "logits", "logits_finish", "argmax", "expert_pick", "expert_combine" }) |name| {
            @field(p, name).deinit();
        }
    }
};

const EmbedArgs = extern struct { rows: u32 };
pub fn embedNorm(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, table: Ref, weight: Ref, out: Ref, rows: u32) void {
    std.debug.assert(rows > 0);
    e.setPipeline(p.embed_norm);
    inline for (.{ ids, table, weight, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(EmbedArgs{ .rows = rows }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub const Fp8Scale = struct { ref: Ref, stride: u32, dtype: u32, row_div: u32 };
const EmbedFp8Args = extern struct { rows: u32, scale_stride: u32, scale_dtype: u32, scale_row_div: u32 };

/// Block-FP8 e4m3 embedding lookup and RMSNorm on the fly, keeping embed weights packed in Metal.
pub fn embedNormFp8(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, table: Ref, scale: Fp8Scale, weight: Ref, out: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and (scale.row_div == 1 or scale.row_div == 128));
    e.setPipeline(p.embed_norm_fp8);
    inline for (.{ ids, table, scale.ref, weight, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(EmbedFp8Args{ .rows = rows, .scale_stride = scale.stride, .scale_dtype = scale.dtype, .scale_row_div = scale.row_div }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub const EmbedQuant = struct { aux0: Ref, aux1: Ref, mode: u32, halves: u32, codebook: u32, global: f32 };
const EmbedQuantArgs = extern struct { rows: u32, mode: u32, halves: u32, codebook: u32, global: f32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };

/// ModelOpt NVFP4 (mode=0) or row-local EXL3 (mode=1) embedding lookup and RMSNorm on the fly.
pub fn embedNormQuant(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, table: Ref, q: EmbedQuant, weight: Ref, out: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and q.mode <= 1);
    e.setPipeline(p.embed_norm_quant);
    inline for (.{ ids, table, q.aux0, q.aux1, weight, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(EmbedQuantArgs{ .rows = rows, .mode = q.mode, .halves = q.halves, .codebook = q.codebook, .global = q.global }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn embedNormMaybeFp8(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, table: Ref, scale: ?Fp8Scale, weight: Ref, out: Ref, rows: u32) void {
    if (scale) |sc| return embedNormFp8(p, e, ids, table, sc, weight, out, rows);
    embedNorm(p, e, ids, table, weight, out, rows);
}

const ARArgs = extern struct { sources: u32, queries: u32, rows: u32 };
fn arDispatch(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, out: Ref, sources_: u32, queries_: u32, rows: u32) void {
    std.debug.assert(sources_ > 0 and sources_ <= 5 and queries_ > 0 and queries_ <= 3 and rows > 0);
    e.setPipeline(pipe);
    inline for (.{ blocks, partial, queries, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ARArgs{ .sources = sources_, .queries = queries_, .rows = rows }, 4);
    e.dispatchGroups(mtl.Size.of(queries_, rows, 1), mtl.Size.of(256, 1, 1));
}

/// sources = completed BF16 blocks plus one unrounded F32 partial; output is one FP32 row per query.
pub fn ar(p: *const Pipelines, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, out: Ref, sources_: u32, queries_: u32) void {
    arRows(p, e, blocks, partial, queries, out, sources_, queries_, 1);
}

/// As ar for `rows` rows in one launch: blocks [row][4][H], partial [row][H], output [query][row][H].
pub fn arRows(p: *const Pipelines, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, out: Ref, sources_: u32, queries_: u32, rows: u32) void {
    arDispatch(p.ar, e, blocks, partial, queries, out, sources_, queries_, rows);
}

pub fn arBf16(p: *const Pipelines, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, out: Ref, sources_: u32, queries_: u32) void {
    arRowsBf16(p, e, blocks, partial, queries, out, sources_, queries_, 1);
}

pub fn arRowsBf16(p: *const Pipelines, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, out: Ref, sources_: u32, queries_: u32, rows: u32) void {
    arDispatch(p.ar_bf16, e, blocks, partial, queries, out, sources_, queries_, rows);
}

/// Exact BF16-input RMSNorm matching widen + sp_norm bit-for-bit across all rows (1..2048).
pub fn normBf16(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, norm_w: Ref, out: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and rows <= max_rows);
    e.setPipeline(p.norm_bf16.?);
    inline for (.{ x, norm_w, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(EmbedArgs{ .rows = rows }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn arNormRegDispatch(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, nw: [3]Ref, out: [3]Ref, sources_: u32, queries_: u32, rows: u32) void {
    std.debug.assert(sources_ > 0 and sources_ <= 5 and queries_ > 0 and queries_ <= 3 and rows > 0 and rows <= max_rows);
    e.setPipeline(pipe);
    inline for (.{ blocks, partial, queries, nw[0], nw[1], nw[2], out[0], out[1], out[2] }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ARArgs{ .sources = sources_, .queries = queries_, .rows = rows }, 9);
    e.dispatchGroups(mtl.Size.of(queries_, rows, 1), mtl.Size.of(256, 1, 1));
}

/// Register-cached fused AR -> RMSNorm over FP32 partial across all rows (1..2048).
pub fn arNormReg(p: *const Pipelines, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, nw: [3]Ref, out: [3]Ref, sources_: u32, queries_: u32, rows: u32) void {
    arNormRegDispatch(p.ar_norm_reg.?, e, blocks, partial, queries, nw, out, sources_, queries_, rows);
}

/// Register-cached fused AR -> RMSNorm over BF16 partial across all rows (1..2048).
pub fn arBf16NormReg(p: *const Pipelines, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, nw: [3]Ref, out: [3]Ref, sources_: u32, queries_: u32, rows: u32) void {
    arNormRegDispatch(p.ar_bf16_norm_reg.?, e, blocks, partial, queries, nw, out, sources_, queries_, rows);
}

const AttnPartialArNormArgs = extern struct { rows: u32, sources: u32, boundary: u32 };
/// Fuses attention_partial + single-query AR + RMSNorm on ungated visits when attn_conv is materialized.
pub fn attnPartialArNorm(p: *const Pipelines, e: mtl.ComputeEncoder, p_: Ref, attn_conv: Ref, blocks: Ref, partial: Ref, query: Ref, norm_w: Ref, out: Ref, rows: u32, sources_: u32, boundary: u32) void {
    std.debug.assert(rows > 0 and rows <= max_rows and sources_ > 0 and sources_ <= 5 and boundary <= 4);
    e.setPipeline(p.attn_partial_ar_norm.?);
    inline for (.{ p_, attn_conv, blocks, partial, query, norm_w, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(AttnPartialArNormArgs{ .rows = rows, .sources = sources_, .boundary = boundary }, 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const MlpPartialArNormArgs = extern struct { rows: u32, sources: u32 };
/// Fuses mlp_partial + single-query AR + RMSNorm when mlp_conv is materialized.
pub fn mlpPartialArNorm(p: *const Pipelines, e: mtl.ComputeEncoder, partial_in: Ref, mlp_conv: Ref, blocks: Ref, query: Ref, norm_w: Ref, p_out: Ref, norm_out: Ref, rows: u32, sources_: u32) void {
    std.debug.assert(rows > 0 and rows <= max_rows and sources_ > 0 and sources_ <= 5);
    e.setPipeline(p.mlp_partial_ar_norm.?);
    inline for (.{ partial_in, mlp_conv, blocks, query, norm_w, p_out, norm_out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(MlpPartialArNormArgs{ .rows = rows, .sources = sources_ }, 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const ConvArgs = extern struct { rows: u32, channels: u32 };
/// taps contains three old rows followed by `rows` current BF16 inputs.
pub fn convStatic(p: *const Pipelines, e: mtl.ComputeEncoder, taps: Ref, weight: Ref, out: Ref, rows: u32, channels: u32) void {
    std.debug.assert(rows > 0 and channels > 0);
    e.setPipeline(p.conv_static);
    inline for (.{ taps, weight, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ConvArgs{ .rows = rows, .channels = channels }, 3);
    e.dispatchThreads(mtl.Size.of(channels, rows, 1), unit);
}

/// Dynamic static_w is [lag][channel], the opposite orientation to static convolution taps.
pub fn convDynamic(p: *const Pipelines, e: mtl.ComputeEncoder, taps: Ref, input: Ref, static_w: Ref, projection: Ref, out: Ref, rows: u32, channels: u32) void {
    std.debug.assert(rows > 0 and channels > 0 and channels <= 1024);
    e.setPipeline(p.conv_dynamic);
    inline for (.{ taps, input, static_w, projection, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ConvArgs{ .rows = rows, .channels = channels }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), unit);
}

pub const InkConvDynSeg = extern struct { taps: u64, input: u64, out: u64, row0: u32, rows: u32 };
const ConvDynSegsArgs = extern struct { n_segs: u32, total_rows: u32, channels: u32 };

/// Dynamic convolution batched across segments with global row dispatch.
pub fn convDynamicSegs(p: *const Pipelines, e: mtl.ComputeEncoder, segs: Ref, static_w: Ref, projection: Ref, n_segs: u32, total_rows: u32, channels: u32) void {
    std.debug.assert(n_segs > 0 and total_rows > 0 and channels > 0 and channels <= 1024);
    e.setPipeline(p.conv_dynamic_segs);
    inline for (.{ segs, static_w, projection }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ConvDynSegsArgs{ .n_segs = n_segs, .total_rows = total_rows, .channels = channels }, 3);
    e.dispatchGroups(mtl.Size.of(total_rows, 1, 1), unit);
}

/// Paired K+V static short convolution in one 0-TG Metal dispatch.
pub fn convStaticKv(p: *const Pipelines, e: mtl.ComputeEncoder, k_taps: Ref, k_weight: Ref, k_out: Ref, v_taps: Ref, v_weight: Ref, v_out: Ref, rows: u32, channels: u32) void {
    std.debug.assert(rows > 0 and channels > 0);
    e.setPipeline(p.kv_conv_static.?);
    inline for (.{ k_taps, k_weight, k_out, v_taps, v_weight, v_out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ConvArgs{ .rows = rows, .channels = channels }, 6);
    e.dispatchThreads(mtl.Size.of(channels, rows, 2), unit);
}

/// Paired K+V dynamic short convolution in one 0-TG Metal dispatch.
pub fn convDynamicKv(p: *const Pipelines, e: mtl.ComputeEncoder, k_taps: Ref, k_input: Ref, k_static_w: Ref, k_projection: Ref, k_out: Ref, v_taps: Ref, v_input: Ref, v_static_w: Ref, v_projection: Ref, v_out: Ref, rows: u32, channels: u32) void {
    std.debug.assert(rows > 0 and channels > 0 and channels <= 1024);
    e.setPipeline(p.kv_conv_dynamic.?);
    inline for (.{ k_taps, k_input, k_static_w, k_projection, k_out, v_taps, v_input, v_static_w, v_projection, v_out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ConvArgs{ .rows = rows, .channels = channels }, 10);
    e.dispatchGroups(mtl.Size.of(rows, 2, 1), unit);
}

/// Paired K+V segmented dynamic short convolution in one 0-TG Metal dispatch.
pub fn convDynamicSegsKv(p: *const Pipelines, e: mtl.ComputeEncoder, k_segs: Ref, k_static_w: Ref, k_projection: Ref, v_segs: Ref, v_static_w: Ref, v_projection: Ref, n_segs: u32, total_rows: u32, channels: u32) void {
    std.debug.assert(n_segs > 0 and total_rows > 0 and channels > 0 and channels <= 1024);
    e.setPipeline(p.kv_conv_dynamic_segs.?);
    inline for (.{ k_segs, k_static_w, k_projection, v_segs, v_static_w, v_projection }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ConvDynSegsArgs{ .n_segs = n_segs, .total_rows = total_rows, .channels = channels }, 6);
    e.dispatchGroups(mtl.Size.of(total_rows, 2, 1), unit);
}

const RouteArgs = extern struct { rows: u32 };
/// Router IDs and weights are sorted by ascending expert index for the deterministic expert sum.
pub fn router(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, weight: Ref, bias: Ref, ids: Ref, weights: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and rows <= max_rows);
    e.setPipeline(p.router);
    inline for (.{ x, weight, bias, ids, weights }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RouteArgs{ .rows = rows }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// TF_INK_ROUTER_WIDE.
pub fn routerWide(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, weight: Ref, scores: Ref, bias: Ref, ids: Ref, weights: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and rows <= max_rows);
    e.setPipeline(p.router_scores);
    inline for (.{ x, weight, scores }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RouteArgs{ .rows = rows }, 3);
    e.dispatchGroups(mtl.Size.of(16, rows, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    routerPick(p, e, scores, bias, ids, weights, rows);
}

/// Top-8 router pick pass consuming precomputed sigmoid scores; shared by routerWide and routerScoresWide16.
pub fn routerPick(p: *const Pipelines, e: mtl.ComputeEncoder, scores: Ref, bias: Ref, ids: Ref, weights: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and rows <= max_rows);
    e.setPipeline(p.router_pick);
    inline for (.{ scores, bias, ids, weights }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RouteArgs{ .rows = rows }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(32, 1, 1));
}

const ActArgs = extern struct { rows: u32, width: u32 };
pub fn swiglu(p: *const Pipelines, e: mtl.ComputeEncoder, gu: Ref, out: Ref, rows: u32, width: u32) void {
    std.debug.assert(rows > 0 and width > 0);
    e.setPipeline(p.swiglu);
    inline for (.{ gu, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ActArgs{ .rows = rows, .width = width }, 2);
    e.dispatchThreads(mtl.Size.of(width, rows, 1), unit);
}

const LogitArgs = extern struct { rows: u32, vocab: u32, flags: u32, part_stride: u32 };
pub fn logits(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, unembed: Ref, out: Ref, rows: u32, vocab: u32) void {
    std.debug.assert(rows > 0 and vocab > 0 and vocab <= 200058);
    e.setPipeline(p.logits);
    inline for (.{ h, unembed, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setBuffer(out.buf, out.off, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.setValue(LogitArgs{ .rows = rows, .vocab = vocab, .flags = 1, .part_stride = 0 }, 5);
    e.dispatchGroups(mtl.Size.of((vocab + 7) / 8, (rows + 7) / 8, 1), mtl.Size.of(256, 1, 1));
}

const ArgmaxArgs = extern struct { rows: u32, parts: u32 };
pub fn logitsArgmax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    h: Ref,
    unembed: Ref,
    out: Ref,
    part_vals: Ref,
    part_ids: Ref,
    out_ids: Ref,
    rows: u32,
    vocab: u32,
    write_logits: bool,
) void {
    std.debug.assert(rows > 0 and vocab > 0 and vocab <= 200058);
    const parts: u32 = (vocab + 7) / 8;
    const flags: u32 = if (write_logits) 3 else 2;
    e.setPipeline(p.logits);
    inline for (.{ h, unembed, out, part_vals, part_ids }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(LogitArgs{ .rows = rows, .vocab = vocab, .flags = flags, .part_stride = parts }, 5);
    e.dispatchGroups(mtl.Size.of(parts, (rows + 7) / 8, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    argmax(p, e, part_vals, part_ids, out_ids, rows, parts);
}

const LogitFinishArgs = extern struct { rows: u32, vocab: u32, raw_stride: u32, flags: u32, part_stride: u32 };
/// Softcap30 and optional argmax over BF16 unembed outputs from an 8-bit lane projection.
pub fn logitsFinish(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    raw: Ref,
    out: Ref,
    part_vals: Ref,
    part_ids: Ref,
    out_ids: Ref,
    rows: u32,
    vocab: u32,
    raw_stride: u32,
    write_logits: bool,
    do_argmax: bool,
) void {
    std.debug.assert(rows > 0 and vocab > 0 and vocab <= 200058 and raw_stride >= vocab);
    const parts: u32 = (vocab + 1023) / 1024;
    const flags: u32 = (@as(u32, @intFromBool(write_logits))) | (@as(u32, @intFromBool(do_argmax)) << 1);
    e.setPipeline(p.logits_finish);
    inline for (.{ raw, out, part_vals, part_ids }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(LogitFinishArgs{ .rows = rows, .vocab = vocab, .raw_stride = raw_stride, .flags = flags, .part_stride = parts }, 4);
    e.dispatchGroups(mtl.Size.of(parts, rows, 1), mtl.Size.of(256, 1, 1));
    if (do_argmax) {
        e.barrier();
        argmax(p, e, part_vals, part_ids, out_ids, rows, parts);
    }
}

pub fn argmax(p: *const Pipelines, e: mtl.ComputeEncoder, part_vals: Ref, part_ids: Ref, out_ids: Ref, rows: u32, parts: u32) void {
    std.debug.assert(rows > 0 and parts > 0);
    e.setPipeline(p.argmax);
    inline for (.{ part_vals, part_ids, out_ids }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ArgmaxArgs{ .rows = rows, .parts = parts }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const ExpertArgs = extern struct { rows: u32, channels: u32 };
pub fn expertPick(p: *const Pipelines, e: mtl.ComputeEncoder, all: Ref, ids: Ref, out: Ref, rows: u32, channels: u32) void {
    std.debug.assert(rows > 0 and channels > 0);
    e.setPipeline(p.expert_pick);
    inline for (.{ all, ids, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ExpertArgs{ .rows = rows, .channels = channels }, 3);
    e.dispatchThreads(mtl.Size.of(8, channels, rows), unit);
}

pub fn expertCombine(p: *const Pipelines, e: mtl.ComputeEncoder, picked: Ref, weights: Ref, out: Ref, rows: u32, channels: u32) void {
    std.debug.assert(rows > 0 and channels > 0);
    e.setPipeline(p.expert_combine);
    inline for (.{ picked, weights, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ExpertArgs{ .rows = rows, .channels = channels }, 3);
    e.dispatchThreads(mtl.Size.of(channels, rows, 1), unit);
}
