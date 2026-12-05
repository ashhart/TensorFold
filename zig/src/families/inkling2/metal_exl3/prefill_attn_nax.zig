//! M5+ NAX 0-ULP prompt attention (4-SG 13KB-TG cooperative matmul2d, exact 64-key/1024-fold) pipelines.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const planning = @import("attention_plan.zig");
const attn = @import("attention.zig");

pub const Ref = attn.Ref;
pub const Cache = attn.Cache;
pub const RowMeta = attn.RowMeta;
pub const attn_threads: u32 = 128;
pub const attn_pairs: u32 = 32;

pub const Pipelines = struct {
    lib: mtl.Library,
    sliding: mtl.Pipeline,
    global_direct: mtl.Pipeline,
    global_chunk: mtl.Pipeline,
    sliding_otf: mtl.Pipeline,
    global_direct_otf: mtl.Pipeline,
    global_chunk_otf: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        var lib = try mtl.Library.fromSource(device, src.prompt_attention_nax, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const sliding = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_sliding_nax", false);
        errdefer sliding.deinit();
        const global_direct = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_global_direct_nax", false);
        errdefer global_direct.deinit();
        const global_chunk = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_global_chunk_nax", false);
        errdefer global_chunk.deinit();
        const sliding_otf = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_sliding_nax_otf", false);
        errdefer sliding_otf.deinit();
        const global_direct_otf = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_global_direct_nax_otf", false);
        errdefer global_direct_otf.deinit();
        const global_chunk_otf = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_global_chunk_nax_otf", false);
        errdefer global_chunk_otf.deinit();
        if (sliding.maxThreads() < attn_threads or global_direct.maxThreads() < attn_threads or
            global_chunk.maxThreads() < attn_threads or sliding_otf.maxThreads() < attn_threads or
            global_direct_otf.maxThreads() < attn_threads or global_chunk_otf.maxThreads() < attn_threads)
            return error.AttentionThreads;
        return .{
            .lib = lib,
            .sliding = sliding,
            .global_direct = global_direct,
            .global_chunk = global_chunk,
            .sliding_otf = sliding_otf,
            .global_direct_otf = global_direct_otf,
            .global_chunk_otf = global_chunk_otf,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.global_chunk_otf.deinit();
        p.global_direct_otf.deinit();
        p.sliding_otf.deinit();
        p.global_chunk.deinit();
        p.global_direct.deinit();
        p.sliding.deinit();
        p.lib.deinit();
        p.* = undefined;
    }

    pub fn encodeSliding(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        tab: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
    ) void {
        const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
        const blocks = (r.rows * (r.heads / r.kv_heads) + attn_pairs - 1) / attn_pairs;
        e.setPipeline(p.sliding);
        for ([_]Ref{ q, kv.k, kv.v, tab, meta.segs, sink, gate, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = l.chunk, .c0 = 0, .chunks = 1, .scale = scale }, 8);
        e.dispatchGroups(mtl.Size.of(blocks, r.kv_heads, 1), mtl.Size.of(attn_threads, 1, 1));
    }

    pub fn encodeGlobalDirect(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        stride: u32,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        tab: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
        part_o: Ref,
    ) void {
        const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
        const blocks = (r.rows * (r.heads / r.kv_heads) + attn_pairs - 1) / attn_pairs;
        e.setPipeline(p.global_direct);
        for ([_]Ref{ q, kv.k, kv.v, tab, meta.segs, sink, gate, out, part_o }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = 0, .chunk = l.chunk, .c0 = 0, .chunks = stride, .scale = scale }, 9);
        e.dispatchGroups(mtl.Size.of(blocks, r.kv_heads, 1), mtl.Size.of(attn_threads, 1, 1));
    }

    pub fn encodeGlobalChunk(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        stride: u32,
        need: u32,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        tab: Ref,
        part_o: Ref,
        part_ml: Ref,
    ) void {
        const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
        const blocks = (r.rows * (r.heads / r.kv_heads) + attn_pairs - 1) / attn_pairs;
        e.setPipeline(p.global_chunk);
        for ([_]Ref{ q, kv.k, kv.v, tab, meta.segs, part_o, part_ml }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = 0, .chunk = l.chunk, .c0 = 0, .chunks = stride, .scale = scale }, 7);
        e.dispatchGroups(mtl.Size.of(blocks, r.kv_heads, need), mtl.Size.of(attn_threads, 1, 1));
    }

    pub fn encodeSlidingOtf(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        rel_prep: Ref,
        rel_proj: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
    ) void {
        const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
        const blocks = (r.rows * (r.heads / r.kv_heads) + attn_pairs - 1) / attn_pairs;
        e.setPipeline(p.sliding_otf);
        for ([_]Ref{ q, kv.k, kv.v, rel_prep, rel_proj, meta.segs, sink, gate, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = l.chunk, .c0 = 0, .chunks = 1, .scale = scale }, 9);
        e.dispatchGroups(mtl.Size.of(blocks, r.kv_heads, 1), mtl.Size.of(attn_threads, 1, 1));
    }

    pub fn encodeGlobalDirectOtf(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        stride: u32,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        rel_prep: Ref,
        rel_proj: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
        part_o: Ref,
    ) void {
        const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
        const blocks = (r.rows * (r.heads / r.kv_heads) + attn_pairs - 1) / attn_pairs;
        e.setPipeline(p.global_direct_otf);
        for ([_]Ref{ q, kv.k, kv.v, rel_prep, rel_proj, meta.segs, sink, gate, out, part_o }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = 0, .chunk = l.chunk, .c0 = 0, .chunks = stride, .scale = scale }, 10);
        e.dispatchGroups(mtl.Size.of(blocks, r.kv_heads, 1), mtl.Size.of(attn_threads, 1, 1));
    }

    pub fn encodeGlobalChunkOtf(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        stride: u32,
        need: u32,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        rel_prep: Ref,
        rel_proj: Ref,
        part_o: Ref,
        part_ml: Ref,
    ) void {
        const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
        const blocks = (r.rows * (r.heads / r.kv_heads) + attn_pairs - 1) / attn_pairs;
        e.setPipeline(p.global_chunk_otf);
        for ([_]Ref{ q, kv.k, kv.v, rel_prep, rel_proj, meta.segs, part_o, part_ml }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = 0, .chunk = l.chunk, .c0 = 0, .chunks = stride, .scale = scale }, 8);
        e.dispatchGroups(mtl.Size.of(blocks, r.kv_heads, need), mtl.Size.of(attn_threads, 1, 1));
    }
};
