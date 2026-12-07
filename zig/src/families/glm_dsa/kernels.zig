//! GLM-5.3's own Metal kernels (MLA, the DSA indexer, fp32 glue) and the core route, loaded once with their encoders.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("../../core/frags.zig");
const route = @import("../../core/moe_route.zig");

pub const Ref = @import("../../core/exlr8_projection.zig").Ref;

/// A window row: its cache slot, position, and its key list (offset, count) in the keys buffer.
pub const Row = extern struct { slot: u32, pos: u32, list: u32, nkeys: u32 = 0 };

pub const MlaArgs = extern struct {
    rows: u32,
    heads: u32,
    head0: u32 = 0,
    slot_keys: u32,
    proj_stride: u32,
    q_stride: u32,
    pad2: u32 = 0,
    kvb_in_blocks: u32 = 4,
    eps: f32 = 1e-6,
    scale: f32 = 0.0625,
    pad0: f32 = 0,
    pad1: f32 = 0,
    kvb: u64,
    kvb_scale: u64,
};

pub const IndexArgs = extern struct {
    rows: u32,
    slot_keys: u32,
    proj_stride: u32,
    k_col: u32,
    w_col: u32,
    q_stride: u32,
    score_stride: u32,
    pad0: u32 = 0,
    eps: f32 = 1e-6,
    key_scale: f32,
    head_scale: f32,
    pad1: f32 = 0,
};

pub const GlueArgs = extern struct {
    width: u32,
    x_stride: u32,
    y_stride: u32,
    parts: u32 = 0,
    part_stride: u32 = 0,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
    eps: f32 = 1e-5,
    pad3: f32 = 0,
    pad4: f32 = 0,
    pad5: f32 = 0,
};

/// One expert's tables on this Mac for the jobs kernel (kernels/metal/glm_dsa/moe_jobs.metal's ExpertDesc).
pub const ExpertDesc = extern struct {
    gate_k: [16]u32 = @splat(0),
    gate_base: [16]u32 = @splat(0),
    gate_chan: [16]u32 = @splat(0),
    gate_block: [16]u32 = @splat(0),
    up_k: [16]u32 = @splat(0),
    up_base: [16]u32 = @splat(0),
    up_chan: [16]u32 = @splat(0),
    up_block: [16]u32 = @splat(0),
    down_k: u32 = 0,
    down_base: u32 = 0,
    down_suh: u32 = 0,
    down_block: u32 = 0,
};

pub const JobsArgs = extern struct { rows: u32, halves: u32, topk: u32, slots: u32, gu_cap: u32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
pub const PromptJobsArgs = extern struct { rows: u32, halves: u32, topk: u32, slots: u32, gu_cap: u32, experts: u32, pad0: u32 = 0, pad1: u32 = 0 };

pub const splits = 16;
const capacities = [_]usize{ 1, 2, 4, 8, 16 };

pub const Pipelines = struct {
    prep: mtl.Pipeline,
    absorb: [capacities.len]mtl.Pipeline,
    absorb_nax: mtl.Pipeline,
    dequant_uk_bf16: mtl.Pipeline,
    absorb_m4: mtl.Pipeline,
    attend: mtl.Pipeline,
    attend_short: mtl.Pipeline,
    attend_8sg: mtl.Pipeline,
    attend_nax: mtl.Pipeline,
    attend_m4: mtl.Pipeline,
    dequant_uv_bf16: mtl.Pipeline,
    uv_m4: mtl.Pipeline,
    merge: mtl.Pipeline,
    index_key: mtl.Pipeline,
    index_scores: mtl.Pipeline,
    index_scores_block: mtl.Pipeline,
    topk: mtl.Pipeline,
    embed: mtl.Pipeline,
    embed_bf16: mtl.Pipeline,
    add_rms: mtl.Pipeline,
    silu_mul: mtl.Pipeline,
    gather: mtl.Pipeline,
    moe_combine_add: mtl.Pipeline,
    argmax_solo: mtl.Pipeline,
    argmax_solo_conf: mtl.Pipeline,
    quant_lmhead_q4: mtl.Pipeline,
    lmhead_q4_gemv: mtl.Pipeline,
    select: mtl.Pipeline,
    select_prompt: mtl.Pipeline,
    moe_jobs: mtl.Pipeline,
    moe_jobs_prompt: mtl.Pipeline,
    has_nax: bool,
    fast_prefill: bool = false,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, experts: u32, hidden: u32, topk: u32, fast_prefill: bool) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const opts = mtl.CompileOptions.mlx();
        const mla = try mtl.Library.fromSource(device, sources.glm_dsa_mla, opts);
        defer mla.deinit();
        const exact_mla = try mtl.Library.fromSource(device, if (fast_prefill) sources.glm_dsa_mla else sources.glm_dsa_mla_exact, opts);
        defer exact_mla.deinit();
        const mla_nax_src = try frags.source(device, gpa, sources.glm_dsa_mla_nax);
        defer gpa.free(mla_nax_src);
        const mla_nax = try mtl.Library.fromSource(device, mla_nax_src, opts);
        defer mla_nax.deinit();
        const idx = try mtl.Library.fromSource(device, sources.glm_dsa_index, opts);
        defer idx.deinit();
        const glue = try mtl.Library.fromSource(device, sources.glm_dsa_glue, opts);
        defer glue.deinit();
        const exact_glue = try mtl.Library.fromSource(device, if (fast_prefill) sources.glm_dsa_glue else sources.glm_dsa_glue_exact, opts);
        defer exact_glue.deinit();
        const jl = try mtl.Library.fromSource(device, sources.glm_dsa_moe_jobs, opts);
        defer jl.deinit();
        const src = try route.source(gpa, .{ .hidden = hidden, .experts = experts, .topk = topk });
        defer gpa.free(src);
        const rl = try mtl.Library.fromSource(device, src, opts);
        defer rl.deinit();
        var p: Pipelines = undefined;
        p.has_nax = device.tensorUnits();
        p.fast_prefill = fast_prefill;
        p.prep = try mtl.Pipeline.init(device, exact_mla, "glm_mla_prep", false);
        for (capacities, &p.absorb) |c, *q| {
            var name: [32]u8 = undefined;
            q.* = try mtl.Pipeline.init(device, exact_mla, try std.fmt.bufPrint(&name, "glm_mla_absorb_{d}", .{c}), false);
        }
        p.absorb_nax = try mtl.Pipeline.init(device, mla_nax, "glm_mla_absorb_nax", false);
        p.dequant_uk_bf16 = try mtl.Pipeline.init(device, mla_nax, "glm_mla_dequant_uk_bf16", false);
        p.absorb_m4 = try mtl.Pipeline.init(device, mla_nax, "glm_mla_absorb_m4", false);
        p.attend = try mtl.Pipeline.init(device, exact_mla, "glm_mla_attend", false);
        p.attend_short = try mtl.Pipeline.init(device, mla, "glm_mla_attend_short", false);
        p.attend_8sg = try mtl.Pipeline.init(device, mla, "glm_mla_attend_8sg", false);
        p.attend_nax = try mtl.Pipeline.init(device, mla_nax, "glm_mla_attend_nax", false);
        p.attend_m4 = try mtl.Pipeline.init(device, mla_nax, "glm_mla_attend_m4", false);
        p.dequant_uv_bf16 = try mtl.Pipeline.init(device, mla_nax, "glm_mla_dequant_uv_bf16", false);
        p.uv_m4 = try mtl.Pipeline.init(device, mla_nax, "glm_mla_uv_m4", false);
        p.merge = try mtl.Pipeline.init(device, exact_mla, "glm_mla_merge", false);
        p.index_key = try mtl.Pipeline.init(device, idx, "glm_index_key", false);
        p.index_scores = try mtl.Pipeline.init(device, idx, "glm_index_scores", false);
        p.index_scores_block = try mtl.Pipeline.init(device, idx, "glm_index_scores_block", false);
        p.topk = try mtl.Pipeline.init(device, idx, "glm_index_topk", false);
        p.embed = try mtl.Pipeline.init(device, exact_glue, "glm_embed", false);
        p.embed_bf16 = try mtl.Pipeline.init(device, glue, "glm_embed_bf16", false);
        p.add_rms = try mtl.Pipeline.init(device, exact_glue, "glm_add_rms", false);
        p.silu_mul = try mtl.Pipeline.init(device, exact_glue, "glm_silu_mul", false);
        p.gather = try mtl.Pipeline.init(device, exact_glue, "glm_gather", false);
        p.moe_combine_add = try mtl.Pipeline.init(device, glue, "glm_moe_combine_add", false);
        p.argmax_solo = try mtl.Pipeline.init(device, glue, "glm_argmax_solo", false);
        p.argmax_solo_conf = try mtl.Pipeline.init(device, glue, "glm_argmax_solo_conf", false);
        p.quant_lmhead_q4 = try mtl.Pipeline.init(device, glue, "glm_quant_lmhead_q4", false);
        p.lmhead_q4_gemv = try mtl.Pipeline.init(device, glue, "glm_lmhead_q4_gemv", false);
        p.select = try mtl.Pipeline.init(device, rl, route.names[1], false);
        p.select_prompt = try mtl.Pipeline.init(device, rl, route.prompt_select_name, false);
        p.moe_jobs = try mtl.Pipeline.init(device, jl, "glm_moe_jobs", false);
        p.moe_jobs_prompt = try mtl.Pipeline.init(device, jl, "glm_moe_jobs_prompt", false);
        if (p.topk.maxThreads() < 1024 or p.moe_jobs_prompt.maxThreads() < 1024 or p.argmax_solo.maxThreads() < 1024) {
            return error.UnsupportedGlmPipeline;
        }
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.prep.deinit();
        for (p.absorb) |q| q.deinit();
        inline for (.{ p.absorb_nax, p.dequant_uk_bf16, p.absorb_m4, p.attend, p.attend_short, p.attend_8sg, p.attend_nax, p.attend_m4, p.dequant_uv_bf16, p.uv_m4, p.merge, p.index_key, p.index_scores, p.index_scores_block, p.topk, p.embed, p.embed_bf16, p.add_rms, p.silu_mul, p.gather, p.moe_combine_add, p.argmax_solo, p.argmax_solo_conf, p.quant_lmhead_q4, p.lmhead_q4_gemv, p.select, p.select_prompt, p.moe_jobs, p.moe_jobs_prompt }) |q| q.deinit();
    }
};

fn bind(e: mtl.ComputeEncoder, i: usize, r: Ref) void {
    e.setBuffer(r.buf, r.off, i);
}

fn capacity(rows: u32) usize {
    for (capacities, 0..) |c, i| if (rows <= c) return i;
    unreachable;
}

/// q_resid and the cache's latent and rope key for every row (one threadgroup a row).
pub fn prep(p: *const Pipelines, e: mtl.ComputeEncoder, proj: Ref, w_qa: Ref, w_kva: Ref, inv: Ref, rows: Ref, a: MlaArgs, q_resid: Ref, cache: Ref) void {
    e.setPipeline(p.prep);
    inline for (.{ proj, w_qa, w_kva, inv, rows }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 5);
    bind(e, 6, q_resid);
    bind(e, 7, cache);
    e.dispatchGroups(.{ .width = a.rows }, .{ .width = 256 });
}

/// Every head's latent query (W_uk^T q_nope) and roped q_rope for 1-16 rows (3-SG split-K, 96 threads/TG, ~700 GB/s).
pub fn absorb(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, weights: mtl.Buffer, rows: Ref, a: MlaArgs, qlat: Ref, qrope: Ref, inv: Ref) void {
    e.setPipeline(p.absorb[capacity(a.rows)]);
    bind(e, 0, q);
    e.setBuffer(weights, 0, 1);
    bind(e, 2, rows);
    e.setValue(a, 3);
    inline for (.{ qlat, qrope, inv }, 4..) |r, i| bind(e, i, r);
    e.dispatchGroups(.{ .width = 4, .height = a.heads }, .{ .width = 96 });
}

/// One-dispatch NAX MLA absorb for all prompt rows: writes bf16 `qlat` and `qrope`.
pub fn absorbNax(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, weights: mtl.Buffer, rows: Ref, a: MlaArgs, qlat: Ref, qrope: Ref, inv: Ref) void {
    e.setPipeline(p.absorb_nax);
    bind(e, 0, q);
    e.setBuffer(weights, 0, 1);
    bind(e, 2, rows);
    e.setValue(a, 3);
    inline for (.{ qlat, qrope, inv }, 4..) |r, i| bind(e, i, r);
    e.dispatchGroups(.{ .width = 4, .height = (a.rows + 63) / 64, .depth = a.heads }, .{ .width = 256 });
}

/// One-dispatch NAX FlashMLA attention for prompt rows `[row0 .. row0 + sub_rows)` over bf16 latent+rope KV cache.
pub fn attendNaxRange(p: *const Pipelines, e: mtl.ComputeEncoder, qlat: Ref, qrope: Ref, rows: Ref, keys: Ref, cache: Ref, a: MlaArgs, olat: Ref, row0: u32, sub_rows: u32) void {
    var ma = a;
    ma.pad2 = row0;
    e.setPipeline(p.attend_nax);
    inline for (.{ qlat, qrope, rows, keys, cache }, 0..) |r, i| bind(e, i, r);
    e.setValue(ma, 5);
    bind(e, 6, olat);
    e.dispatchGroups(.{ .width = (a.heads + 15) / 16, .height = sub_rows }, .{ .width = 128 });
}

/// One-dispatch NAX FlashMLA attention for all prompt rows over bf16 latent+rope KV cache.
pub fn attendNax(p: *const Pipelines, e: mtl.ComputeEncoder, qlat: Ref, qrope: Ref, rows: Ref, keys: Ref, cache: Ref, a: MlaArgs, olat: Ref) void {
    attendNaxRange(p, e, qlat, qrope, rows, keys, cache, a, olat, 0, a.rows);
}

/// Metal 4 matmul2d Causal FlashMLA for rows `[row0 .. row0 + sub_rows)` with `pos < 2048` and `heads % 32 == 0`.
pub fn attendM4Range(p: *const Pipelines, e: mtl.ComputeEncoder, qkv: Ref, rows: Ref, cache: Ref, a: MlaArgs, olat: Ref, row0: u32, sub_rows: u32) void {
    var ma = a;
    ma.pad2 = row0 | (sub_rows << 16);
    e.setPipeline(p.attend_m4);
    inline for (.{ qkv, rows, cache }, 0..) |r, i| bind(e, i, r);
    e.setValue(ma, 3);
    bind(e, 4, olat);
    e.dispatchGroups(.{ .width = sub_rows, .height = (a.heads + 31) / 32 }, .{ .width = 256 });
}

/// 83-TFLOPS Metal 4 matmul2d Causal FlashMLA for prompt rows with `last_pos < 2048` and `heads % 32 == 0`.
pub fn attendM4(p: *const Pipelines, e: mtl.ComputeEncoder, qkv: Ref, rows: Ref, cache: Ref, a: MlaArgs, olat: Ref) void {
    attendM4Range(p, e, qkv, rows, cache, a, olat, 0, a.rows);
}

/// Dequants W_uk FP8_BLOCK transposed into bf16 `[heads, 512, 192]` for zero-TG `absorbM4`.
pub fn dequantUkBf16(p: *const Pipelines, e: mtl.ComputeEncoder, weights: mtl.Buffer, a: MlaArgs, w_uk_t: Ref) void {
    e.setPipeline(p.dequant_uk_bf16);
    e.setBuffer(weights, 0, 0);
    e.setValue(a, 1);
    bind(e, 2, w_uk_t);
    e.dispatchGroups(.{ .width = 8, .height = 12, .depth = a.heads }, .{ .width = 256 });
}

/// Zero-TG Metal 4 batched matmul2d<64, 128, 64> MLA absorb from bf16 `q_bf` + `w_uk_t` -> unified bf16 `qkv`.
pub fn absorbM4(p: *const Pipelines, e: mtl.ComputeEncoder, q_bf: Ref, w_uk_t: Ref, rows: Ref, a: MlaArgs, qkv: Ref, inv: Ref) void {
    e.setPipeline(p.absorb_m4);
    bind(e, 0, q_bf);
    bind(e, 1, w_uk_t);
    bind(e, 2, rows);
    e.setValue(a, 3);
    bind(e, 4, qkv);
    bind(e, 5, inv);
    e.dispatchGroups(.{ .width = 4, .height = a.heads, .depth = (a.rows + 63) / 64 }, .{ .width = 128 });
}

/// Dequants W_uv FP8_BLOCK into bf16 `[heads, 256, 512]` for zero-TG `uvM4` (runs concurrently with attend!).
pub fn dequantUvBf16(p: *const Pipelines, e: mtl.ComputeEncoder, weights: mtl.Buffer, a: MlaArgs, w_uv_bf: Ref) void {
    e.setPipeline(p.dequant_uv_bf16);
    e.setBuffer(weights, 0, 0);
    e.setValue(a, 1);
    bind(e, 2, w_uv_bf);
    e.dispatchGroups(.{ .width = 4, .height = 32, .depth = a.heads }, .{ .width = 256 });
}

/// Zero-TG Metal 4 batched matmul2d<128, 128, 64> for `uv_g` (`olat_bf[heads, rows, 512]` -> bf16 or fp32 `o_out`).
pub fn uvM4(p: *const Pipelines, e: mtl.ComputeEncoder, olat_bf: Ref, w_uv_bf: Ref, a: MlaArgs, o_out: Ref, o_f32: bool) void {
    var ma = a;
    ma.pad2 = @intFromBool(o_f32);
    e.setPipeline(p.uv_m4);
    bind(e, 0, olat_bf);
    bind(e, 1, w_uv_bf);
    e.setValue(ma, 2);
    bind(e, 3, o_out);
    e.dispatchGroups(.{ .width = 2, .height = a.heads, .depth = (a.rows + 127) / 128 }, .{ .width = 256 });
}

/// Single-pass decode attention for short contexts (last_pos < 256): 1 head/TG (64 TGs across GPU cores).
pub fn attendShort(p: *const Pipelines, e: mtl.ComputeEncoder, qlat: Ref, qrope: Ref, rows: Ref, keys: Ref, cache: Ref, a: MlaArgs, olat: Ref) void {
    e.setPipeline(p.attend_short);
    inline for (.{ qlat, qrope, rows, keys, cache }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 5);
    bind(e, 6, olat);
    e.dispatchGroups(.{ .width = a.heads, .height = a.rows }, .{ .width = 32 });
}

/// 8-SG single-pass split-key decode attention (4.8x-8.4x faster, zero partial DRAM round-trip, works for any nkeys).
pub fn attendFast(p: *const Pipelines, e: mtl.ComputeEncoder, qlat: Ref, qrope: Ref, rows: Ref, keys: Ref, cache: Ref, a: MlaArgs, olat: Ref) void {
    e.setPipeline(p.attend_8sg);
    inline for (.{ qlat, qrope, rows, keys, cache }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 5);
    bind(e, 6, olat);
    e.dispatchGroups(.{ .width = a.heads, .height = a.rows }, .{ .width = 256 });
}

/// Each (row, head)'s splits over its key list, then the merge into the latent output.
pub fn attend(p: *const Pipelines, e: mtl.ComputeEncoder, qlat: Ref, qrope: Ref, rows: Ref, keys: Ref, cache: Ref, a: MlaArgs, partial: Ref, olat: Ref) void {
    e.setPipeline(p.attend);
    inline for (.{ qlat, qrope, rows, keys, cache }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 5);
    bind(e, 6, partial);
    e.dispatchGroups(.{ .width = (a.heads + 3) / 4, .height = splits, .depth = a.rows }, .{ .width = 128 });
    e.barrier();
    e.setPipeline(p.merge);
    bind(e, 0, partial);
    bind(e, 1, rows);
    e.setValue(a, 2);
    bind(e, 3, olat);
    e.dispatchGroups(.{ .width = a.heads, .height = a.rows }, .{ .width = 256 });
}

/// The index cache's key for every row (a simdgroup a row).
pub fn indexKey(p: *const Pipelines, e: mtl.ComputeEncoder, proj: Ref, w: Ref, b: Ref, inv: Ref, rows: Ref, a: IndexArgs, cache: Ref) void {
    e.setPipeline(p.index_key);
    inline for (.{ proj, w, b, inv, rows }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 5);
    bind(e, 6, cache);
    e.dispatchGroups(.{ .width = a.rows }, .{ .width = 32 });
}

/// The row kernel's scores: the scan before the block, one key a thread.
pub fn indexScoresRows(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, proj: Ref, cache: Ref, rows: Ref, a: IndexArgs, score: Ref, inv: Ref, last_pos: u32) void {
    e.setPipeline(p.index_scores);
    inline for (.{ q, proj, cache, rows }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 4);
    bind(e, 5, score);
    bind(e, 6, inv);
    e.dispatchGroups(.{ .width = last_pos / 256 + 1, .height = a.rows }, .{ .width = 256 });
}

/// The blocked scan's scores: the query read once for a block of keys, not once a key.
pub fn indexScoresBlock(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, proj: Ref, cache: Ref, rows: Ref, a: IndexArgs, score: Ref, inv: Ref, last_pos: u32) void {
    e.setPipeline(p.index_scores_block);
    inline for (.{ q, proj, cache, rows }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 4);
    bind(e, 5, score);
    bind(e, 6, inv);
    e.dispatchGroups(.{ .width = last_pos / 256 + 1, .height = a.rows }, .{ .width = 128 });
}

/// The rows' top-k lists from the scores.
pub fn indexTopkOnly(p: *const Pipelines, e: mtl.ComputeEncoder, rows: Ref, a: IndexArgs, score: Ref, keys: Ref) void {
    e.setPipeline(p.topk);
    bind(e, 0, score);
    bind(e, 1, rows);
    e.setValue(a, 2);
    bind(e, 3, keys);
    e.dispatchGroups(.{ .width = a.rows }, .{ .width = 1024 });
}

/// Every row's top-k list in position order; scores are needed only past the all-visible prefix.
pub fn indexTopk(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, proj: Ref, cache: Ref, rows: Ref, a: IndexArgs, score: Ref, inv: Ref, keys: Ref, last_pos: u32) void {
    // last_pos is the maximum zero-based position; top-k keeps every visible key through position 2047.
    if (!p.fast_prefill or last_pos >= 2048) {
        indexScoresBlock(p, e, q, proj, cache, rows, a, score, inv, last_pos);
        e.barrier();
    }
    indexTopkOnly(p, e, rows, a, score, keys);
}

/// Hidden rows from token ids: an FP8 row times its scale.
pub fn embed(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, fp8: Ref, scale: Ref, a: GlueArgs, h: Ref, rows: u32) void {
    e.setPipeline(p.embed);
    inline for (.{ ids, fp8, scale }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 3);
    bind(e, 4, h);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
}

/// Hidden rows from token ids: BF16 embedding table directly to fp32.
pub fn embedBf16(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, w: Ref, a: GlueArgs, h: Ref, rows: u32) void {
    e.setPipeline(p.embed_bf16);
    bind(e, 0, ids);
    bind(e, 1, w);
    e.setValue(a, 2);
    bind(e, 3, h);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
}

/// Adds weighted routed expert outputs `ey[rows, topk, hid]` onto `out[rows, hid]`.
pub fn moeCombineAdd(p: *const Pipelines, e: mtl.ComputeEncoder, ey: Ref, wts: Ref, hid: u32, topk: u32, out: Ref, rows: u32) void {
    e.setPipeline(p.moe_combine_add);
    bind(e, 0, ey);
    bind(e, 1, wts);
    e.setValue([4]u32{ hid, topk, 0, 0 }, 2);
    bind(e, 3, out);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
}

/// Single-Mac greedy argmax over `logits[rows, n]` with base vocabulary id `lo`.
pub fn argmaxSolo(p: *const Pipelines, e: mtl.ComputeEncoder, logits: Ref, stride: u32, lo: u32, n: u32, rows: u32, picks: Ref) void {
    e.setPipeline(p.argmax_solo);
    bind(e, 0, logits);
    e.setValue([4]u32{ stride, lo, n, 0 }, 1);
    bind(e, 2, picks);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 1024 });
}

/// Single-Mac greedy argmax + exact top-1 softmax probability `conf[rows]` over `logits[rows, n]`.
pub fn argmaxSoloConf(p: *const Pipelines, e: mtl.ComputeEncoder, logits: Ref, stride: u32, lo: u32, n: u32, rows: u32, picks: Ref, conf: Ref) void {
    e.setPipeline(p.argmax_solo_conf);
    bind(e, 0, logits);
    e.setValue([4]u32{ stride, lo, n, 0 }, 1);
    bind(e, 2, picks);
    bind(e, 3, conf);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 1024 });
}

/// Quantizes BF16 `lm_head[rows, cols]` into Q4_g32 buffers (`q4`, `sc`) on GPU for fast MTP drafting.
pub fn quantLmheadQ4(p: *const Pipelines, e: mtl.ComputeEncoder, w: Ref, rows: u32, cols: u32, q4: Ref, sc: Ref) void {
    const ng = cols / 32;
    e.setPipeline(p.quant_lmhead_q4);
    bind(e, 0, w);
    e.setValue([4]u32{ rows, cols, ng, 0 }, 1);
    bind(e, 2, q4);
    bind(e, 3, sc);
    e.dispatchGroups(.{ .width = ng, .height = (rows + 7) / 8 }, .{ .width = 256 });
}

/// Fast Q4_g32 lm_head GEMV (`X[rows, cols]` -> `logits[rows, n]`) for draft-only MTP token proposals.
pub fn lmheadQ4Gemv(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, q4: Ref, sc: Ref, rows: u32, cols: u32, n: u32, logits: Ref) void {
    const ng = cols / 32;
    e.setPipeline(p.lmhead_q4_gemv);
    bind(e, 0, x);
    bind(e, 1, q4);
    bind(e, 2, sc);
    e.setValue([4]u32{ rows, cols, n, ng }, 3);
    bind(e, 4, logits);
    e.dispatchGroups(.{ .width = (n + 7) / 8, .height = rows }, .{ .width = 256 });
}

/// h += the parts (in order), then y = rms(h) w.
pub fn addRms(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, add: Ref, w: Ref, a: GlueArgs, y: Ref, rows: u32) void {
    e.setPipeline(p.add_rms);
    inline for (.{ h, add, w }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 3);
    bind(e, 4, y);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
}

/// act = silu(gate) up over `rows` rows of `a.width` channels.
pub fn siluMul(p: *const Pipelines, e: mtl.ComputeEncoder, gu: Ref, a: GlueArgs, act: Ref, rows: u32) void {
    e.setPipeline(p.silu_mul);
    bind(e, 0, gu);
    e.setValue(a, 1);
    bind(e, 2, act);
    e.dispatchGroups(.{ .width = (a.width + 255) / 256, .height = rows }, .{ .width = 256 });
}

/// Row r of dst = row idx[r] of src: `width` 32-bit words a row, strides in words.
pub fn gather(p: *const Pipelines, e: mtl.ComputeEncoder, src: Ref, idx: Ref, width: u32, src_stride: u32, dst_stride: u32, dst: Ref, rows: u32) void {
    e.setPipeline(p.gather);
    bind(e, 0, src);
    bind(e, 1, idx);
    e.setValue([4]u32{ width, src_stride, dst_stride, 0 }, 2);
    bind(e, 3, dst);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
}

/// The window's expert jobs, member lists, per-slot tables and the two projections' threadgroup counts, from the route.
pub fn moeJobs(p: *const Pipelines, e: mtl.ComputeEncoder, route_out: [9]mtl.Buffer, desc: Ref, a: JobsArgs, jobs: Ref, members: Ref, wts: Ref, sv: Ref, suh: Ref, dispatch: Ref) void {
    e.setPipeline(p.moe_jobs);
    e.setBuffer(route_out[2], 0, 0);
    e.setBuffer(route_out[3], 0, 1);
    e.setBuffer(route_out[4], 0, 2);
    e.setBuffer(route_out[0], 0, 3);
    e.setBuffer(route_out[1], 0, 4);
    bind(e, 5, desc);
    e.setValue(a, 6);
    inline for (.{ jobs, members, wts, sv, suh, dispatch }, 7..) |r, i| bind(e, i, r);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
}

/// A prompt window's expert jobs from its picks: tiles of 32 rows, member lists, per-slot tables, the two counts.
pub fn moeJobsPrompt(p: *const Pipelines, e: mtl.ComputeEncoder, pick: Ref, wts: Ref, desc: Ref, a: PromptJobsArgs, jobs: Ref, members: Ref, wts9: Ref, sv: Ref, suh: Ref, dispatch: Ref) void {
    e.setPipeline(p.moe_jobs_prompt);
    inline for (.{ pick, wts, desc }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 3);
    inline for (.{ jobs, members, wts9, sv, suh, dispatch }, 4..) |r, i| bind(e, i, r);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 1024 });
}

pub const route_select = route.select;
pub const route_select_prompt = route.selectPrompt;
pub const RouteOutputs = route.Outputs;
