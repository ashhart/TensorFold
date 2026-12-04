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
    kvb_bf16: u32 = 0,
    kvb_in_blocks: u32 = 4,
    eps: f32 = 1e-6,
    scale: f32 = 0.0625,
    kv_fp8: u32 = 0,
    pad1: u32 = 0,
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
    kv_fp8: u32 = 0,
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

pub const Exl3GroupArgs = extern struct { pairs: u32, cap: u32, experts: u32, gu_tiles: u32, down_tiles: u32, pad: u32 = 0 };
pub const Exl3RotArgs = extern struct { k: u32, pairs: u32, topk: u32, pad: u32 = 0 };
pub const Exl3MatmulArgs = extern struct { k: u32, n: u32, cap: u32, experts: u32 };
pub const Exl3SwigluArgs = extern struct { inter: u32, pairs: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const Exl3CombineArgs = extern struct { hidden: u32, rows: u32, topk: u32, pad: u32 = 0 };

pub const exl3_meta_active_off: usize = 8 * 4;
pub const exl3_meta_down_arg_off: usize = 4 * 4;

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
    attend: mtl.Pipeline,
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
    f32_to_bf16: mtl.Pipeline,
    exl3_silu_mul_bf16: mtl.Pipeline,
    exl3_combine: mtl.Pipeline,
    argmax_1rank: mtl.Pipeline,
    select: mtl.Pipeline,
    moe_jobs: mtl.Pipeline,
    moe_jobs_prompt: mtl.Pipeline,
    exl3_group_256: ?mtl.Pipeline = null,
    exl3_group_prompt: ?mtl.Pipeline = null,
    exl3_rot_gu: ?mtl.Pipeline = null,
    exl3_gu2_m5: ?mtl.Pipeline = null,
    exl3_gu2_m5_sk4: ?mtl.Pipeline = null,
    exl3_gu2_m5_sk1: ?mtl.Pipeline = null,
    exl3_gu2_m5_prompt: ?mtl.Pipeline = null,
    exl3_swiglu_rot: ?mtl.Pipeline = null,
    exl3_down_m5: ?mtl.Pipeline = null,
    exl3_down_m5_sk4: ?mtl.Pipeline = null,
    exl3_down_m5_sk1: ?mtl.Pipeline = null,
    exl3_down_m5_prompt: ?mtl.Pipeline = null,
    exl3_down_combine: ?mtl.Pipeline = null,
    dense_m5_1: ?mtl.Pipeline = null,
    dense_m5_8: ?mtl.Pipeline = null,
    dense_m5_16: ?mtl.Pipeline = null,
    dense_m5_1_sk16: ?mtl.Pipeline = null,
    dense_m5_8_sk16: ?mtl.Pipeline = null,
    dense_m5_prompt: ?mtl.Pipeline = null,
    mla_attend_m5: ?mtl.Pipeline = null,
    mla_attend_m5_nosplit: ?mtl.Pipeline = null,
    mla_attend_m5_nosplit_bf16: ?mtl.Pipeline = null,
    mla_absorb_m5: ?mtl.Pipeline = null,
    mla_absorb_m5_bf16: ?mtl.Pipeline = null,
    index_scores_m5: ?mtl.Pipeline = null,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, experts: u32, hidden: u32, topk: u32) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const opts = mtl.CompileOptions.mlx();
        const mla = try mtl.Library.fromSource(device, sources.glm_dsa_mla, opts);
        defer mla.deinit();
        const idx = try mtl.Library.fromSource(device, sources.glm_dsa_index, opts);
        defer idx.deinit();
        const glue = try mtl.Library.fromSource(device, sources.glm_dsa_glue, opts);
        defer glue.deinit();
        const jl = try mtl.Library.fromSource(device, sources.glm_dsa_moe_jobs, opts);
        defer jl.deinit();
        const src = try route.source(gpa, .{ .hidden = hidden, .experts = experts, .topk = topk });
        defer gpa.free(src);
        const rl = try mtl.Library.fromSource(device, src, opts);
        defer rl.deinit();
        var p: Pipelines = undefined;
        p.prep = try mtl.Pipeline.init(device, mla, "glm_mla_prep", false);
        for (capacities, &p.absorb) |c, *q| {
            var name: [32]u8 = undefined;
            q.* = try mtl.Pipeline.init(device, mla, try std.fmt.bufPrint(&name, "glm_mla_absorb_{d}", .{c}), false);
        }
        p.attend = try mtl.Pipeline.init(device, mla, "glm_mla_attend", false);
        p.merge = try mtl.Pipeline.init(device, mla, "glm_mla_merge", false);
        p.index_key = try mtl.Pipeline.init(device, idx, "glm_index_key", false);
        p.index_scores = try mtl.Pipeline.init(device, idx, "glm_index_scores", false);
        p.index_scores_block = try mtl.Pipeline.init(device, idx, "glm_index_scores_block", false);
        p.topk = try mtl.Pipeline.init(device, idx, "glm_index_topk", false);
        p.embed = try mtl.Pipeline.init(device, glue, "glm_embed", false);
        p.embed_bf16 = try mtl.Pipeline.init(device, glue, "glm_embed_bf16", false);
        p.add_rms = try mtl.Pipeline.init(device, glue, "glm_add_rms", false);
        p.silu_mul = try mtl.Pipeline.init(device, glue, "glm_silu_mul", false);
        p.gather = try mtl.Pipeline.init(device, glue, "glm_gather", false);
        p.f32_to_bf16 = try mtl.Pipeline.init(device, glue, "glm_f32_to_bf16", false);
        p.exl3_silu_mul_bf16 = try mtl.Pipeline.init(device, glue, "glm_exl3_silu_mul_bf16", false);
        p.exl3_combine = try mtl.Pipeline.init(device, glue, "glm_exl3_combine", false);
        p.argmax_1rank = try mtl.Pipeline.init(device, glue, "glm_argmax_1rank", false);
        p.select = try mtl.Pipeline.init(device, rl, route.names[1], false);
        p.moe_jobs = try mtl.Pipeline.init(device, jl, "glm_moe_jobs", false);
        p.moe_jobs_prompt = try mtl.Pipeline.init(device, jl, "glm_moe_jobs_prompt", false);
        p.exl3_group_256 = null;
        p.exl3_group_prompt = null;
        p.exl3_rot_gu = null;
        p.exl3_gu2_m5 = null;
        p.exl3_gu2_m5_sk4 = null;
        p.exl3_gu2_m5_sk1 = null;
        p.exl3_gu2_m5_prompt = null;
        p.exl3_swiglu_rot = null;
        p.exl3_down_m5 = null;
        p.exl3_down_m5_sk4 = null;
        p.exl3_down_m5_sk1 = null;
        p.exl3_down_m5_prompt = null;
        p.exl3_down_combine = null;
        p.dense_m5_1 = null;
        p.dense_m5_8 = null;
        p.dense_m5_16 = null;
        p.dense_m5_1_sk16 = null;
        p.dense_m5_8_sk16 = null;
        p.dense_m5_prompt = null;
        p.mla_attend_m5 = null;
        p.mla_attend_m5_nosplit = null;
        p.mla_attend_m5_nosplit_bf16 = null;
        p.mla_absorb_m5 = null;
        p.mla_absorb_m5_bf16 = null;
        p.index_scores_m5 = null;
        if (device.tensorUnits()) {
            const m5_src = try frags.source(device, gpa, sources.glm_dsa_exl3_m5);
            defer gpa.free(m5_src);
            const m5 = try mtl.Library.fromSource(device, m5_src, opts);
            defer m5.deinit();
            p.exl3_group_256 = try mtl.Pipeline.init(device, m5, "glm_exl3_group_256", false);
            p.exl3_group_prompt = try mtl.Pipeline.init(device, m5, "glm_exl3_group_prompt", false);
            p.exl3_rot_gu = try mtl.Pipeline.init(device, m5, "glm_exl3_rotate_in_gu", false);
            p.exl3_gu2_m5 = try mtl.Pipeline.init(device, m5, "glm_exl3_matmul_gu2_m5", false);
            p.exl3_gu2_m5_sk4 = try mtl.Pipeline.init(device, m5, "glm_exl3_matmul_gu2_m5_sk4", false);
            p.exl3_gu2_m5_sk1 = try mtl.Pipeline.init(device, m5, "glm_exl3_matmul_gu2_m5_sk1", false);
            p.exl3_gu2_m5_prompt = try mtl.Pipeline.init(device, m5, "glm_exl3_matmul_gu2_m5_prompt", false);
            p.exl3_swiglu_rot = try mtl.Pipeline.init(device, m5, "glm_exl3_swiglu_rot", false);
            p.exl3_down_m5 = try mtl.Pipeline.init(device, m5, "glm_exl3_matmul_down_m5", false);
            p.exl3_down_m5_sk4 = try mtl.Pipeline.init(device, m5, "glm_exl3_matmul_down_m5_sk4", false);
            p.exl3_down_m5_sk1 = try mtl.Pipeline.init(device, m5, "glm_exl3_matmul_down_m5_sk1", false);
            p.exl3_down_m5_prompt = try mtl.Pipeline.init(device, m5, "glm_exl3_matmul_down_m5_prompt", false);
            p.exl3_down_combine = try mtl.Pipeline.init(device, m5, "glm_exl3_down_combine", false);
            const dm5_src = try frags.source(device, gpa, sources.glm_dsa_dense_m5);
            defer gpa.free(dm5_src);
            const dm5 = try mtl.Library.fromSource(device, dm5_src, opts);
            defer dm5.deinit();
            p.dense_m5_1 = try mtl.Pipeline.init(device, dm5, "glm_dense_m5_1", false);
            p.dense_m5_8 = try mtl.Pipeline.init(device, dm5, "glm_dense_m5_8", false);
            p.dense_m5_16 = try mtl.Pipeline.init(device, dm5, "glm_dense_m5_16", false);
            p.dense_m5_1_sk16 = try mtl.Pipeline.init(device, dm5, "glm_dense_m5_1_sk16", false);
            p.dense_m5_8_sk16 = try mtl.Pipeline.init(device, dm5, "glm_dense_m5_8_sk16", false);
            p.dense_m5_prompt = try mtl.Pipeline.init(device, dm5, "glm_dense_m5_prompt", false);
            const mm5_src = try frags.source(device, gpa, sources.glm_dsa_mla_m5);
            defer gpa.free(mm5_src);
            const mm5 = try mtl.Library.fromSource(device, mm5_src, opts);
            defer mm5.deinit();
            p.mla_attend_m5 = try mtl.Pipeline.init(device, mm5, "glm_mla_attend_m5", false);
            p.mla_attend_m5_nosplit = try mtl.Pipeline.init(device, mm5, "glm_mla_attend_m5_nosplit", false);
            p.mla_attend_m5_nosplit_bf16 = try mtl.Pipeline.init(device, mm5, "glm_mla_attend_m5_nosplit_bf16", false);
            p.mla_absorb_m5 = try mtl.Pipeline.init(device, mm5, "glm_mla_absorb_m5", false);
            p.mla_absorb_m5_bf16 = try mtl.Pipeline.init(device, mm5, "glm_mla_absorb_m5_bf16", false);
            p.index_scores_m5 = try mtl.Pipeline.init(device, mm5, "glm_index_scores_m5", false);
        }
        if (p.topk.maxThreads() < 1024 or p.moe_jobs_prompt.maxThreads() < 1024) return error.UnsupportedGlmPipeline;
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.prep.deinit();
        for (p.absorb) |q| q.deinit();
        inline for (.{ p.attend, p.merge, p.index_key, p.index_scores, p.index_scores_block, p.topk, p.embed, p.embed_bf16, p.add_rms, p.silu_mul, p.gather, p.f32_to_bf16, p.exl3_silu_mul_bf16, p.exl3_combine, p.argmax_1rank, p.select, p.moe_jobs, p.moe_jobs_prompt }) |q| q.deinit();
        inline for (.{ p.exl3_group_256, p.exl3_group_prompt, p.exl3_rot_gu, p.exl3_gu2_m5, p.exl3_gu2_m5_sk4, p.exl3_gu2_m5_sk1, p.exl3_gu2_m5_prompt, p.exl3_swiglu_rot, p.exl3_down_m5, p.exl3_down_m5_sk4, p.exl3_down_m5_sk1, p.exl3_down_m5_prompt, p.exl3_down_combine, p.dense_m5_1, p.dense_m5_8, p.dense_m5_16, p.dense_m5_1_sk16, p.dense_m5_8_sk16, p.dense_m5_prompt, p.mla_attend_m5, p.mla_attend_m5_nosplit, p.mla_attend_m5_nosplit_bf16, p.mla_absorb_m5, p.mla_absorb_m5_bf16, p.index_scores_m5 }) |opt| {
            if (opt) |q| q.deinit();
        }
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

/// Every head's latent query (W_uk^T q_nope) and roped q_rope for 1-16+ rows (M5 NAX when available).
pub fn absorb(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, weights: mtl.Buffer, rows: Ref, a: MlaArgs, qlat: Ref, qrope: Ref, inv: Ref) void {
    if (p.mla_absorb_m5 != null and @import("sys").c.getenv("GLM_MLA_LEGACY") == null) {
        e.setPipeline(p.mla_absorb_m5.?);
        bind(e, 0, q);
        e.setBuffer(weights, 0, 1);
        bind(e, 2, rows);
        e.setValue(a, 3);
        inline for (.{ qlat, qrope, inv }, 4..) |r, i| bind(e, i, r);
        e.dispatchGroups(.{ .width = 16, .height = a.heads, .depth = (a.rows + 15) / 16 }, .{ .width = 32 });
        return;
    }
    e.setPipeline(p.absorb[capacity(a.rows)]);
    bind(e, 0, q);
    e.setBuffer(weights, 0, 1);
    bind(e, 2, rows);
    e.setValue(a, 3);
    inline for (.{ qlat, qrope, inv }, 4..) |r, i| bind(e, i, r);
    e.dispatchGroups(.{ .width = 4, .height = a.heads }, .{ .width = 128 });
}

/// Each (row, head)'s splits over its key list, then the merge into the latent output (M5 NAX FlashMLA when available).
pub fn attend(p: *const Pipelines, e: mtl.ComputeEncoder, qlat: Ref, qrope: Ref, rows: Ref, keys: Ref, cache: Ref, a: MlaArgs, partial: Ref, olat: Ref) void {
    const use_m5 = @import("sys").c.getenv("GLM_MLA_LEGACY") == null;
    // For >= 32 rows (prefill), 2 head-blocks x rows >= 64 TGs saturates M5 Ultra without split-K partial/merge traffic.
    if (use_m5 and a.rows >= 32 and p.mla_attend_m5_nosplit != null) {
        e.setPipeline(p.mla_attend_m5_nosplit.?);
        inline for (.{ qlat, qrope, rows, keys, cache }, 0..) |r, i| bind(e, i, r);
        e.setValue(a, 5);
        bind(e, 6, olat);
        e.dispatchGroups(.{ .width = (a.heads + 31) / 32, .height = a.rows }, .{ .width = 256 });
        return;
    }
    if (use_m5 and p.mla_attend_m5 != null) {
        e.setPipeline(p.mla_attend_m5.?);
        inline for (.{ qlat, qrope, rows, keys, cache }, 0..) |r, i| bind(e, i, r);
        e.setValue(a, 5);
        bind(e, 6, partial);
        e.dispatchGroups(.{ .width = (a.heads + 31) / 32, .height = splits, .depth = a.rows }, .{ .width = 256 });
    } else {
        e.setPipeline(p.attend);
        inline for (.{ qlat, qrope, rows, keys, cache }, 0..) |r, i| bind(e, i, r);
        e.setValue(a, 5);
        bind(e, 6, partial);
        e.dispatchGroups(.{ .width = (a.heads + 3) / 4, .height = splits, .depth = a.rows }, .{ .width = 128 });
    }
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

/// The blocked scan's scores: M5 NAX (64 keys/TG) when available, else scalar blocked scan (256 keys/TG).
pub fn indexScoresBlock(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, proj: Ref, cache: Ref, rows: Ref, a: IndexArgs, score: Ref, inv: Ref, last_pos: u32) void {
    if (p.index_scores_m5 != null and @import("sys").c.getenv("GLM_MLA_LEGACY") == null) {
        e.setPipeline(p.index_scores_m5.?);
        inline for (.{ q, proj, cache, rows }, 0..) |r, i| bind(e, i, r);
        e.setValue(a, 4);
        bind(e, 5, score);
        bind(e, 6, inv);
        e.dispatchGroups(.{ .width = last_pos / 64 + 1, .height = a.rows }, .{ .width = 128 });
        return;
    }
    e.setPipeline(p.index_scores_block);
    inline for (.{ q, proj, cache, rows }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 4);
    bind(e, 5, score);
    bind(e, 6, inv);
    // glm_index_scores_block uses THREADS=128, BLOCK=2 => 256 keys per threadgroup.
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
    if (last_pos >= 2048) indexScoresBlock(p, e, q, proj, cache, rows, a, score, inv, last_pos);
    e.barrier();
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

/// Hidden rows from token ids: native bf16 embedding rows widened to fp32.
pub fn embedBf16(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, w: Ref, a: GlueArgs, h: Ref, rows: u32) void {
    e.setPipeline(p.embed_bf16);
    bind(e, 0, ids);
    bind(e, 1, w);
    e.setValue(a, 2);
    bind(e, 3, h);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
}

/// Convert fp32 rows (x_stride apart) to bf16 rows (y_stride apart).
pub fn f32ToBf16(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, a: GlueArgs, y: Ref, rows: u32) void {
    e.setPipeline(p.f32_to_bf16);
    bind(e, 0, x);
    e.setValue(a, 1);
    bind(e, 2, y);
    e.dispatchGroups(.{ .width = (a.width + 255) / 256, .height = rows }, .{ .width = 256 });
}

/// Unclamped SwiGLU of separate fp32 gate and up rows into bf16 activations.
pub fn exl3SiluMulBf16(p: *const Pipelines, e: mtl.ComputeEncoder, gate: Ref, up: Ref, a: GlueArgs, act: Ref, rows: u32) void {
    e.setPipeline(p.exl3_silu_mul_bf16);
    bind(e, 0, gate);
    bind(e, 1, up);
    e.setValue(a, 2);
    bind(e, 3, act);
    e.dispatchGroups(.{ .width = (a.width + 255) / 256, .height = rows }, .{ .width = 256 });
}

/// Combine topk weighted EXL3 down outputs plus shared expert output into fp32 out.
pub fn exl3Combine(p: *const Pipelines, e: mtl.ComputeEncoder, z: Ref, wts: Ref, shared_y: Ref, a: GlueArgs, out: Ref, rows: u32) void {
    e.setPipeline(p.exl3_combine);
    bind(e, 0, z);
    bind(e, 1, wts);
    bind(e, 2, shared_y);
    e.setValue(a, 3);
    bind(e, 4, out);
    e.dispatchGroups(.{ .width = (a.width + 255) / 256, .height = rows }, .{ .width = 256 });
}

/// Single-rank greedy argmax over fp32 logits[rows, width] into picks[rows].
pub fn argmax1(p: *const Pipelines, e: mtl.ComputeEncoder, logits: Ref, width: u32, rows: u32, picks: Ref) void {
    e.setPipeline(p.argmax_1rank);
    bind(e, 0, logits);
    e.setValue(GlueArgs{ .width = width, .x_stride = width, .y_stride = 1 }, 1);
    bind(e, 2, picks);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
}

pub fn exl3Group256(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, counts: Ref, members: Ref, meta: Ref, a: Exl3GroupArgs) void {
    e.setPipeline(p.exl3_group_256.?);
    inline for (.{ ids, counts, members, meta }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 4);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
}

pub fn exl3GroupPrompt(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, counts: Ref, members: Ref, meta: Ref, a: Exl3GroupArgs) void {
    e.setPipeline(p.exl3_group_prompt.?);
    inline for (.{ ids, counts, members, meta }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 4);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
}

pub fn exl3RotateInGu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, ids: Ref, desc_g: Ref, desc_u: Ref, rot_g: Ref, rot_u: Ref, a: Exl3RotArgs) void {
    e.setPipeline(p.exl3_rot_gu.?);
    inline for (.{ x, ids, desc_g, desc_u, rot_g, rot_u }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 6);
    e.dispatchGroups(.{ .width = a.k / 128, .height = a.pairs, .depth = 2 }, .{ .width = 32 });
}

fn exl3SkMode(rows: u32) u32 {
    _ = rows;
    if (@import("sys").c.getenv("GLM_EXL3_SK")) |v| {
        return std.fmt.parseInt(u32, std.mem.span(v), 10) catch 8;
    }
    return 8;
}

pub fn exl3MatmulGu2M5(p: *const Pipelines, e: mtl.ComputeEncoder, rot_g: Ref, rot_u: Ref, desc_g: Ref, desc_u: Ref, counts: Ref, members: Ref, meta: mtl.Buffer, sums_g: Ref, sums_u: Ref, a: Exl3MatmulArgs, rows: u32) void {
    const sk = exl3SkMode(rows);
    const pipe = if (sk == 1) p.exl3_gu2_m5_sk1.? else if (sk == 4) p.exl3_gu2_m5_sk4.? else p.exl3_gu2_m5.?;
    const threads: usize = if (sk == 1) 32 else if (sk == 4) 128 else 256;
    e.setPipeline(pipe);
    inline for (.{ rot_g, rot_u, desc_g, desc_u, counts, members }, 0..) |r, i| bind(e, i, r);
    e.setBuffer(meta, exl3_meta_active_off, 6);
    bind(e, 7, sums_g);
    bind(e, 8, sums_u);
    e.setValue(a, 9);
    e.dispatchIndirect(meta, 0, .{ .width = threads });
}

pub fn exl3SwigluRot(p: *const Pipelines, e: mtl.ComputeEncoder, sums_g: Ref, sums_u: Ref, desc_g: Ref, desc_u: Ref, desc_d: Ref, ids: Ref, rot_d: Ref, a: Exl3SwigluArgs) void {
    e.setPipeline(p.exl3_swiglu_rot.?);
    inline for (.{ sums_g, sums_u, desc_g, desc_u, desc_d, ids, rot_d }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 7);
    e.dispatchGroups(.{ .width = a.inter / 128, .height = a.pairs }, .{ .width = 64 });
}

pub fn exl3MatmulDownM5(p: *const Pipelines, e: mtl.ComputeEncoder, rot_d: Ref, desc_d: Ref, counts: Ref, members: Ref, meta: mtl.Buffer, sums_d: Ref, a: Exl3MatmulArgs, rows: u32) void {
    const sk = exl3SkMode(rows);
    const pipe = if (sk == 1) p.exl3_down_m5_sk1.? else if (sk == 4) p.exl3_down_m5_sk4.? else p.exl3_down_m5.?;
    const threads: usize = if (sk == 1) 32 else if (sk == 4) 128 else 256;
    e.setPipeline(pipe);
    inline for (.{ rot_d, desc_d, counts, members }, 0..) |r, i| bind(e, i, r);
    e.setBuffer(meta, exl3_meta_active_off, 4);
    bind(e, 5, sums_d);
    e.setValue(a, 6);
    e.dispatchIndirect(meta, exl3_meta_down_arg_off, .{ .width = threads });
}

pub fn exl3DownCombine(p: *const Pipelines, e: mtl.ComputeEncoder, sums_d: Ref, desc_d: Ref, ids: Ref, wts: Ref, shared: Ref, out: Ref, a: Exl3CombineArgs) void {
    e.setPipeline(p.exl3_down_combine.?);
    inline for (.{ sums_d, desc_d, ids, wts, shared, out }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 6);
    e.dispatchGroups(.{ .width = a.hidden / 128, .height = a.rows }, .{ .width = 32 });
}

pub fn denseM5(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, t: @import("../../core/exlr8_dense_gpu.zig").Tables, y: Ref, rows: u32, x_stride: usize, y_stride: usize, y_f32: bool) void {
    var pipe: mtl.Pipeline = undefined;
    var threads: usize = 256;
    if (rows <= 8 and t.count <= 32 and @import("sys").c.getenv("GLM_DENSE_SK8") == null) {
        pipe = if (rows == 1) p.dense_m5_1_sk16.? else p.dense_m5_8_sk16.?;
        threads = 512;
    } else {
        pipe = if (rows == 1) p.dense_m5_1.? else if (rows <= 8) p.dense_m5_8.? else p.dense_m5_16.?;
        threads = 256;
    }
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(@import("../../core/exlr8_job.zig").Rows{ .rows = rows, .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.dispatchGroups(.{ .width = t.count }, .{ .width = threads });
}

/// Prompt-window absorb writing BF16 qlat (halves L1 footprint and eliminates float->bfloat cast in attend).
pub fn absorbPromptBf16(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, weights: mtl.Buffer, rows: Ref, a: MlaArgs, qlat_bf16: Ref, qrope: Ref, inv: Ref) void {
    e.setPipeline(p.mla_absorb_m5_bf16.?);
    bind(e, 0, q);
    e.setBuffer(weights, 0, 1);
    bind(e, 2, rows);
    e.setValue(a, 3);
    inline for (.{ qlat_bf16, qrope, inv }, 4..) |r, i| bind(e, i, r);
    e.dispatchGroups(.{ .width = 16, .height = a.heads, .depth = (a.rows + 15) / 16 }, .{ .width = 32 });
}

/// Prompt-window single-pass FlashMLA reading BF16 qlat and writing normalized olat directly.
pub fn attendPromptBf16(p: *const Pipelines, e: mtl.ComputeEncoder, qlat_bf16: Ref, qrope: Ref, rows: Ref, keys: Ref, cache: Ref, a: MlaArgs, olat: Ref) void {
    e.setPipeline(p.mla_attend_m5_nosplit_bf16.?);
    inline for (.{ qlat_bf16, qrope, rows, keys, cache }, 0..) |r, i| bind(e, i, r);
    e.setValue(a, 5);
    bind(e, 6, olat);
    e.dispatchGroups(.{ .width = (a.heads + 31) / 32, .height = a.rows }, .{ .width = 256 });
}

pub fn exl3MatmulGu2M5Prompt(p: *const Pipelines, e: mtl.ComputeEncoder, rot_g: Ref, rot_u: Ref, desc_g: Ref, desc_u: Ref, counts: Ref, members: Ref, meta: mtl.Buffer, sums_g: Ref, sums_u: Ref, a: Exl3MatmulArgs) void {
    e.setPipeline(p.exl3_gu2_m5_prompt.?);
    inline for (.{ rot_g, rot_u, desc_g, desc_u, counts, members }, 0..) |r, i| bind(e, i, r);
    e.setBuffer(meta, exl3_meta_active_off, 6);
    bind(e, 7, sums_g);
    bind(e, 8, sums_u);
    e.setValue(a, 9);
    e.dispatchIndirect(meta, 0, .{ .width = 128 });
}

pub fn exl3MatmulDownM5Prompt(p: *const Pipelines, e: mtl.ComputeEncoder, rot_d: Ref, desc_d: Ref, counts: Ref, members: Ref, meta: mtl.Buffer, sums_d: Ref, a: Exl3MatmulArgs) void {
    e.setPipeline(p.exl3_down_m5_prompt.?);
    inline for (.{ rot_d, desc_d, counts, members }, 0..) |r, i| bind(e, i, r);
    e.setBuffer(meta, exl3_meta_active_off, 4);
    bind(e, 5, sums_d);
    e.setValue(a, 6);
    e.dispatchIndirect(meta, exl3_meta_down_arg_off, .{ .width = 128 });
}

pub fn denseM5Prompt(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, t: @import("../../core/exlr8_dense_gpu.zig").Tables, y: Ref, rows: u32, x_stride: usize, y_stride: usize, y_f32: bool) void {
    e.setPipeline(p.dense_m5_prompt.?);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(t.weights, 0, 1);
    e.setBuffer(t.jobs, 0, 2);
    e.setBuffer(t.groups, t.groups_off, 3);
    e.setValue(@import("../../core/exlr8_job.zig").Rows{ .rows = rows, .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(y_f32) }, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.dispatchGroups(.{ .width = t.count, .height = (rows + 63) / 64 }, .{ .width = 128 });
}

pub const route_select = route.select;
pub const RouteOutputs = route.Outputs;
