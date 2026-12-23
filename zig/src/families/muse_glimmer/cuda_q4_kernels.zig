//! Muse-Glimmer-1.5-30B CUDA fractional_q4 MMA, fused post-norm+cvec+tap, and Split-KV GQA launch wrappers.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const kern = @import("cuda_kernels.zig");
const attn_k = @import("cuda_attn_kernels.zig");

const Dtype = cfg_mod.Dtype;

pub const q4_mma_threads: u32 = 128;
pub const q4_repack_threads: u32 = 256;
pub const splitkv_max_splits: u32 = 16;
pub const splitk_max_rows: u32 = @import("cuda_q4_projection.zig").splitk_max_rows;

pub const Q4Ops = struct {
    q4_mod: cuda.Module,
    repack_mma: cuda.Function,
    embed_lookup: cuda.Function,
    block_embed_raw: cuda.Function,
    gemm_mma: cuda.Function,
    gemm_mma_bn64: cuda.Function,
    splitk_reduce: cuda.Function,
    qkvg_mma: cuda.Function,
    qkvg_m64: cuda.Function,
    qkvg_splitk_reduce: cuda.Function,
    gate_up_swiglu_mma: cuda.Function,
    gate_up_swiglu_m64: cuda.Function,
    gemm_mma_m64: cuda.Function,
    rope_kv_write_fast: cuda.Function,
    post_norm_residual_fused: cuda.Function,
    gqa_decode_splitkv: cuda.Function,
    gqa_reduce_gated: cuda.Function,
    gqa_prefill_flash: cuda.Function,
    gqa_flash_mma: cuda.Function,

    pub fn load(d: *const cuda.Driver, base: *const kern.Ops) !Q4Ops {
        if (!kern.available) return error.BuiltWithoutKernels;
        return loadImage(d, base, kern.images.q4);
    }

    pub fn loadImage(d: *const cuda.Driver, base: *const kern.Ops, q4_image: []const u8) !Q4Ops {
        var q4_mod = try cuda.Module.load(d, q4_image);
        errdefer q4_mod.unload();
        return .{
            .q4_mod = q4_mod,
            .repack_mma = try q4_mod.function("tf_mg_q4_repack_mma"),
            .embed_lookup = try q4_mod.function("tf_mg_q4_embed_lookup"),
            .block_embed_raw = try q4_mod.function("tf_mg_q4_block_embed_raw"),
            .gemm_mma = try q4_mod.function("tf_mg_q4_gemm_mma"),
            .gemm_mma_bn64 = try q4_mod.function("tf_mg_q4_gemm_mma_bn64"),
            .splitk_reduce = try q4_mod.function("tf_mg_q4_splitk_reduce"),
            .qkvg_mma = try q4_mod.function("tf_mg_q4_qkvg_mma"),
            .qkvg_m64 = try q4_mod.function("tf_mg_q4_qkvg_m64"),
            .qkvg_splitk_reduce = try q4_mod.function("tf_mg_q4_qkvg_splitk_reduce"),
            .gate_up_swiglu_mma = try q4_mod.function("tf_mg_q4_gate_up_swiglu_mma"),
            .gate_up_swiglu_m64 = try q4_mod.function("tf_mg_q4_gate_up_swiglu_m64"),
            .gemm_mma_m64 = try q4_mod.function("tf_mg_q4_gemm_mma_m64"),
            .rope_kv_write_fast = try base.ops_mod.function("tf_mg_rope_neox_kv_write_fast"),
            .post_norm_residual_fused = try base.ops_mod.function("tf_mg_post_norm_residual_fused"),
            .gqa_decode_splitkv = try base.attn_mod.function("tf_mg_gqa_decode_splitkv"),
            .gqa_reduce_gated = try base.attn_mod.function("tf_mg_gqa_reduce_gated"),
            .gqa_prefill_flash = try base.attn_mod.function("tf_mg_gqa_prefill_flash"),
            .gqa_flash_mma = try base.attn_mod.function("tf_mg_gqa_flash_mma"),
        };
    }

    pub fn unload(o: *Q4Ops) void {
        o.q4_mod.unload();
        o.* = undefined;
    }

    pub fn launchRepackMma(
        o: *const Q4Ops,
        s: cuda.Stream,
        src_packed: u64,
        src_scale: u64,
        src_offset: u64,
        dst_mma: u64,
        dst_so: u64,
        n_offset: u32,
        rows_chunk: u32,
        n_total: u32,
        k: u32,
    ) !void {
        if (rows_chunk == 0) return;
        const tiles: u32 = (rows_chunk + 7) >> 3;
        const k_tiles: u32 = k >> 5;
        const kt_blocks: u32 = (k_tiles + 7) >> 3;
        var a: cuda.Args = .{};
        a.add(src_packed);
        a.add(src_scale);
        a.add(src_offset);
        a.add(dst_mma);
        a.add(dst_so);
        a.add(@as(i32, @intCast(n_offset)));
        a.add(@as(i32, @intCast(rows_chunk)));
        a.add(@as(i32, @intCast(n_total)));
        a.add(@as(i32, @intCast(k)));
        try cuda.launch.launch(o.repack_mma, .{ .grid = .{ .x = kt_blocks, .y = tiles }, .block = .{ .x = q4_repack_threads } }, s, &a);
    }

    pub fn launchEmbed(
        o: *const Q4Ops,
        s: cuda.Stream,
        rows: u32,
        w_packed: u64,
        w_scale: u64,
        w_offset: u64,
        ids: u64,
        out: u64,
        hidden: u32,
        vocab: u32,
        eps: f32,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(w_packed);
        a.add(w_scale);
        a.add(w_offset);
        a.add(ids);
        a.add(out);
        a.add(@as(i32, @intCast(hidden)));
        a.add(@as(i32, @intCast(vocab)));
        a.add(eps);
        try cuda.launch.launch(o.embed_lookup, .{ .grid = .{ .x = rows }, .block = .{ .x = kern.ops_threads } }, s, &a);
    }

    pub fn launchBlockEmbedRaw(
        o: *const Q4Ops,
        s: cuda.Stream,
        w_packed: u64,
        w_scale: u64,
        w_offset: u64,
        anchor_dev: u64,
        out: u64,
        hidden: u32,
        vocab: u32,
        block: u32,
        mask_tok: u32,
    ) !void {
        if (block == 0) return;
        const gx: u32 = (hidden + kern.ops_threads - 1) / kern.ops_threads;
        var a: cuda.Args = .{};
        a.add(w_packed);
        a.add(w_scale);
        a.add(w_offset);
        a.add(anchor_dev);
        a.add(out);
        a.add(@as(i32, @intCast(hidden)));
        a.add(@as(i32, @intCast(vocab)));
        a.add(@as(i32, @intCast(block)));
        a.add(mask_tok);
        try cuda.launch.launch(o.block_embed_raw, .{ .grid = .{ .x = gx, .y = block }, .block = .{ .x = kern.ops_threads } }, s, &a);
    }

    pub const launchGemm = @import("cuda_q4_projection.zig").launchGemm;
    pub const launchGemmEx = @import("cuda_q4_projection.zig").launchGemmEx;
    pub const launchGemmRawSplitk = @import("cuda_q4_projection.zig").launchGemmRawSplitk;
    pub const launchQkvg = @import("cuda_q4_projection.zig").launchQkvg;
    pub const launchQkvgEx = @import("cuda_q4_projection.zig").launchQkvgEx;
    pub const launchGemmExRows = @import("cuda_q4_projection.zig").launchGemmExRows;
    pub const launchQkvgExRows = @import("cuda_q4_projection.zig").launchQkvgExRows;

    pub fn launchGateUpSwiglu(
        o: *const Q4Ops,
        s: cuda.Stream,
        x: u64,
        w_gate: u64,
        so_gate: u64,
        w_up: u64,
        so_up: u64,
        out: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w_gate);
        a.add(so_gate);
        a.add(w_up);
        a.add(so_up);
        a.add(out);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(k)));
        if (m > 16) {
            const gx: u32 = (m + 63) >> 6;
            const gy: u32 = (n + 31) >> 5;
            try cuda.launch.launch(o.gate_up_swiglu_m64, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 128 } }, s, &a);
        } else {
            const gx: u32 = (n + 31) >> 5;
            const gy: u32 = (m + 15) >> 4;
            try cuda.launch.launch(o.gate_up_swiglu_mma, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 128 } }, s, &a);
        }
    }

    pub fn launchPostNormResidualFused(
        o: *const Q4Ops,
        s: cuda.Stream,
        rows: u32,
        residual: u64,
        sublayer: u64,
        post_w: u64,
        cvec_dir: u64,
        cvec_scale: f32,
        tap_out: u64,
        ntaps: u32,
        tap_idx: i32,
        next_w: u64,
        next_out: u64,
        hidden: u32,
        post_eps: f32,
        next_eps: f32,
        next_centered: bool,
        dtype: Dtype,
    ) !void {
        return o.launchPostNormResidualFusedEx(s, rows, residual, sublayer, post_w, cvec_dir, cvec_scale, tap_out, ntaps, tap_idx, next_w, next_out, hidden, post_eps, next_eps, next_centered, dtype, 0, 1);
    }

    pub fn launchPostNormResidualFusedEx(
        o: *const Q4Ops,
        s: cuda.Stream,
        rows: u32,
        residual: u64,
        sublayer: u64,
        post_w: u64,
        cvec_dir: u64,
        cvec_scale: f32,
        tap_out: u64,
        ntaps: u32,
        tap_idx: i32,
        next_w: u64,
        next_out: u64,
        hidden: u32,
        post_eps: f32,
        next_eps: f32,
        next_centered: bool,
        dtype: Dtype,
        sk_part: u64,
        sk_splits: u32,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(residual);
        a.add(sublayer);
        a.add(post_w);
        a.add(cvec_dir);
        a.add(cvec_scale);
        a.add(tap_out);
        a.add(@as(i32, @intCast(ntaps)));
        a.add(tap_idx);
        a.add(next_w);
        a.add(next_out);
        a.add(@as(i32, @intCast(hidden)));
        a.add(post_eps);
        a.add(next_eps);
        a.add(@as(i32, @intFromBool(next_centered)));
        a.add(dtype.isFp16());
        a.add(sk_part);
        a.add(@as(i32, @intCast(sk_splits)));
        a.add(@as(i32, @intCast(rows)));
        try cuda.launch.launch(o.post_norm_residual_fused, .{ .grid = .{ .x = rows }, .block = .{ .x = 512 } }, s, &a);
    }

    pub fn launchGqaSplitKvGated(
        o: *const Q4Ops,
        s: cuda.Stream,
        rows: u32,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        gate: u64,
        out: u64,
        positions: u64,
        part_o: u64,
        part_m: u64,
        part_l: u64,
        q_heads: u32,
        kv_heads: u32,
        kv_slots: u64,
        ring_window: u32,
        splits: u32,
        sm_scale: f32,
        dtype: Dtype,
    ) !void {
        return attn_k.launchGqaSplitKvGated(o, s, rows, q, k_cache, v_cache, gate, out, positions, part_o, part_m, part_l, q_heads, kv_heads, kv_slots, ring_window, splits, sm_scale, dtype);
    }

    pub fn launchGqaPrefillFlash(
        o: *const Q4Ops,
        s: cuda.Stream,
        rows: u32,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        gate: u64,
        out: u64,
        positions: u64,
        q_heads: u32,
        kv_heads: u32,
        kv_slots: u64,
        ring_window: u32,
        sm_scale: f32,
        dtype: Dtype,
    ) !void {
        return attn_k.launchGqaPrefillFlash(o, s, rows, q, k_cache, v_cache, gate, out, positions, q_heads, kv_heads, kv_slots, ring_window, sm_scale, dtype);
    }

    pub fn launchGqaFlashMmaEx(o: *const Q4Ops, s: cuda.Stream, rows: u32, q: u64, k_cache: u64, v_cache: u64, gate: u64, out: u64, positions: u64, tree_masks: u64, tree_base_dev: u64, part_o: u64, part_m: u64, part_l: u64, q_heads: u32, kv_heads: u32, kv_slots: u64, ring_window: u32, splits: u32, sm_scale: f32) !void {
        return attn_k.launchGqaFlashMmaEx(o, s, rows, q, k_cache, v_cache, gate, out, positions, tree_masks, tree_base_dev, part_o, part_m, part_l, q_heads, kv_heads, kv_slots, ring_window, splits, sm_scale);
    }

    pub fn launchGqaFlashMma(
        o: *const Q4Ops,
        s: cuda.Stream,
        rows: u32,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        gate: u64,
        out: u64,
        positions: u64,
        part_o: u64,
        part_m: u64,
        part_l: u64,
        q_heads: u32,
        kv_heads: u32,
        kv_slots: u64,
        ring_window: u32,
        splits: u32,
        sm_scale: f32,
    ) !void {
        return attn_k.launchGqaFlashMma(o, s, rows, q, k_cache, v_cache, gate, out, positions, part_o, part_m, part_l, q_heads, kv_heads, kv_slots, ring_window, splits, sm_scale);
    }

    pub fn launchRopeKvWriteFast(
        o: *const Q4Ops,
        s: cuda.Stream,
        rows: u32,
        q_io: u64,
        k_in: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        positions: u64,
        inv_freq: u64,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        kv_slots: u64,
        ring_window: u32,
        qk_scale: f32,
        eps: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(q_io);
        a.add(k_in);
        a.add(v_in);
        a.add(k_cache);
        a.add(v_cache);
        a.add(positions);
        a.add(inv_freq);
        a.add(@as(i32, @intCast(q_heads)));
        a.add(@as(i32, @intCast(kv_heads)));
        a.add(@as(i32, @intCast(head_dim)));
        a.add(@as(i64, @intCast(kv_slots)));
        a.add(@as(i32, @intCast(ring_window)));
        a.add(qk_scale);
        a.add(eps);
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.rope_kv_write_fast, .{ .grid = .{ .x = q_heads + kv_heads, .y = rows }, .block = .{ .x = head_dim >> 1 } }, s, &a);
    }
};
