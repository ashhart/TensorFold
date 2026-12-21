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

/// W4A8 prompt-GEMM scratch: quantized activations + per-64-group scales/sums. Zeroed pointers
/// (or `enabled == false`) keep every caller on the bf16 lane.
pub const A8Scratch = struct {
    enabled: bool = false,
    xq: u64 = 0,
    xa: u64 = 0,
    xs: u64 = 0,
    gate_tmp: u64 = 0,
    up_tmp: u64 = 0,
    exceptional: u64 = 0,
};

/// Opt-in via TF_Q4_PROMPT_A8=1: route m>16 prompt projections through the W4A8 int8 lane.
pub fn a8Enabled() bool {
    return if (std.c.getenv("TF_Q4_PROMPT_A8")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
}

pub const Q4Ops = struct {
    q4_mod: cuda.Module,
    base: *const kern.Ops,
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
    quantize_a8: cuda.Function,
    gemm_mma_m64_a8: cuda.Function,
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
            .base = base,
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
            .quantize_a8 = try q4_mod.function("tf_mg_q4_quantize_a8"),
            .gemm_mma_m64_a8 = try q4_mod.function("tf_mg_q4_gemm_mma_m64_a8"),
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

    pub fn launchGemm(
        o: *const Q4Ops,
        s: cuda.Stream,
        x: u64,
        w_mma: u64,
        w_so: u64,
        out: u64,
        m: u32,
        n: u32,
        k: u32,
        out_f32: bool,
    ) !void {
        return o.launchGemmEx(s, x, w_mma, w_so, out, 0, m, n, k, out_f32, 1, .{});
    }

    pub fn launchGemmEx(
        o: *const Q4Ops,
        s: cuda.Stream,
        x: u64,
        w_mma: u64,
        w_so: u64,
        out: u64,
        splitk_buf: u64,
        m: u32,
        n: u32,
        k: u32,
        out_f32: bool,
        req_splits: u32,
        a8: A8Scratch,
    ) !void {
        if (m == 0 or n == 0 or k == 0) return;
        const splits: u32 = if (m <= 16 and splitk_buf != 0 and req_splits > 1 and (k >> 8) >= req_splits) req_splits else 1;
        const dst: u64 = if (splits > 1) splitk_buf else out;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w_mma);
        a.add(w_so);
        a.add(dst);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intFromBool(out_f32)));
        a.add(@as(i32, @intCast(splits)));
        if (m > 16) {
            const gx: u32 = (m + 63) >> 6;
            const gy: u32 = (n + 63) >> 6;
            if (a8.enabled and a8.xq != 0 and !out_f32 and (k & 255) == 0) {
                try o.quantizeA8(s, x, a8, m, k);
                try o.gemmA8(s, a8, w_mma, w_so, dst, m, n, k);
            } else {
                try cuda.launch.launch(o.gemm_mma_m64, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 128 } }, s, &a);
            }
        } else if (n >= 32768 and splits == 1) {
            const gx: u32 = (n + 127) >> 7;
            const gy: u32 = (m + 15) >> 4;
            try cuda.launch.launch(o.gemm_mma, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 256 } }, s, &a);
        } else {
            const gx: u32 = (n + 63) >> 6;
            const gy: u32 = (m + 15) >> 4;
            try cuda.launch.launch(o.gemm_mma_bn64, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 256 } }, s, &a);
        }
        if (splits > 1) {
            const elems: i64 = @as(i64, m) * @as(i64, n);
            const gx_r: u32 = @intCast((@as(u64, @intCast(elems)) + 255) >> 8);
            var ar: cuda.Args = .{};
            ar.add(splitk_buf);
            ar.add(out);
            ar.add(elems);
            ar.add(@as(i32, @intCast(splits)));
            ar.add(@as(i32, @intFromBool(out_f32)));
            try cuda.launch.launch(o.splitk_reduce, .{ .grid = .{ .x = gx_r }, .block = .{ .x = 256 } }, s, &ar);
        }
    }

    /// Quantize bf16 rows (natural k order) into the W4A8 scratch: xq bytes, per-64-group
    /// scale (amax/127) and fp32 sum of x. Grid (rows, ceil(K/256)), one warp a group.
    fn quantizeA8(o: *const Q4Ops, s: cuda.Stream, x: u64, a8: A8Scratch, m: u32, k: u32) !void {
        const kg: u32 = k >> 6;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(a8.xq);
        a.add(a8.xa);
        a.add(a8.xs);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(k)));
        a.add(a8.exceptional);
        try cuda.launch.launch(o.quantize_a8, .{ .grid = .{ .x = m, .y = (kg + 3) >> 2 }, .block = .{ .x = 128 } }, s, &a);
    }

    /// One m>16 projection on the W4A8 lane (k must be a multiple of 256; the a8 kernel only
    /// writes bf16, so f32 outputs stay on the bf16 lane). Caller provisions the scratch.
    fn gemmA8(o: *const Q4Ops, s: cuda.Stream, a8: A8Scratch, w_mma: u64, w_so: u64, dst: u64, m: u32, n: u32, k: u32) !void {
        var a: cuda.Args = .{};
        a.add(a8.xq);
        a.add(a8.xa);
        a.add(a8.xs);
        a.add(w_mma);
        a.add(w_so);
        a.add(dst);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(k)));
        try cuda.launch.launch(o.gemm_mma_m64_a8, .{ .grid = .{ .x = (m + 63) >> 6, .y = (n + 63) >> 6 }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Launch GEMM into `splitk_buf` without reduction when `m <= 32` and `splits > 1`; returns effective splits.
    pub fn launchGemmRawSplitk(
        o: *const Q4Ops,
        s: cuda.Stream,
        x: u64,
        w_mma: u64,
        w_so: u64,
        out: u64,
        splitk_buf: u64,
        m: u32,
        n: u32,
        k: u32,
        out_f32: bool,
        req_splits: u32,
        a8: A8Scratch,
    ) !u32 {
        if (m == 0 or n == 0 or k == 0) return 1;
        const splits: u32 = if (m <= 16 and splitk_buf != 0 and req_splits > 1 and (k >> 8) >= req_splits) req_splits else 1;
        const dst: u64 = if (splits > 1) splitk_buf else out;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w_mma);
        a.add(w_so);
        a.add(dst);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intFromBool(out_f32)));
        a.add(@as(i32, @intCast(splits)));
        if (m > 16) {
            const gx: u32 = (m + 63) >> 6;
            const gy: u32 = (n + 63) >> 6;
            if (a8.enabled and a8.xq != 0 and !out_f32 and (k & 255) == 0) {
                try o.quantizeA8(s, x, a8, m, k);
                try o.gemmA8(s, a8, w_mma, w_so, dst, m, n, k);
            } else {
                try cuda.launch.launch(o.gemm_mma_m64, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 128 } }, s, &a);
            }
        } else {
            const gx: u32 = (n + 63) >> 6;
            const gy: u32 = (m + 15) >> 4;
            try cuda.launch.launch(o.gemm_mma_bn64, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 256 } }, s, &a);
        }
        return splits;
    }

    pub fn launchQkvg(
        o: *const Q4Ops,
        s: cuda.Stream,
        x: u64,
        wq: u64,
        soq: u64,
        oq: u64,
        nq: u32,
        wk: u64,
        sok: u64,
        ok: u64,
        nk: u32,
        wv: u64,
        sov: u64,
        ov: u64,
        nv: u32,
        wg: u64,
        sog: u64,
        og: u64,
        ng: u32,
        m: u32,
        k: u32,
    ) !void {
        return o.launchQkvgEx(s, x, wq, soq, oq, nq, wk, sok, ok, nk, wv, sov, ov, nv, wg, sog, og, ng, 0, m, k, 1, .{});
    }

    pub fn launchQkvgEx(
        o: *const Q4Ops,
        s: cuda.Stream,
        x: u64,
        wq: u64,
        soq: u64,
        oq: u64,
        nq: u32,
        wk: u64,
        sok: u64,
        ok: u64,
        nk: u32,
        wv: u64,
        sov: u64,
        ov: u64,
        nv: u32,
        wg: u64,
        sog: u64,
        og: u64,
        ng: u32,
        sk_buf: u64,
        m: u32,
        k: u32,
        req_splits: u32,
        a8: A8Scratch,
    ) !void {
        if (m == 0) return;
        if (m > 16) {
            if (a8.enabled and a8.xq != 0 and (k & 255) == 0) {
                // Quantize the shared bf16 input once, then run the four projections as
                // separate W4A8 GEMMs (they write disjoint bf16 outputs).
                try o.quantizeA8(s, x, a8, m, k);
                try o.gemmA8(s, a8, wq, soq, oq, m, nq, k);
                try o.gemmA8(s, a8, wk, sok, ok, m, nk, k);
                try o.gemmA8(s, a8, wv, sov, ov, m, nv, k);
                try o.gemmA8(s, a8, wg, sog, og, m, ng, k);
                return;
            }
            const gy_p: u32 = ((nq + 63) >> 6) + ((nk + 63) >> 6) + ((nv + 63) >> 6) + ((ng + 63) >> 6);
            const gx_p: u32 = (m + 63) >> 6;
            var ap: cuda.Args = .{};
            ap.add(x);
            ap.add(wq);
            ap.add(soq);
            ap.add(oq);
            ap.add(@as(i32, @intCast(nq)));
            ap.add(wk);
            ap.add(sok);
            ap.add(ok);
            ap.add(@as(i32, @intCast(nk)));
            ap.add(wv);
            ap.add(sov);
            ap.add(ov);
            ap.add(@as(i32, @intCast(nv)));
            ap.add(wg);
            ap.add(sog);
            ap.add(og);
            ap.add(@as(i32, @intCast(ng)));
            ap.add(@as(i32, @intCast(m)));
            ap.add(@as(i32, @intCast(k)));
            try cuda.launch.launch(o.qkvg_m64, .{ .grid = .{ .x = gx_p, .y = gy_p }, .block = .{ .x = 128 } }, s, &ap);
            return;
        }
        const splits: u32 = if (sk_buf != 0 and req_splits > 1 and (k >> 8) >= req_splits) req_splits else 1;
        const gx: u32 = ((nq + 63) >> 6) + ((nk + 63) >> 6) + ((nv + 63) >> 6) + ((ng + 63) >> 6);
        const gy: u32 = (m + 15) >> 4;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(wq);
        a.add(soq);
        a.add(oq);
        a.add(@as(i32, @intCast(nq)));
        a.add(wk);
        a.add(sok);
        a.add(ok);
        a.add(@as(i32, @intCast(nk)));
        a.add(wv);
        a.add(sov);
        a.add(ov);
        a.add(@as(i32, @intCast(nv)));
        a.add(wg);
        a.add(sog);
        a.add(og);
        a.add(@as(i32, @intCast(ng)));
        a.add(sk_buf);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intCast(splits)));
        try cuda.launch.launch(o.qkvg_mma, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 256 } }, s, &a);
        if (splits > 1) {
            const n4: u32 = (nq + nk + nv + ng) >> 2;
            const gx_r: u32 = (n4 + 255) >> 8;
            var ar: cuda.Args = .{};
            ar.add(sk_buf);
            ar.add(oq);
            ar.add(@as(i32, @intCast(nq)));
            ar.add(ok);
            ar.add(@as(i32, @intCast(nk)));
            ar.add(ov);
            ar.add(@as(i32, @intCast(nv)));
            ar.add(og);
            ar.add(@as(i32, @intCast(ng)));
            ar.add(@as(i32, @intCast(m)));
            ar.add(@as(i32, @intCast(splits)));
            try cuda.launch.launch(o.qkvg_splitk_reduce, .{ .grid = .{ .x = gx_r, .y = m }, .block = .{ .x = 256 } }, s, &ar);
        }
    }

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
        a8: A8Scratch,
    ) !void {
        if (m == 0) return;
        if (a8.enabled and a8.xq != 0 and a8.gate_tmp != 0 and a8.up_tmp != 0 and (k & 255) == 0) {
            try o.quantizeA8(s, x, a8, m, k);
            try o.gemmA8(s, a8, w_gate, so_gate, a8.gate_tmp, m, n, k);
            try o.gemmA8(s, a8, w_up, so_up, a8.up_tmp, m, n, k);
            try o.base.launchSwiglu(s, a8.gate_tmp, a8.up_tmp, out, @as(u64, m) * n, .bf16);
            return;
        }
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
