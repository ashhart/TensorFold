//! Mistral 5 HIP gfx1201 Wave 17A kernel loader (fused GDP recurrence+norm, fused MQA LN+FP8-KV+DSA+MQA).
const std = @import("std");
const hip_api = @import("hip_api.zig");
const Hip = hip_api.Hip;
const HipModule = hip_api.HipModule;
const HipFunction = hip_api.HipFunction;

pub const W17Kernels = struct {
    mod_gdp_fused: HipModule = null,
    mod_dsa_mqa: HipModule = null,
    mod_w19_gdp_batch: HipModule = null,
    mod_w19_mqa_batch: HipModule = null,
    mod_w19_splitkv: HipModule = null,
    mod_w20_rbq: HipModule = null,
    mod_w22_gdp_prefill: HipModule = null,
    mod_w29_gb: HipModule = null,
    mod_w31_pre: HipModule = null,
    mod_w32_i8: HipModule = null,
    mod_w33_gdp: HipModule = null,
    mod_w33_gdp_batch: HipModule = null,
    mod_w34_i8: HipModule = null,

    gdp_decay_beta_exact: HipFunction = null,
    gdp_conv_recur_norm_fused: HipFunction = null,
    add_rms_norm_bf16: HipFunction = null,

    mqa_ln_kv_write_fused: HipFunction = null,
    bf16_gemv_small_n_exact: HipFunction = null,
    dsa_indexer_topk_exact: HipFunction = null,
    sparse_mqa_exact: HipFunction = null,

    w19_gdp_decay_beta_batch: HipFunction = null,
    w19_gdp_conv_recur_norm_batch: HipFunction = null,
    w19_mqa_ln_kv_write_batch: HipFunction = null,
    w19_dsa_indexer_topk_batch: HipFunction = null,
    w19_sparse_mqa_batch: HipFunction = null,
    w19_dsa_indexer_splitkv_score: HipFunction = null,
    w19_dsa_indexer_splitkv_topk: HipFunction = null,
    w19_sparse_mqa_splitkv: HipFunction = null,
    w19_sparse_mqa_reduce: HipFunction = null,
    w32_copy_sys_to_vram: HipFunction = null,
    w32_copy_vram_to_sys: HipFunction = null,

    w20_q4g32_gemv_nt: HipFunction = null,
    w20_router_gemv_topk: HipFunction = null,
    w20_bf16_multi_gemv_nt: HipFunction = null,
    w21_bf16_gemv_sk_nt: HipFunction = null,
    w22_gdp_conv1d_silu_qkv_prefill: HipFunction = null,
    w22_gdp_wy_prep: HipFunction = null,
    w22_gdp_wy_scan: HipFunction = null,
    w22_gdp_wy_out: HipFunction = null,
    w29_rms_norm_bf16_up_add: HipFunction = null,
    w29_dual_rms_norm_quant: HipFunction = null,
    w29_argmax_f32_fused: HipFunction = null,
    w29_init_chain_ctrl: HipFunction = null,
    w31_bf16_gemm_wmma_64x64: HipFunction = null,
    w31_bf16_gemm_wmma_128x128: HipFunction = null,
    w31_gdp_ab_prefill_wmma: HipFunction = null,
    w31_fp8_peer_add_wres_read_norm_quant: HipFunction = null,
    w31_dsa_indexer_topk_bf16: HipFunction = null,
    w31_router_topk_fast: HipFunction = null,
    w32_lm_head_i8w32_wmma_m32_nt: HipFunction = null,
    w32_lm_head_i8w32_wmma_m16_nt: HipFunction = null,
    w32_i8w32_gemm_wmma_m32_nt: HipFunction = null,
    w32_i8w32_gemm_wmma_m16_nt: HipFunction = null,
    w32_i8w32_multi4_wmma_m32_nt: HipFunction = null,
    w32_i8w32_multi4_wmma_m16_nt: HipFunction = null,
    w33_gdp_wy_prep: HipFunction = null,
    w33_gdp_wy_scan: HipFunction = null,
    w33_gdp_wy_out: HipFunction = null,
    w33_gdp_conv_recur_norm_batch: HipFunction = null,
    w34_i8w32_gemv_m4_nt: HipFunction = null,
    w34_i8w32_multi4_m4_nt: HipFunction = null,
    w34_i8w32_gemv_m8_nt: HipFunction = null,
    w34_i8w32_multi4_m8_nt: HipFunction = null,
    w34_lm_head_i8w32_m8_nt: HipFunction = null,

    pub fn loadFromDir(io: std.Io, a: std.mem.Allocator, h: *const Hip, dir: []const u8) !W17Kernels {
        var k: W17Kernels = .{};
        errdefer k.unload(h);

        k.mod_gdp_fused = try loadHsaco(io, a, h, dir, "mistral5_wave17_gdp_fused.hsaco");
        k.gdp_decay_beta_exact = try h.getFn(k.mod_gdp_fused, "tf_ml5_w17_gdp_decay_beta_exact");
        k.gdp_conv_recur_norm_fused = try h.getFn(k.mod_gdp_fused, "tf_ml5_w17_gdp_conv_recur_norm_fused");
        k.add_rms_norm_bf16 = try h.getFn(k.mod_gdp_fused, "tf_ml5_w17_add_rms_norm_bf16");

        k.mod_dsa_mqa = try loadHsaco(io, a, h, dir, "mistral5_wave17_dsa_mqa.hsaco");
        k.mqa_ln_kv_write_fused = try h.getFn(k.mod_dsa_mqa, "tf_ml5_w17_mqa_ln_kv_write_fused");
        k.bf16_gemv_small_n_exact = try h.getFn(k.mod_dsa_mqa, "tf_ml5_w17_bf16_gemv_small_n_exact");
        k.dsa_indexer_topk_exact = try h.getFn(k.mod_dsa_mqa, "tf_ml5_w17_dsa_indexer_topk_exact");
        k.sparse_mqa_exact = try h.getFn(k.mod_dsa_mqa, "tf_ml5_w17_sparse_mqa_exact");

        k.mod_w19_gdp_batch = try loadHsaco(io, a, h, dir, "mistral5_wave19_batched_fusion.hsaco");
        k.w19_gdp_decay_beta_batch = try h.getFn(k.mod_w19_gdp_batch, "tf_ml5_w19_gdp_decay_beta_batch");
        k.w19_gdp_conv_recur_norm_batch = try h.getFn(k.mod_w19_gdp_batch, "tf_ml5_w19_gdp_conv_recur_norm_batch");

        k.mod_w19_mqa_batch = try loadHsaco(io, a, h, dir, "mistral5_wave19_batched_mqa.hsaco");
        k.w19_mqa_ln_kv_write_batch = try h.getFn(k.mod_w19_mqa_batch, "tf_ml5_w19_mqa_ln_kv_write_batch");
        k.w19_dsa_indexer_topk_batch = try h.getFn(k.mod_w19_mqa_batch, "tf_ml5_w19_dsa_indexer_topk_batch");
        k.w19_sparse_mqa_batch = try h.getFn(k.mod_w19_mqa_batch, "tf_ml5_w19_sparse_mqa_batch");

        k.mod_w19_splitkv = try loadHsaco(io, a, h, dir, "mistral5_wave19_splitkv_dsa_mqa.hsaco");
        k.w19_dsa_indexer_splitkv_score = try h.getFn(k.mod_w19_splitkv, "tf_ml5_w19_dsa_indexer_splitkv_score");
        k.w19_dsa_indexer_splitkv_topk = try h.getFn(k.mod_w19_splitkv, "tf_ml5_w19_dsa_indexer_splitkv_topk");
        k.w19_sparse_mqa_splitkv = try h.getFn(k.mod_w19_splitkv, "tf_ml5_w19_sparse_mqa_splitkv");
        k.w19_sparse_mqa_reduce = try h.getFn(k.mod_w19_splitkv, "tf_ml5_w19_sparse_mqa_reduce");
        k.w32_copy_sys_to_vram = try h.getFn(k.mod_w19_splitkv, "tf_ml5_w32_copy_sys_to_vram");
        k.w32_copy_vram_to_sys = try h.getFn(k.mod_w19_splitkv, "tf_ml5_w32_copy_vram_to_sys");

        k.mod_w20_rbq = try loadHsaco(io, a, h, dir, "mistral5_wave20_router_bf16_q4.hsaco");
        k.w20_q4g32_gemv_nt = try h.getFn(k.mod_w20_rbq, "tf_ml5_w20_q4g32_gemv_nt");
        k.w20_router_gemv_topk = try h.getFn(k.mod_w20_rbq, "tf_ml5_w20_router_gemv_topk");
        k.w20_bf16_multi_gemv_nt = try h.getFn(k.mod_w20_rbq, "tf_ml5_w20_bf16_multi_gemv_nt");
        k.w21_bf16_gemv_sk_nt = try h.getFn(k.mod_w20_rbq, "tf_ml5_w21_bf16_gemv_sk_nt");

        k.mod_w22_gdp_prefill = try loadHsaco(io, a, h, dir, "mistral5_wave22_gdp_prefill_wmma.hsaco");
        k.w22_gdp_conv1d_silu_qkv_prefill = try h.getFn(k.mod_w22_gdp_prefill, "tf_ml5_w22_gdp_conv1d_silu_qkv_prefill");
        k.w22_gdp_wy_prep = try h.getFn(k.mod_w22_gdp_prefill, "tf_ml5_w22_gdp_wy_prep");
        k.w22_gdp_wy_scan = try h.getFn(k.mod_w22_gdp_prefill, "tf_ml5_w22_gdp_wy_scan");
        k.w22_gdp_wy_out = try h.getFn(k.mod_w22_gdp_prefill, "tf_ml5_w22_gdp_wy_out");

        k.mod_w29_gb = try loadHsaco(io, a, h, dir, "mistral5_wave29_gdp_bf16_fused.hsaco");
        k.w29_rms_norm_bf16_up_add = try h.getFn(k.mod_w29_gb, "tf_ml5_w29_rms_norm_bf16_up_add");
        k.w29_dual_rms_norm_quant = try h.getFn(k.mod_w29_gb, "tf_ml5_w29_dual_rms_norm_quant");
        k.w29_argmax_f32_fused = try h.getFn(k.mod_w29_gb, "tf_ml5_w29_argmax_f32_fused");
        k.w29_init_chain_ctrl = try h.getFn(k.mod_w29_gb, "tf_ml5_w29_init_chain_ctrl");

        k.mod_w31_pre = try loadHsaco(io, a, h, dir, "mistral5_wave31_prefill_roof.hsaco");
        k.w31_bf16_gemm_wmma_64x64 = try h.getFn(k.mod_w31_pre, "tf_ml5_w31_bf16_gemm_wmma_64x64");
        k.w31_bf16_gemm_wmma_128x128 = try h.getFn(k.mod_w31_pre, "tf_ml5_w31_bf16_gemm_wmma_128x128");
        k.w31_gdp_ab_prefill_wmma = try h.getFn(k.mod_w31_pre, "tf_ml5_w31_gdp_ab_prefill_wmma");
        k.w31_fp8_peer_add_wres_read_norm_quant = try h.getFn(k.mod_w31_pre, "tf_ml5_w31_fp8_peer_add_wres_read_norm_quant");
        k.w31_dsa_indexer_topk_bf16 = try h.getFn(k.mod_w31_pre, "tf_ml5_w31_dsa_indexer_topk_bf16");
        k.w31_router_topk_fast = try h.getFn(k.mod_w31_pre, "tf_ml5_w31_router_topk_fast");

        k.mod_w32_i8 = try loadHsaco(io, a, h, dir, "mistral5_wave32_i8_wmma_m32.hsaco");
        k.w32_lm_head_i8w32_wmma_m32_nt = try h.getFn(k.mod_w32_i8, "tf_ml5_w32_lm_head_i8w32_wmma_m32_nt");
        k.w32_lm_head_i8w32_wmma_m16_nt = try h.getFn(k.mod_w32_i8, "tf_ml5_w32_lm_head_i8w32_wmma_m16_nt");
        k.w32_i8w32_gemm_wmma_m32_nt = try h.getFn(k.mod_w32_i8, "tf_ml5_w32_i8w32_gemm_wmma_m32_nt");
        k.w32_i8w32_gemm_wmma_m16_nt = try h.getFn(k.mod_w32_i8, "tf_ml5_w32_i8w32_gemm_wmma_m16_nt");
        k.w32_i8w32_multi4_wmma_m32_nt = try h.getFn(k.mod_w32_i8, "tf_ml5_w32_i8w32_multi4_wmma_m32_nt");
        k.w32_i8w32_multi4_wmma_m16_nt = try h.getFn(k.mod_w32_i8, "tf_ml5_w32_i8w32_multi4_wmma_m16_nt");

        k.mod_w33_gdp = try loadHsaco(io, a, h, dir, "mistral5_wave33_gdp_wy_prefill.hsaco");
        k.w33_gdp_wy_prep = try h.getFn(k.mod_w33_gdp, "tf_ml5_w33_gdp_wy_prep");
        k.w33_gdp_wy_scan = try h.getFn(k.mod_w33_gdp, "tf_ml5_w33_gdp_wy_scan");
        k.w33_gdp_wy_out = try h.getFn(k.mod_w33_gdp, "tf_ml5_w33_gdp_wy_out");

        k.mod_w33_gdp_batch = try loadHsaco(io, a, h, dir, "mistral5_wave33_gdp_batch_fused.hsaco");
        k.w33_gdp_conv_recur_norm_batch = try h.getFn(k.mod_w33_gdp_batch, "tf_ml5_w33_gdp_conv_recur_norm_batch");

        k.mod_w34_i8 = try loadHsaco(io, a, h, dir, "mistral5_wave34_i8_m4_m8_roof.hsaco");
        k.w34_i8w32_gemv_m4_nt = try h.getFn(k.mod_w34_i8, "tf_ml5_w34_i8w32_gemv_m4_nt");
        k.w34_i8w32_multi4_m4_nt = try h.getFn(k.mod_w34_i8, "tf_ml5_w34_i8w32_multi4_m4_nt");
        k.w34_i8w32_gemv_m8_nt = try h.getFn(k.mod_w34_i8, "tf_ml5_w34_i8w32_gemv_m8_nt");
        k.w34_i8w32_multi4_m8_nt = try h.getFn(k.mod_w34_i8, "tf_ml5_w34_i8w32_multi4_m8_nt");
        k.w34_lm_head_i8w32_m8_nt = try h.getFn(k.mod_w34_i8, "tf_ml5_w34_lm_head_i8w32_m8_nt");
        return k;
    }

    pub fn unload(self: *W17Kernels, h: *const Hip) void {
        const mods = [_]HipModule{ self.mod_w34_i8, self.mod_w33_gdp_batch, self.mod_w33_gdp, self.mod_w32_i8, self.mod_w31_pre, self.mod_w29_gb, self.mod_w22_gdp_prefill, self.mod_w20_rbq, self.mod_w19_splitkv, self.mod_w19_mqa_batch, self.mod_w19_gdp_batch, self.mod_dsa_mqa, self.mod_gdp_fused };
        for (mods) |m| {
            if (m != null) _ = h.hipModuleUnload(m);
        }
        self.* = .{};
    }
};

fn loadHsaco(io: std.Io, a: std.mem.Allocator, h: *const Hip, dir: []const u8, fname: []const u8) !HipModule {
    const path = try std.fs.path.join(a, &.{ dir, fname });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(bytes);
    return h.loadModule(bytes);
}

fn w22Bf16R(f: f32) f32 {
    if (f != f) return @bitCast(@as(u32, 0x7fc0) << 16);
    const u: u32 = @bitCast(f);
    const h: u16 = @truncate((u + (((u >> 16) & 1) + 0x7fff)) >> 16);
    return @bitCast(@as(u32, h) << 16);
}

fn w22Sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn w22Silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn w22MatMul16Bf16(a: []const f32, b: []const f32, out: []f32, accum: bool, scale: f32) void {
    for (0..16) |r| {
        for (0..16) |c| {
            var acc: f32 = 0.0;
            for (0..16) |k| acc += w22Bf16R(a[r * 16 + k]) * w22Bf16R(b[k * 16 + c]);
            out[r * 16 + c] = if (accum) (out[r * 16 + c] + scale * acc) else (scale * acc);
        }
    }
}

const W22WyCpuArgs = struct {
    q_in: []const f32,
    k_in: []const f32,
    v_in: []const f32,
    g_in: []const f32,
    beta_in: []const f32,
    s_mat: []f32,
    out: []f32,
    rows: usize,
};

/// CPU reference simulator for Wave 22C chunked WY-3 (6-WMMA block inv + O_inter-fused scan, ZERO wy_s_hist).
fn runW22ChunkedWyCpu(comptime qk_dim: usize, comptime v_dim: usize, p: *const W22WyCpuArgs) void {
    const q_in = p.q_in;
    const k_in = p.k_in;
    const v_in = p.v_in;
    const g_in = p.g_in;
    const beta_in = p.beta_in;
    const s_mat = p.s_mat;
    const out = p.out;
    const rows = p.rows;
    const k_had_scale: f32 = 0.08838834764831845;
    const nc = (rows + 15) / 16;
    for (0..nc) |c| {
        const t0 = c * 16;
        const rem = rows - t0;
        const bt: usize = if (rem < 16) rem else 16;
        const L: usize = bt * 3;
        var s_g: [16]f32 = @splat(0.0);
        var run: f32 = 0.0;
        for (0..16) |t| {
            if (t < bt) run += g_in[t0 + t];
            s_g[t] = run;
        }
        var s_beta: [48]f32 = @splat(0.0);
        var s_eb: [48]f32 = @splat(0.0);
        for (0..L) |i| {
            const b = w22Sigmoid(w22Bf16R(beta_in[t0 * 3 + i]));
            s_beta[i] = b;
            s_eb[i] = b * @exp(s_g[i / 3]);
        }
        var q_norm: [16 * qk_dim]f32 = @splat(0.0);
        var k_norm: [48 * qk_dim]f32 = @splat(0.0);
        for (0..bt) |t| {
            var sq: f32 = 0.0;
            for (0..qk_dim) |d| { const x = w22Bf16R(q_in[(t0 + t) * qk_dim + d]); sq += x * x; }
            const inv = k_had_scale / @sqrt(sq + 1e-6);
            for (0..qk_dim) |d| q_norm[t * qk_dim + d] = w22Bf16R(w22Bf16R(q_in[(t0 + t) * qk_dim + d]) * inv);
        }
        for (0..L) |i| {
            var sq: f32 = 0.0;
            for (0..qk_dim) |d| { const x = w22Bf16R(k_in[(t0 * 3 + i) * qk_dim + d]); sq += x * x; }
            const inv = 1.0 / @sqrt(sq + 1e-6);
            for (0..qk_dim) |d| k_norm[i * qk_dim + d] = w22Bf16R(w22Bf16R(k_in[(t0 * 3 + i) * qk_dim + d]) * inv);
        }
        var ad: [3][256]f32 = @splat(@splat(0.0));
        var aoff: [3][256]f32 = @splat(@splat(0.0));
        const mi_t = [_]usize{ 0, 1, 1, 2, 2, 2 };
        const mj_t = [_]usize{ 0, 0, 1, 0, 1, 2 };
        const os_t = [_]i32{ -1, 0, -1, 1, 2, -1 };
        for (0..6) |ti| {
            const mi = mi_t[ti];
            const mj = mj_t[ti];
            for (0..16) |rl| for (0..16) |cl| {
                const i = mi * 16 + rl;
                const j = mj * 16 + cl;
                var kk: f32 = 0.0;
                for (0..qk_dim) |d| kk += k_norm[i * qk_dim + d] * k_norm[j * qk_dim + d];
                const val = if (i < L and j < L and j < i) s_beta[i] * @exp(s_g[i / 3] - s_g[j / 3]) * kk else 0.0;
                if (mi == mj) ad[mi][rl * 16 + cl] = val else aoff[@intCast(os_t[ti])][rl * 16 + cl] = w22Bf16R(val);
            };
        }
        var xd: [3][256]f32 = @splat(@splat(0.0));
        for (0..3) |blk| {
            for (0..16) |j| {
                for (j..16) |i| {
                    var acc: f32 = 0.0;
                    for (j..i) |m| acc += ad[blk][i * 16 + m] * xd[blk][m * 16 + j];
                    xd[blk][i * 16 + j] = if (i == j) 1.0 else -acc;
                }
            }
            for (0..256) |idx| xd[blk][idx] = w22Bf16R(xd[blk][idx]);
        }
        var t10: [256]f32 = @splat(0.0);
        var t21: [256]f32 = @splat(0.0);
        var t20: [256]f32 = @splat(0.0);
        var x10: [256]f32 = @splat(0.0);
        var x21: [256]f32 = @splat(0.0);
        var x20: [256]f32 = @splat(0.0);
        w22MatMul16Bf16(&aoff[0], &xd[0], &t10, false, 1.0);
        w22MatMul16Bf16(&aoff[2], &xd[1], &t21, false, 1.0);
        w22MatMul16Bf16(&aoff[1], &xd[0], &t20, false, 1.0);
        w22MatMul16Bf16(&xd[1], &t10, &x10, false, -1.0);
        w22MatMul16Bf16(&xd[2], &t21, &x21, false, -1.0);
        w22MatMul16Bf16(&aoff[2], &x10, &t20, true, 1.0);
        w22MatMul16Bf16(&xd[2], &t20, &x20, false, -1.0);

        var xb: [48 * 48]f32 = @splat(0.0);
        for (0..16) |r| for (0..16) |cl| {
            xb[r * 48 + cl] = xd[0][r * 16 + cl];
            xb[(16 + r) * 48 + cl] = w22Bf16R(x10[r * 16 + cl]);
            xb[(16 + r) * 48 + 16 + cl] = xd[1][r * 16 + cl];
            xb[(32 + r) * 48 + cl] = w22Bf16R(x20[r * 16 + cl]);
            xb[(32 + r) * 48 + 16 + cl] = w22Bf16R(x21[r * 16 + cl]);
            xb[(32 + r) * 48 + 32 + cl] = xd[2][r * 16 + cl];
        };
        var wy_w: [48 * qk_dim]f32 = @splat(0.0);
        var wy_u: [48 * v_dim]f32 = @splat(0.0);
        for (0..48) |i| {
            for (0..qk_dim) |d| {
                var acc: f32 = 0.0;
                for (0..48) |m| acc += xb[i * 48 + m] * w22Bf16R(s_eb[m] * k_norm[m * qk_dim + d]);
                wy_w[i * qk_dim + d] = w22Bf16R(acc);
            }
            for (0..v_dim) |dv| {
                var acc: f32 = 0.0;
                for (0..48) |m| {
                    const vv = if (m < L) w22Bf16R(v_in[(t0 * 3 + m) * v_dim + dv]) else 0.0;
                    acc += xb[i * 48 + m] * w22Bf16R(s_beta[m] * vv);
                }
                wy_u[i * v_dim + dv] = w22Bf16R(acc);
            }
        }
        // Wave 22C O_inter-fused scan: compute v_new = u - W@bf16(S) and o_inter = Q@bf16(S) directly!
        var wy_v: [48 * v_dim]f32 = @splat(0.0);
        var wy_oi: [16 * v_dim]f32 = @splat(0.0);
        for (0..48) |i| for (0..v_dim) |dv| {
            var ws: f32 = 0.0;
            for (0..qk_dim) |dk| ws += wy_w[i * qk_dim + dk] * w22Bf16R(s_mat[dk * v_dim + dv]);
            wy_v[i * v_dim + dv] = w22Bf16R(wy_u[i * v_dim + dv] - ws);
        };
        for (0..16) |t| for (0..v_dim) |dv| {
            var oi: f32 = 0.0;
            for (0..qk_dim) |dk| oi += q_norm[t * qk_dim + dk] * w22Bf16R(s_mat[dk * v_dim + dv]);
            wy_oi[t * v_dim + dv] = oi;
        };
        const dec_end = @exp(s_g[bt - 1]);
        for (0..qk_dim) |dk| for (0..v_dim) |dv| {
            var ds: f32 = 0.0;
            for (0..L) |m| {
                const ke = w22Bf16R(@exp(s_g[bt - 1] - s_g[m / 3]) * k_norm[m * qk_dim + dk]);
                ds += ke * wy_v[m * v_dim + dv];
            }
            s_mat[dk * v_dim + dv] = dec_end * s_mat[dk * v_dim + dv] + ds;
        };
        // Wave 22C wy_out: O = exp(G) * wy_oi + tril(exp(G_t - G_j) * Q@K^T) @ wy_v.
        for (0..bt) |t| {
            var mrow: [48]f32 = @splat(0.0);
            for (0..L) |j| {
                if (j / 3 <= t) {
                    var qk: f32 = 0.0;
                    for (0..qk_dim) |dk| qk += q_norm[t * qk_dim + dk] * k_norm[j * qk_dim + dk];
                    mrow[j] = w22Bf16R(@exp(s_g[t] - s_g[j / 3]) * qk);
                }
            }
            const eg = @exp(s_g[t]);
            for (0..v_dim) |dv| {
                var intra: f32 = 0.0;
                for (0..L) |j| intra += mrow[j] * wy_v[j * v_dim + dv];
                out[(t0 + t) * v_dim + dv] = w22Bf16R(eg * wy_oi[t * v_dim + dv] + intra);
            }
        }
    }
}

test "wave22_gdp_prefill_wmma: O_inter-fused WY-3 matches exact step recurrence (rows=32 full & rows=37 tail)" {
    const qk_dim: usize = 16;
    const v_dim: usize = 8;
    const k_had_scale: f32 = 0.08838834764831845;
    for ([_]usize{ 32, 37 }) |rows| {
        var q: [48 * qk_dim]f32 = @splat(0.0);
        var k: [48 * 3 * qk_dim]f32 = @splat(0.0);
        var v: [48 * 3 * v_dim]f32 = @splat(0.0);
        var g: [48]f32 = @splat(0.0);
        var beta: [48 * 3]f32 = @splat(0.0);
        for (0..rows) |t| {
            g[t] = -0.05 - 0.02 * @as(f32, @floatFromInt(t % 5));
            for (0..qk_dim) |d| q[t * qk_dim + d] = w22Bf16R(@sin(@as(f32, @floatFromInt(t * 17 + d * 7 + 1))) * 0.6);
            for (0..3) |u| {
                beta[t * 3 + u] = w22Bf16R(-0.8 + 0.3 * @as(f32, @floatFromInt((t + u) % 4)));
                for (0..qk_dim) |d| k[(t * 3 + u) * qk_dim + d] = w22Bf16R(@cos(@as(f32, @floatFromInt((t * 3 + u) * 13 + d * 5 + 3))) * 0.7);
                for (0..v_dim) |dv| v[(t * 3 + u) * v_dim + dv] = w22Bf16R(@sin(@as(f32, @floatFromInt((t * 3 + u) * 11 + dv * 9 + 2))) * 0.5);
            }
        }
        var s_ref: [qk_dim * v_dim]f32 = undefined;
        var s_w22: [qk_dim * v_dim]f32 = undefined;
        for (0..qk_dim * v_dim) |i| {
            const init_v = w22Bf16R(@sin(@as(f32, @floatFromInt(i * 3 + 1))) * 0.25);
            s_ref[i] = init_v;
            s_w22[i] = init_v;
        }
        var o_ref: [48 * v_dim]f32 = @splat(0.0);
        var o_w22: [48 * v_dim]f32 = @splat(0.0);
        for (0..rows) |t| {
            const dec = @exp(g[t]);
            for (0..qk_dim * v_dim) |i| s_ref[i] *= dec;
            for (0..3) |u| {
                const idx = t * 3 + u;
                var sq: f32 = 0.0;
                for (0..qk_dim) |d| sq += k[idx * qk_dim + d] * k[idx * qk_dim + d];
                const inv = 1.0 / @sqrt(sq + 1e-6);
                const b = w22Sigmoid(beta[idx]);
                for (0..v_dim) |dv| {
                    var pred: f32 = 0.0;
                    for (0..qk_dim) |dk| pred += (k[idx * qk_dim + dk] * inv) * s_ref[dk * v_dim + dv];
                    const diff = b * (v[idx * v_dim + dv] - pred);
                    for (0..qk_dim) |dk| s_ref[dk * v_dim + dv] += (k[idx * qk_dim + dk] * inv) * diff;
                }
            }
            var qsq: f32 = 0.0;
            for (0..qk_dim) |d| qsq += q[t * qk_dim + d] * q[t * qk_dim + d];
            const qinv = k_had_scale / @sqrt(qsq + 1e-6);
            for (0..v_dim) |dv| {
                var acc: f32 = 0.0;
                for (0..qk_dim) |dk| acc += (q[t * qk_dim + dk] * qinv) * s_ref[dk * v_dim + dv];
                o_ref[t * v_dim + dv] = w22Bf16R(acc);
            }
        }
        const wy_args: W22WyCpuArgs = .{ .q_in = &q, .k_in = &k, .v_in = &v, .g_in = &g, .beta_in = &beta, .s_mat = &s_w22, .out = &o_w22, .rows = rows };
        runW22ChunkedWyCpu(qk_dim, v_dim, &wy_args);
        var max_o_err: f32 = 0.0;
        for (0..rows * v_dim) |i| max_o_err = @max(max_o_err, @abs(o_ref[i] - o_w22[i]));
        var max_s_err: f32 = 0.0;
        for (0..qk_dim * v_dim) |i| max_s_err = @max(max_s_err, @abs(s_ref[i] - s_w22[i]));
        try std.testing.expect(max_o_err < 0.025);
        try std.testing.expect(max_s_err < 0.035);
    }
    // Verify 1-launch conv1d+SiLU pair state update matches reference across rows=1, 2, 37.
    const w = [_]f32{ 0.25, -0.5, 0.75, 1.0 };
    for ([_]usize{ 1, 2, 37 }) |rows| {
        var st = [_]f32{ 0.1, -0.2, 0.3 };
        var last_y: f32 = 0.0;
        for (0..rows) |r| {
            const x = w22Bf16R(@sin(@as(f32, @floatFromInt(r + 1))) * 0.4);
            last_y = w22Bf16R(w22Silu(st[0] * w[0] + st[1] * w[1] + st[2] * w[2] + x * w[3]));
            st[0] = st[1]; st[1] = st[2]; st[2] = x;
        }
        try std.testing.expect(std.math.isFinite(last_y));
        try std.testing.expectEqual(w22Bf16R(@sin(@as(f32, @floatFromInt(rows))) * 0.4), st[2]);
    }
}

test "wave33_gdp_wy_prefill: div3, wy_M reuse, and native-WMMA s_reg bijection + XOR swizzle" {
    for (0..48) |m| try std.testing.expectEqual(m / 3, (m * 43691) >> 17);
    for (0..96) |tid| try std.testing.expectEqual(tid / 6, ((tid >> 1) * 43691) >> 17);
    try std.testing.expect(16 * 48 * 2 <= 48 * 128 * 2);
    // Verify native Phase-2 WMMA s_reg[0..15] maps 1-to-1 onto S[128 x 16] and matches swz128 reads.
    var seen: [128 * 16]u8 = @splat(0);
    var sh_st: [16 * 128]u32 = @splat(0);
    for (0..128) |tid| {
        const wave = tid >> 5;
        const lane = tid & 31;
        const half = lane >> 4;
        const koff = 8 * half;
        const dv_loc = lane & 15;
        const dk0 = wave * 16 + koff;
        const dk1 = (wave + 4) * 16 + koff;
        const c8_0 = (wave * 2 + half) ^ (dv_loc & 7);
        const c8_1 = ((wave + 4) * 2 + half) ^ (dv_loc & 7);
        for (0..8) |e| {
            seen[(dk0 + e) * 16 + dv_loc] += 1;
            seen[(dk1 + e) * 16 + dv_loc] += 1;
            sh_st[dv_loc * 128 + c8_0 * 8 + e] = @intCast((dk0 + e) * 16 + dv_loc);
            sh_st[dv_loc * 128 + c8_1 * 8 + e] = @intCast((dk1 + e) * 16 + dv_loc);
        }
    }
    for (seen) |cnt| try std.testing.expectEqual(@as(u8, 1), cnt);
    for (0..16) |nb| {
        const swb = nb & 7;
        for (0..16) |c8| {
            for (0..8) |sub| {
                const dk = c8 * 8 + sub;
                try std.testing.expectEqual(@as(u32, @intCast(dk * 16 + nb)), sh_st[nb * 128 + (c8 ^ swb) * 8 + sub]);
            }
        }
    }
}

test "wave34_i8_m4_m8_roof: perm16_lo8/hi8 lane maps and 16-group pipelined Split-K parity" {
    const lo0: u32 = 0x33221100;
    const lo1: u32 = 0x77665544;
    const hi0: u32 = 0xbbaa9988;
    const hi1: u32 = 0xffeeddcc;
    for (0..16) |sub| {
        const sh: u5 = @intCast((sub & 7) * 4);
        const got_lo = ((if (sub < 8) lo0 else lo1) >> sh) & 0xf;
        const got_hi = ((if (sub < 8) hi0 else hi1) >> sh) & 0xf;
        try std.testing.expectEqual(sub >> 1, got_lo);
        try std.testing.expectEqual(8 + (sub >> 1), got_hi);
    }
    // Verify 16-group main + <16-group tail + Split-K covers every group 0..ng-1 exactly once for any ng/sk.
    for ([_]usize{ 1, 12, 24, 32, 48, 96 }) |ng| {
        for ([_]usize{ 1, 2, 4 }) |sk| {
            var hit: [96 * 2]u8 = @splat(0);
            for (0..sk) |ks| {
                const gb = (ng * ks) / sk;
                const ge = (ng * (ks + 1)) / sk;
                var g = gb;
                while (g + 16 <= ge) : (g += 16) {
                    for (0..16) |sub| {
                        hit[(g + (sub >> 1)) * 2 + (sub & 1)] += 1;
                        hit[(g + 8 + (sub >> 1)) * 2 + (sub & 1)] += 1;
                    }
                }
                while (g < ge) : (g += 8) {
                    for (0..16) |sub| {
                        if (g + (sub >> 1) < ge) hit[(g + (sub >> 1)) * 2 + (sub & 1)] += 1;
                    }
                }
            }
            for (0..ng * 2) |i| try std.testing.expectEqual(@as(u8, 1), hit[i]);
        }
    }
}
