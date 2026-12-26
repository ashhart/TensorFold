//! Metal pipeline table and typed dispatch wrappers for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const exl3_fuse_mod = @import("exl3_fuse.zig");
const tree_k = @import("tree_kernels.zig");

pub const TreeAttnArgs = tree_k.TreeAttnArgs;
pub const TreeCompactArgs = tree_k.TreeCompactArgs;

pub const Ref = store.Ref;

pub const QkvgArgs = extern struct { K: u32, Q: u32, KV: u32, rows: u32 };
pub const DenseArgs = extern struct { K: u32, N: u32, rows: u32, x_stride: u32, y_stride: u32 };
pub const NormArgs = extern struct { D: u32, rows: u32, x_stride: u32, y_stride: u32, eps: f32 };
pub const RowMeta = extern struct { slot: u32, pos: u32 };
pub const QkRopeArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, head_dim: u32, kv_stride_slot: u32, ring_mask: u32, eps: f32, qk_scale: f32, theta: f32 };
pub const AttnArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, head_dim: u32, kv_stride_slot: u32, ring_mask: u32, window: u32, splits: u32, sm_scale: f32 };
pub const FusedNormArgs = extern struct { D: u32, rows: u32, x_stride: u32, y_stride: u32, post_eps: f32, pre_eps: f32, ntaps: u32, tap_idx: u32, pre_is_gemma: u32 };
pub const SoftcapArgs = extern struct { vocab: u32, rows: u32, out_mult: f32, softcap: f32 };

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub const Kernels = struct {
    gemv_bf16: [5]mtl.Pipeline,
    gemv_f32: [5]mtl.Pipeline,
    tree_gemv_bf16_r8: mtl.Pipeline,
    tree_gemv_bf16_r16: mtl.Pipeline,
    tree_gemv_f32_r8: mtl.Pipeline,
    tree_gemv_f32_r16: mtl.Pipeline,
    nax_ks4_n16_bf16: ?mtl.Pipeline = null,
    nax_ks4_n16_f32: ?mtl.Pipeline = null,
    nax_ks8_n16_bf16: ?mtl.Pipeline = null,
    nax_ks8_n16_f32: ?mtl.Pipeline = null,
    nax_ks4_n16_gu_swiglu: ?mtl.Pipeline = null,
    nax_ks8_n16_gu_swiglu: ?mtl.Pipeline = null,
    nax_ks4_m32_n16_bf16: ?mtl.Pipeline = null,
    nax_ks4_m32_n16_f32: ?mtl.Pipeline = null,
    nax_ks8_m32_n16_bf16: ?mtl.Pipeline = null,
    nax_ks8_m32_n16_f32: ?mtl.Pipeline = null,
    nax_ks4_m32_n16_gu_swiglu: ?mtl.Pipeline = null,
    nax_ks8_m32_n16_gu_swiglu: ?mtl.Pipeline = null,
    nax_ks8_qkvg: ?mtl.Pipeline = null,
    nax_64_bf16: ?mtl.Pipeline = null,
    nax_64_f32: ?mtl.Pipeline = null,
    nax_128x128_bf16: ?mtl.Pipeline = null,
    nax_64x64_gu_swiglu: ?mtl.Pipeline = null,
    nax_128x128_gu_swiglu: ?mtl.Pipeline = null,
    embed_rms_norm: mtl.Pipeline,
    rms_norm_gemma: mtl.Pipeline,
    post_norm_add: mtl.Pipeline,
    post_norm_add_pre_norm: mtl.Pipeline,
    rms_norm_plain: mtl.Pipeline,
    qk_norm_rope_kv: mtl.Pipeline,
    sigmoid_mul: mtl.Pipeline,
    swiglu_pipe: mtl.Pipeline,
    softcap_argmax: mtl.Pipeline,
    attn_decode_split: mtl.Pipeline,
    attn_decode_nax_split: ?mtl.Pipeline = null,
    attn_reduce: mtl.Pipeline,
    attn_prefill: mtl.Pipeline,
    attn_prefill_nax: ?mtl.Pipeline = null,
    attn_prefill_nax_full: ?mtl.Pipeline = null,
    tree: tree_k.Pipelines,
    exl3_fuse: ?exl3_fuse_mod.Pipelines = null,

    fn pipe(dev: mtl.Device, lib: mtl.Library, name: []const u8) !mtl.Pipeline {
        return mtl.Pipeline.init(dev, lib, name, false);
    }

    fn optPipe(dev: mtl.Device, lib: mtl.Library, name: []const u8) ?mtl.Pipeline {
        return mtl.Pipeline.init(dev, lib, name, false) catch null;
    }

    pub fn init(dev: mtl.Device, lib: mtl.Library) !Kernels {
        var k: Kernels = undefined;
        const bnames = [_][:0]const u8{ "mg_bf16_gemv_bf16_r1", "mg_bf16_gemv_bf16_r2", "mg_bf16_gemv_bf16_r3", "mg_bf16_gemv_bf16_r4", "mg_bf16_gemv_bf16_r5" };
        const fnames = [_][:0]const u8{ "mg_bf16_gemv_f32_r1", "mg_bf16_gemv_f32_r2", "mg_bf16_gemv_f32_r3", "mg_bf16_gemv_f32_r4", "mg_bf16_gemv_f32_r5" };
        for (0..5) |i| {
            k.gemv_bf16[i] = try pipe(dev, lib, bnames[i]);
            k.gemv_f32[i] = try pipe(dev, lib, fnames[i]);
        }
        k.tree_gemv_bf16_r8 = try pipe(dev, lib, "mg_bf16_tree_gemv_bf16_r8");
        k.tree_gemv_bf16_r16 = try pipe(dev, lib, "mg_bf16_tree_gemv_bf16_r16");
        k.tree_gemv_f32_r8 = try pipe(dev, lib, "mg_bf16_tree_gemv_f32_r8");
        k.tree_gemv_f32_r16 = try pipe(dev, lib, "mg_bf16_tree_gemv_f32_r16");

        const use_nax = dev.tensorUnits();
        k.nax_ks4_n16_bf16 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks4_n16_bf16") else null;
        k.nax_ks4_n16_f32 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks4_n16_f32") else null;
        k.nax_ks8_n16_bf16 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks8_n16_bf16") else null;
        k.nax_ks8_n16_f32 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks8_n16_f32") else null;
        k.nax_ks4_n16_gu_swiglu = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks4_n16_gu_swiglu") else null;
        k.nax_ks8_n16_gu_swiglu = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks8_n16_gu_swiglu") else null;
        k.nax_ks4_m32_n16_bf16 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks4_m32_n16_bf16") else null;
        k.nax_ks4_m32_n16_f32 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks4_m32_n16_f32") else null;
        k.nax_ks8_m32_n16_bf16 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks8_m32_n16_bf16") else null;
        k.nax_ks8_m32_n16_f32 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks8_m32_n16_f32") else null;
        k.nax_ks4_m32_n16_gu_swiglu = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks4_m32_n16_gu_swiglu") else null;
        k.nax_ks8_m32_n16_gu_swiglu = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks8_m32_n16_gu_swiglu") else null;
        k.nax_ks8_qkvg = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_ks8_qkvg") else null;
        k.nax_64_bf16 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_64_bf16") else null;
        k.nax_64_f32 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_64_f32") else null;
        k.nax_128x128_bf16 = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_128x128_bf16") else null;
        k.nax_64x64_gu_swiglu = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_64x64_gu_swiglu") else null;
        k.nax_128x128_gu_swiglu = if (use_nax) optPipe(dev, lib, "mg_bf16_nax_128x128_gu_swiglu") else null;

        k.embed_rms_norm = try pipe(dev, lib, "mg_embed_rms_norm");
        k.rms_norm_gemma = try pipe(dev, lib, "mg_rms_norm_gemma");
        k.post_norm_add = try pipe(dev, lib, "mg_post_norm_add");
        k.post_norm_add_pre_norm = try pipe(dev, lib, "mg_post_norm_add_pre_norm");
        k.rms_norm_plain = try pipe(dev, lib, "mg_rms_norm_plain");
        k.qk_norm_rope_kv = try pipe(dev, lib, "mg_qk_norm_rope_kv");
        k.sigmoid_mul = try pipe(dev, lib, "mg_sigmoid_mul");
        k.swiglu_pipe = try pipe(dev, lib, "mg_swiglu");
        k.softcap_argmax = try pipe(dev, lib, "mg_softcap_argmax");
        k.attn_decode_split = try pipe(dev, lib, "mg_attn_decode_split");
        k.attn_decode_nax_split = if (use_nax) optPipe(dev, lib, "mg_attn_decode_nax_split") else null;
        k.attn_reduce = try pipe(dev, lib, "mg_attn_reduce");
        k.attn_prefill = try pipe(dev, lib, "mg_attn_prefill");
        k.attn_prefill_nax = if (use_nax) optPipe(dev, lib, "mg_attn_prefill_nax") else null;
        k.attn_prefill_nax_full = if (use_nax) optPipe(dev, lib, "mg_attn_prefill_nax_full") else null;
        k.tree = try tree_k.Pipelines.init(dev, lib);
        k.exl3_fuse = exl3_fuse_mod.Pipelines.init(dev, lib) catch null;
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        for (&k.gemv_bf16) |p| p.deinit();
        for (&k.gemv_f32) |p| p.deinit();
        k.tree_gemv_bf16_r8.deinit();
        k.tree_gemv_bf16_r16.deinit();
        k.tree_gemv_f32_r8.deinit();
        k.tree_gemv_f32_r16.deinit();
        if (k.nax_ks4_n16_bf16) |p| p.deinit();
        if (k.nax_ks4_n16_f32) |p| p.deinit();
        if (k.nax_ks8_n16_bf16) |p| p.deinit();
        if (k.nax_ks8_n16_f32) |p| p.deinit();
        if (k.nax_ks4_n16_gu_swiglu) |p| p.deinit();
        if (k.nax_ks8_n16_gu_swiglu) |p| p.deinit();
        if (k.nax_ks4_m32_n16_bf16) |p| p.deinit();
        if (k.nax_ks4_m32_n16_f32) |p| p.deinit();
        if (k.nax_ks8_m32_n16_bf16) |p| p.deinit();
        if (k.nax_ks8_m32_n16_f32) |p| p.deinit();
        if (k.nax_ks4_m32_n16_gu_swiglu) |p| p.deinit();
        if (k.nax_ks8_m32_n16_gu_swiglu) |p| p.deinit();
        if (k.nax_ks8_qkvg) |p| p.deinit();
        if (k.nax_64_bf16) |p| p.deinit();
        if (k.nax_64_f32) |p| p.deinit();
        if (k.nax_128x128_bf16) |p| p.deinit();
        if (k.nax_64x64_gu_swiglu) |p| p.deinit();
        if (k.nax_128x128_gu_swiglu) |p| p.deinit();
        k.embed_rms_norm.deinit();
        k.rms_norm_gemma.deinit();
        k.post_norm_add.deinit();
        k.post_norm_add_pre_norm.deinit();
        k.rms_norm_plain.deinit();
        k.qk_norm_rope_kv.deinit();
        k.sigmoid_mul.deinit();
        k.swiglu_pipe.deinit();
        k.softcap_argmax.deinit();
        k.attn_decode_split.deinit();
        if (k.attn_decode_nax_split) |p| p.deinit();
        k.attn_reduce.deinit();
        k.attn_prefill.deinit();
        if (k.attn_prefill_nax) |p| p.deinit();
        if (k.attn_prefill_nax_full) |p| p.deinit();
        k.tree.deinit();
        if (k.exl3_fuse) |*p| p.deinit();
    }

    pub fn dense(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, f32_out: bool, a: DenseArgs) void {
        if (w.q4k) |q| return q.dense(e, x, w, y, f32_out, a);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        // Dynamic-K NAX prefill GEMM (rows >= 33): 128x128 (8 SGs) or 64x64 (4 SGs).
        if (a.rows >= 128 and a.N >= 1024 and !f32_out) {
            if (k.nax_128x128_bf16) |p| {
                e.setPipeline(p);
                e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 128), ceilDiv(a.rows, 128), 1), mtl.Size.of(256, 1, 1));
                return;
            }
        }
        if (a.rows >= 33) {
            if (if (f32_out) k.nax_64_f32 else k.nax_64_bf16) |p| {
                e.setPipeline(p);
                e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 64), ceilDiv(a.rows, 64), 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        // Uniform K-split=8 Metal 4 NAX BM=16/32, BN=16, K=32 (0-ULP bit-exact across rows=1..32).
        if (a.rows <= 32 and (a.K & 255) == 0 and (a.N & 15) == 0) {
            if (a.rows > 16) {
                if (if (f32_out) k.nax_ks8_m32_n16_f32 else k.nax_ks8_m32_n16_bf16) |p| {
                    e.setPipeline(p);
                    e.dispatchGroups(mtl.Size.of(a.N / 16, 1, 1), mtl.Size.of(256, 1, 1));
                    return;
                }
                if (if (f32_out) k.nax_ks4_m32_n16_f32 else k.nax_ks4_m32_n16_bf16) |p| {
                    e.setPipeline(p);
                    e.dispatchGroups(mtl.Size.of(a.N / 16, 1, 1), mtl.Size.of(128, 1, 1));
                    return;
                }
            }
            if (if (f32_out) k.nax_ks8_n16_f32 else k.nax_ks8_n16_bf16) |p| {
                e.setPipeline(p);
                e.dispatchGroups(mtl.Size.of(a.N / 16, ceilDiv(a.rows, 16), 1), mtl.Size.of(256, 1, 1));
                return;
            }
            if (if (f32_out) k.nax_ks4_n16_f32 else k.nax_ks4_n16_bf16) |p| {
                e.setPipeline(p);
                e.dispatchGroups(mtl.Size.of(a.N / 16, ceilDiv(a.rows, 16), 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        if (a.rows <= 5) {
            const p = if (f32_out) k.gemv_f32[a.rows - 1] else k.gemv_bf16[a.rows - 1];
            const cols_per_tg: u32 = if (a.rows == 1) 16 else 8;
            e.setPipeline(p);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, cols_per_tg), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (a.rows <= 8) {
            e.setPipeline(if (f32_out) k.tree_gemv_f32_r8 else k.tree_gemv_bf16_r8);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 4), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (a.rows <= 16) {
            e.setPipeline(if (f32_out) k.tree_gemv_f32_r16 else k.tree_gemv_bf16_r16);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 4), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        // Fallback when NAX is unavailable: loop gemv r5 in 5-row strides handled inside mg_bf16_gemv.
        e.setPipeline(if (f32_out) k.gemv_f32[4] else k.gemv_bf16[4]);
        e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 8), 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn qkvg(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        wq: Ref,
        wk: Ref,
        wv: Ref,
        wg: Ref,
        yq: Ref,
        yk: Ref,
        yv: Ref,
        yg: Ref,
        a: QkvgArgs,
    ) void {
        if (wq.q4k) |q| return q.qkvg(e, x, wq, wk, wv, wg, yq, yk, yv, yg, a);
        if (a.rows <= 32 and (a.K & 255) == 0 and (a.Q & 15) == 0 and (a.KV & 15) == 0) {
            if (k.nax_ks8_qkvg) |p| {
                e.setPipeline(p);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(wq.buf, wq.off, 1);
                e.setBuffer(wk.buf, wk.off, 2);
                e.setBuffer(wv.buf, wv.off, 3);
                e.setBuffer(wg.buf, wg.off, 4);
                e.setBuffer(yq.buf, yq.off, 5);
                e.setBuffer(yk.buf, yk.off, 6);
                e.setBuffer(yv.buf, yv.off, 7);
                e.setBuffer(yg.buf, yg.off, 8);
                e.setValue(a, 9);
                e.dispatchGroups(mtl.Size.of((a.Q + a.KV + a.KV + a.Q) / 16, 1, 1), mtl.Size.of(256, 1, 1));
                return;
            }
        }
        k.dense(e, x, wq, yq, false, .{ .K = a.K, .N = a.Q, .rows = a.rows, .x_stride = a.K, .y_stride = a.Q });
        k.dense(e, x, wk, yk, false, .{ .K = a.K, .N = a.KV, .rows = a.rows, .x_stride = a.K, .y_stride = a.KV });
        k.dense(e, x, wv, yv, false, .{ .K = a.K, .N = a.KV, .rows = a.rows, .x_stride = a.K, .y_stride = a.KV });
        k.dense(e, x, wg, yg, false, .{ .K = a.K, .N = a.Q, .rows = a.rows, .x_stride = a.K, .y_stride = a.Q });
    }

    pub fn gateUpSwiglu(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        w_gate: Ref,
        w_up: Ref,
        act: Ref,
        fallback_gate: Ref,
        fallback_up: Ref,
        a: DenseArgs,
    ) void {
        if (w_gate.q4k) |q| return q.gateUpSwiglu(k, e, x, w_gate, w_up, act, fallback_gate, fallback_up, a);
        // Large prefill (rows >= 128): fused 128x128 NAX (~114 TF/s, 1x X read, 0 DRAM intermediates).
        if (a.rows >= 128) {
            if (k.nax_128x128_gu_swiglu) |p| {
                e.setPipeline(p);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(w_gate.buf, w_gate.off, 1);
                e.setBuffer(w_up.buf, w_up.off, 2);
                e.setBuffer(act.buf, act.off, 3);
                e.setValue(a, 4);
                e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 128), ceilDiv(a.rows, 128), 1), mtl.Size.of(256, 1, 1));
                return;
            }
        }
        if (a.rows >= 33) {
            if (k.nax_64x64_gu_swiglu) |p| {
                e.setPipeline(p);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(w_gate.buf, w_gate.off, 1);
                e.setBuffer(w_up.buf, w_up.off, 2);
                e.setBuffer(act.buf, act.off, 3);
                e.setValue(a, 4);
                e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 64), ceilDiv(a.rows, 64), 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        if (a.rows <= 32 and (a.K & 255) == 0 and (a.N & 15) == 0) {
            if (a.rows > 16) {
                if (k.nax_ks8_m32_n16_gu_swiglu) |p| {
                    e.setPipeline(p);
                    e.setBuffer(x.buf, x.off, 0);
                    e.setBuffer(w_gate.buf, w_gate.off, 1);
                    e.setBuffer(w_up.buf, w_up.off, 2);
                    e.setBuffer(act.buf, act.off, 3);
                    e.setValue(a, 4);
                    e.dispatchGroups(mtl.Size.of(a.N / 16, 1, 1), mtl.Size.of(256, 1, 1));
                    return;
                }
                if (k.nax_ks4_m32_n16_gu_swiglu) |p| {
                    e.setPipeline(p);
                    e.setBuffer(x.buf, x.off, 0);
                    e.setBuffer(w_gate.buf, w_gate.off, 1);
                    e.setBuffer(w_up.buf, w_up.off, 2);
                    e.setBuffer(act.buf, act.off, 3);
                    e.setValue(a, 4);
                    e.dispatchGroups(mtl.Size.of(a.N / 16, 1, 1), mtl.Size.of(128, 1, 1));
                    return;
                }
            }
            if (k.nax_ks8_n16_gu_swiglu) |p| {
                e.setPipeline(p);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(w_gate.buf, w_gate.off, 1);
                e.setBuffer(w_up.buf, w_up.off, 2);
                e.setBuffer(act.buf, act.off, 3);
                e.setValue(a, 4);
                e.dispatchGroups(mtl.Size.of(a.N / 16, ceilDiv(a.rows, 16), 1), mtl.Size.of(256, 1, 1));
                return;
            }
            if (k.nax_ks4_n16_gu_swiglu) |p| {
                e.setPipeline(p);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(w_gate.buf, w_gate.off, 1);
                e.setBuffer(w_up.buf, w_up.off, 2);
                e.setBuffer(act.buf, act.off, 3);
                e.setValue(a, 4);
                e.dispatchGroups(mtl.Size.of(a.N / 16, ceilDiv(a.rows, 16), 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        // Fallback for non-Metal 4 hardware.
        k.dense(e, x, w_gate, fallback_gate, false, a);
        k.dense(e, x, w_up, fallback_up, false, a);
        if (e.dispatchType() == .concurrent) e.barrier();
        k.swiglu(e, fallback_gate, fallback_up, act, a.rows * a.N);
    }

    pub fn embedRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, ids: Ref, embed: Ref, out: Ref, a: NormArgs) void {
        e.setPipeline(k.embed_rms_norm);
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(embed.buf, embed.off, 1);
        e.setBuffer(out.buf, out.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn rmsNormGemma(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, a: NormArgs) void {
        e.setPipeline(k.rms_norm_gemma);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn postNormAdd(k: *const Kernels, e: mtl.ComputeEncoder, res: Ref, upd: Ref, w: Ref, a: NormArgs) void {
        e.setPipeline(k.post_norm_add);
        e.setBuffer(res.buf, res.off, 0);
        e.setBuffer(upd.buf, upd.off, 1);
        e.setBuffer(w.buf, w.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn postNormAddPreNorm(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        res: Ref,
        upd: Ref,
        w_post: Ref,
        w_pre: Ref,
        x_out: Ref,
        taps: Ref,
        a: FusedNormArgs,
    ) void {
        e.setPipeline(k.post_norm_add_pre_norm);
        e.setBuffer(res.buf, res.off, 0);
        e.setBuffer(upd.buf, upd.off, 1);
        e.setBuffer(w_post.buf, w_post.off, 2);
        e.setBuffer(w_pre.buf, w_pre.off, 3);
        e.setBuffer(x_out.buf, x_out.off, 4);
        e.setBuffer(taps.buf, taps.off, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn rmsNormPlain(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, a: NormArgs) void {
        e.setPipeline(k.rms_norm_plain);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn qkNormRopeKv(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_in: Ref, v_in: Ref, k_cache: Ref, v_cache: Ref, mrows: Ref, a: QkRopeArgs) void {
        e.setPipeline(k.qk_norm_rope_kv);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_in.buf, k_in.off, 1);
        e.setBuffer(v_in.buf, v_in.off, 2);
        e.setBuffer(k_cache.buf, k_cache.off, 3);
        e.setBuffer(v_cache.buf, v_cache.off, 4);
        e.setBuffer(mrows.buf, mrows.off, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.n_heads + a.n_kv, a.rows, 1), mtl.Size.of(64, 1, 1));
    }

    pub fn attnPrefill(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, mrows: Ref, gate: Ref, out: Ref, a: AttnArgs) void {
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(mrows.buf, mrows.off, 3);
        e.setBuffer(gate.buf, gate.off, 4);
        e.setBuffer(out.buf, out.off, 5);
        e.setValue(a, 6);
        if (a.n_heads == a.n_kv * 16 and a.head_dim == 128) {
            const p = if (a.ring_mask == 0) (k.attn_prefill_nax_full orelse k.attn_prefill_nax) else k.attn_prefill_nax;
            if (p) |pipe_nax| {
                e.setPipeline(pipe_nax);
                e.dispatchGroups(mtl.Size.of(a.n_kv, ceilDiv(a.rows, 2), 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        e.setPipeline(k.attn_prefill);
        e.dispatchGroups(mtl.Size.of(a.n_heads, ceilDiv(a.rows, 4), 1), mtl.Size.of(128, 1, 1));
    }

    /// Cyclic-tile Split-K Metal 4 NAX 16:1 GQA FlashDecoding for a single-slot segment (0-ULP bit-exact rows=1..16).
    pub fn attnDecodeNaxSplitOnly(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, mrows: Ref, part_o: Ref, part_m: Ref, part_l: Ref, a: AttnArgs) void {
        const p = k.attn_decode_nax_split.?;
        e.setPipeline(p);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(mrows.buf, mrows.off, 3);
        e.setBuffer(part_o.buf, part_o.off, 4);
        e.setBuffer(part_m.buf, part_m.off, 5);
        e.setBuffer(part_l.buf, part_l.off, 6);
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(a.n_kv, ceilDiv(a.rows, 4), a.splits), mtl.Size.of(128, 1, 1));
    }

    pub fn attnReduceOnly(k: *const Kernels, e: mtl.ComputeEncoder, part_o: Ref, part_m: Ref, part_l: Ref, gate: Ref, out: Ref, a: AttnArgs) void {
        e.setPipeline(k.attn_reduce);
        e.setBuffer(part_o.buf, part_o.off, 0);
        e.setBuffer(part_m.buf, part_m.off, 1);
        e.setBuffer(part_l.buf, part_l.off, 2);
        e.setBuffer(gate.buf, gate.off, 3);
        e.setBuffer(out.buf, out.off, 4);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(ceilDiv(a.n_heads, 4), a.rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn attnDecode(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, mrows: Ref, gate: Ref, out: Ref, part_o: Ref, part_m: Ref, part_l: Ref, a: AttnArgs) void {
        if (a.splits > 1) {
            const need_o: usize = @as(usize, a.rows) * a.n_heads * a.splits * a.head_dim * 4;
            std.debug.assert(need_o <= part_o.buf.length() - part_o.off);
        }
        e.setPipeline(k.attn_decode_split);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(mrows.buf, mrows.off, 3);
        e.setBuffer(out.buf, out.off, 4);
        e.setBuffer(part_o.buf, part_o.off, 5);
        e.setBuffer(part_m.buf, part_m.off, 6);
        e.setBuffer(part_l.buf, part_l.off, 7);
        e.setBuffer(gate.buf, gate.off, 8);
        e.setValue(a, 9);
        e.dispatchGroups(mtl.Size.of(ceilDiv(a.n_heads, 4), a.rows, a.splits), mtl.Size.of(128, 1, 1));
        if (a.splits > 1) {
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(k.attn_reduce);
            e.setBuffer(part_o.buf, part_o.off, 0);
            e.setBuffer(part_m.buf, part_m.off, 1);
            e.setBuffer(part_l.buf, part_l.off, 2);
            e.setBuffer(gate.buf, gate.off, 3);
            e.setBuffer(out.buf, out.off, 4);
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.n_heads, 4), a.rows, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn sigmoidMul(k: *const Kernels, e: mtl.ComputeEncoder, gate: Ref, attn: Ref, total_elems: u32) void {
        const count4 = total_elems >> 2;
        e.setPipeline(k.sigmoid_mul);
        e.setBuffer(gate.buf, gate.off, 0);
        e.setBuffer(attn.buf, attn.off, 1);
        e.setValue(count4, 2);
        e.dispatchGroups(mtl.Size.of(ceilDiv(count4, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn swiglu(k: *const Kernels, e: mtl.ComputeEncoder, gate: Ref, up: Ref, act: Ref, total_elems: u32) void {
        const count4 = total_elems >> 2;
        e.setPipeline(k.swiglu_pipe);
        e.setBuffer(gate.buf, gate.off, 0);
        e.setBuffer(up.buf, up.off, 1);
        e.setBuffer(act.buf, act.off, 2);
        e.setValue(count4, 3);
        e.dispatchGroups(mtl.Size.of(ceilDiv(count4, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn softcapArgmax(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, tokens: Ref, a: SoftcapArgs) void {
        e.setPipeline(k.softcap_argmax);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBuffer(tokens.buf, tokens.off, 1);
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn treeQkNormRopeKv(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_in: Ref, v_in: Ref, k_cache: Ref, v_cache: Ref, tm: Ref, a: QkRopeArgs) void {
        k.tree.qkNormRopeKv(e, q, k_in, v_in, k_cache, v_cache, tm, a);
    }

    pub fn treeAttnDecode(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, tm: Ref, gate: Ref, out: Ref, part_o: Ref, part_m: Ref, part_l: Ref, a: TreeAttnArgs) void {
        k.tree.attnDecode(k.attn_reduce, e, q, k_cache, v_cache, tm, gate, out, part_o, part_m, part_l, a);
    }

    pub fn treeCompactKv(k: *const Kernels, e: mtl.ComputeEncoder, k_cache: Ref, v_cache: Ref, a: TreeCompactArgs) void {
        k.tree.compactKv(e, k_cache, v_cache, a);
    }
};
