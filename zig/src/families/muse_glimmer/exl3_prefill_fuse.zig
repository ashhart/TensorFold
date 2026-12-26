//! Chunked fused Metal 4 NAX prefill for Muse Glimmer 1.5 (0-ULP bit-exact with unfused Layer 2, 0 extra RAM).
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const proj = cb.exl3_projection;
const nax_mod = cb.exl3_nax;
const config = @import("config.zig");
const store = @import("store.zig");
const weights = @import("weights.zig");
const exl3_w = @import("exl3_weights.zig");
const exl3 = @import("exl3.zig");
const exl3_fuse = @import("exl3_fuse.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const forward = @import("forward.zig");

const Ref = store.Ref;
const Exl3Mat = exl3_w.Exl3Mat;

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

inline fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

pub fn baseChunkRows(scratch_len: usize, per_row: usize) u32 {
    const raw: u32 = @intCast(@max(@as(usize, 1), scratch_len / per_row));
    return if (raw >= 128) (raw & ~@as(u32, 127)) else raw;
}

pub fn qkvgBaseRows(c: config.Config, scratch_len: usize, shared_suh: bool) u32 {
    const n_rot: usize = if (shared_suh) 1 else 4;
    return baseChunkRows(scratch_len, n_rot * (@as(usize, c.hidden) * 2 + 16) + (2 * @as(usize, c.qDim()) + 2 * @as(usize, c.kvDim())) * 4 + 64);
}

fn oBaseRows(c: config.Config, scratch_len: usize) u32 {
    return baseChunkRows(scratch_len, @as(usize, c.qDim()) * 2 + @as(usize, c.hidden) * 4 + 32);
}

fn guBaseRows(c: config.Config, scratch_len: usize, shared_suh: bool) u32 {
    const n_gu: usize = if (shared_suh) 1 else 2;
    return baseChunkRows(scratch_len, n_gu * (@as(usize, c.hidden) * 2 + 16) + 2 * @as(usize, c.intermediate) * 4 + 32);
}

fn downBaseRows(c: config.Config, scratch_len: usize) u32 {
    return baseChunkRows(scratch_len, @as(usize, c.intermediate) * 2 + @as(usize, c.hidden) * 4 + 32);
}

fn qkvgStageBytes(c: config.Config, take: u32, shared_suh: bool) usize {
    const n_rot: usize = if (shared_suh) 1 else 4;
    const t: usize = take;
    return n_rot * align256(t * c.hidden * 2) + 2 * align256(t * c.qDim() * 4) + 2 * align256(t * c.kvDim() * 4);
}

fn oStageBytes(c: config.Config, take: u32) usize {
    const t: usize = take;
    return align256(t * c.qDim() * 2) + align256(t * c.hidden * 4);
}

fn guStageBytes(c: config.Config, take: u32, shared_suh: bool) usize {
    const n_gu: usize = if (shared_suh) 1 else 2;
    const t: usize = take;
    return n_gu * align256(t * c.hidden * 2) + 2 * align256(t * c.intermediate * 4);
}

fn downStageBytes(c: config.Config, take: u32) usize {
    return align256(@as(usize, take) * c.hidden * 4);
}

/// True iff unchunked fused prefill would either overflow scratch or exceed any `exl3.zig` chunk bound.
pub fn needsChunk(m: *const weights.Model, scratch_len: usize, rows: u32, peak_bytes: usize) bool {
    if (peak_bytes > scratch_len) return true;
    const c = m.c;
    if (rows > oBaseRows(c, scratch_len) or rows > downBaseRows(c, scratch_len)) return true;
    for (m.layers) |lay| {
        if (rows > qkvgBaseRows(c, scratch_len, lay.shared_qkvg_suh)) return true;
        if (rows > guBaseRows(c, scratch_len, lay.shared_gu_suh)) return true;
    }
    return false;
}

/// True iff every stage's base-matched chunk fits in `scratch_len - rstd_bytes` without splitting below `base_max`.
pub fn canChunk(m: *const weights.Model, scratch_len: usize, rows: u32) bool {
    const rstd_bytes = align256(@as(usize, rows) * 4);
    if (rstd_bytes >= scratch_len) return false;
    const avail = scratch_len - rstd_bytes;
    const c = m.c;
    if (oStageBytes(c, @min(rows, oBaseRows(c, scratch_len))) > avail) return false;
    if (downStageBytes(c, @min(rows, downBaseRows(c, scratch_len))) > avail) return false;
    for (m.layers) |lay| {
        if (qkvgStageBytes(c, @min(rows, qkvgBaseRows(c, scratch_len, lay.shared_qkvg_suh)), lay.shared_qkvg_suh) > avail) return false;
        if (guStageBytes(c, @min(rows, guBaseRows(c, scratch_len, lay.shared_gu_suh)), lay.shared_gu_suh) > avail) return false;
    }
    return true;
}

/// Encodes large-row prefill (`Layout.peak_bytes > scratch.length()`) with fused seams and 128-row-aligned chunking.
pub fn encodeChunked(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    fp: *const exl3_fuse.Pipelines,
    ex: *const exl3.Gpu,
    st: *const State,
    sc: *const round.Scratch,
    e_in: mtl.ComputeEncoder,
    opt: forward.Options,
) void {
    var e = e_in;
    const c = m.c;
    const rows = sc.rows;
    const H = c.hidden;
    const I = c.intermediate;
    const Q = c.qDim();
    const KV = c.kvDim();
    const sm_scale = c.smScale();
    const np = &ex.nax.?;
    const scratch = ex.scratch;
    const rstd_bytes = align256(@as(usize, rows) * 4);
    const rstd_ref = Ref{ .buf = scratch, .off = scratch.length() - rstd_bytes };

    // Layer 0 entry rstd over all rows.
    fp.postNormRstd(e, sc.ref("h"), sc.ref("o"), m.layers[0].input_norm, rstd_ref, rows, H, false, true, c.post_norm_eps, c.rms_norm_eps);
    sync(e);

    for (m.layers, 0..) |*lay, li| {
        const is_full = c.is_full[li];
        const kv_idx = c.layer_kv_idx[li];
        const k_cache: kernels.Ref = .{ .buf = if (is_full) st.full_k[kv_idx] else st.slide_k[kv_idx] };
        const v_cache: kernels.Ref = .{ .buf = if (is_full) st.full_v[kv_idx] else st.slide_v[kv_idx] };
        const kv_stride: u32 = if (is_full) st.limits.max_ctx else st.limits.ring_size;
        const ring_mask: u32 = if (is_full) 0 else (st.limits.ring_size - 1);
        const window: u32 = if (is_full) 0 else c.sliding_window;
        const tapped = if (opt.drafter) |dr| dr.c.tapIndexOf(li) != null else false;
        const skip_post_kv = forward.skipFinalLayerPostKv(sc.single_slot, sc.is_tree, li + 1 == m.layers.len, tapped, rows, opt.logits_rows);

        // 1. Chunked fused norm+rotate_in -> concurrent Q/K/V/Gate NAX -> fused rotate_out+QK-RoPE+KV.
        {
            const qkvg_em = [4]Exl3Mat{ lay.q_proj.exl3, lay.k_proj.exl3, lay.v_proj.exl3, lay.gate_proj.exl3 };
            const qkvg_m = [4]proj.Matrix{ qkvg_em[0].mat, qkvg_em[1].mat, qkvg_em[2].mat, qkvg_em[3].mat };
            const n_rot: usize = if (lay.shared_qkvg_suh) 1 else 4;
            const max_r = qkvgBaseRows(c, scratch.length(), lay.shared_qkvg_suh);
            var done: u32 = 0;
            while (done < rows) {
                const take = @min(rows - done, max_r);
                const rot_h = align256(@as(usize, take) * H * 2);
                const sums_q = align256(@as(usize, take) * Q * 4);
                const sums_kv = align256(@as(usize, take) * KV * 4);
                var rot_v: [4]proj.View = undefined;
                for (0..n_rot) |ri| rot_v[ri] = .{ .buffer = scratch, .offset = ri * rot_h };
                const s_base = n_rot * rot_h;
                const sums_v = [4]proj.View{
                    .{ .buffer = scratch, .offset = s_base },
                    .{ .buffer = scratch, .offset = s_base + sums_q },
                    .{ .buffer = scratch, .offset = s_base + sums_q + sums_kv },
                    .{ .buffer = scratch, .offset = s_base + sums_q + 2 * sums_kv },
                };
                fp.normRotInBlk(e, sc.ref("h").at(@as(usize, done) * H * 2), lay.input_norm, rstd_ref.at(@as(usize, done) * 4), qkvg_m[0..n_rot], rot_v[0..n_rot], take, H, true);
                sync(e);
                for (0..4) |i| {
                    if (skip_post_kv and (i == 0 or i == 3)) continue;
                    const nr = qkvg_em[i].nax.?;
                    const rv = rot_v[if (lay.shared_qkvg_suh) 0 else i];
                    np.encodeMatmulPrefill(e, qkvg_em[i].mat, nr.kind, nr.buf, nr.offset, rv, sums_v[i], take, .seq_128x64) catch unreachable;
                }
                sync(e);
                fp.qkvgRotOutRopeKv(
                    e,
                    sums_v,
                    qkvg_m,
                    sc.ref("q").at(@as(usize, done) * Q * 2),
                    sc.ref("g").at(@as(usize, done) * Q * 2),
                    k_cache,
                    v_cache,
                    sc.ref("mrows").at(@as(usize, done) * @sizeOf(kernels.RowMeta)),
                    .{
                        .rows = take,
                        .n_heads = c.n_heads,
                        .n_kv = c.n_kv,
                        .kv_stride_slot = kv_stride,
                        .ring_mask = ring_mask,
                        .sv_signs_mask = 0,
                        .rope_mode = 1,
                        .eps = c.rms_norm_eps,
                        .qk_scale = c.qk_scale_factor,
                        .theta = c.rope_theta[li],
                    },
                );
                sync(e);
                done += take;
            }
        }

        // Non-final prefill chunk on the final untapped layer only needs KV cache writes above.
        if (skip_post_kv) {
            if (opt.seam) |s| e = s.after(li, e);
            break;
        }

        // 2. Full-sequence Attention + fused sigmoid gate.
        if (sc.single_slot and rows > 16) {
            k.attnPrefill(e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("g"), sc.ref("attn_out"), .{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .kv_stride_slot = kv_stride,
                .ring_mask = ring_mask,
                .window = window,
                .splits = 1,
                .sm_scale = sm_scale,
            });
        } else {
            std.debug.assert(rows <= round.logits_rows_max);
            const splits: u32 = if (is_full) round.max_splits else 4;
            k.attnDecode(e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("g"), sc.ref("attn_out"), sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), .{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .kv_stride_slot = kv_stride,
                .ring_mask = ring_mask,
                .window = window,
                .splits = splits,
                .sm_scale = sm_scale,
            });
        }
        sync(e);

        // 3. O projection (unchunked for <=2048 rows on 96 MiB scratch) -> post_attn_norm + pre_ffn rstd.
        {
            const o_em = lay.o_proj.exl3;
            const o_nr = o_em.nax.?;
            const max_r = oBaseRows(c, scratch.length());
            var done: u32 = 0;
            while (done < rows) {
                const take = @min(rows - done, max_r);
                const rot_q = align256(@as(usize, take) * Q * 2);
                const rot_o = proj.View{ .buffer = scratch, .offset = 0 };
                const sums_o = proj.View{ .buffer = scratch, .offset = rot_q };
                const attn_v = proj.View{ .buffer = sc.attn_out, .offset = @as(usize, done) * Q * 2 };
                const o_v = proj.View{ .buffer = sc.o, .offset = @as(usize, done) * H * 2 };
                nax_mod.encodeRotateIn(&ex.pipes, e, o_em.mat, attn_v, rot_o, .{ .count = take, .x_stride = Q, .y_stride = H, .output = .bf16 }) catch unreachable;
                sync(e);
                np.encodeMatmulPrefill(e, o_em.mat, o_nr.kind, o_nr.buf, o_nr.offset, rot_o, sums_o, take, .seq_128x64) catch unreachable;
                sync(e);
                nax_mod.encodeRotateOut(&ex.pipes, e, o_em.mat, sums_o, o_v, .{ .count = take, .x_stride = Q, .y_stride = H, .output = .bf16 }) catch unreachable;
                sync(e);
                done += take;
            }
            fp.postNormRstd(e, sc.ref("h"), sc.ref("o"), lay.post_attn_norm, rstd_ref, rows, H, true, true, c.post_norm_eps, c.rms_norm_eps);
            sync(e);
        }

        // 4. Chunked MLP Gate+Up -> fused rot_out_swiglu_rot_in directly into sc.mlp_act (reuses unused scratch).
        const d_em = lay.mlp_down.exl3;
        {
            const g_em = lay.mlp_gate.exl3;
            const u_em = lay.mlp_up.exl3;
            const gu_m = [2]proj.Matrix{ g_em.mat, u_em.mat };
            const n_gu: usize = if (lay.shared_gu_suh) 1 else 2;
            const max_r = guBaseRows(c, scratch.length(), lay.shared_gu_suh);
            var done: u32 = 0;
            while (done < rows) {
                const take = @min(rows - done, max_r);
                const rot_h = align256(@as(usize, take) * H * 2);
                const sums_i = align256(@as(usize, take) * I * 4);
                const rot_gu = [2]proj.View{
                    .{ .buffer = scratch, .offset = 0 },
                    .{ .buffer = scratch, .offset = rot_h },
                };
                const sums_g = proj.View{ .buffer = scratch, .offset = n_gu * rot_h };
                const sums_u = proj.View{ .buffer = scratch, .offset = n_gu * rot_h + sums_i };
                fp.normRotInBlk(e, sc.ref("h").at(@as(usize, done) * H * 2), lay.pre_ffn_norm, rstd_ref.at(@as(usize, done) * 4), gu_m[0..n_gu], rot_gu[0..n_gu], take, H, true);
                sync(e);
                np.encodeMatmulPrefill(e, g_em.mat, g_em.nax.?.kind, g_em.nax.?.buf, g_em.nax.?.offset, rot_gu[0], sums_g, take, .seq_128x64) catch unreachable;
                np.encodeMatmulPrefill(e, u_em.mat, u_em.nax.?.kind, u_em.nax.?.buf, u_em.nax.?.offset, rot_gu[if (lay.shared_gu_suh) 0 else 1], sums_u, take, .seq_128x64) catch unreachable;
                sync(e);
                fp.rotOutSwigluRotIn(e, sums_g, sums_u, g_em.mat, u_em.mat, d_em.mat, .{ .buffer = sc.mlp_act, .offset = @as(usize, done) * I * 2 }, take, I);
                sync(e);
                done += take;
            }
        }

        // 5. MLP down (unchunked for <=2048 rows reading rotated sc.mlp_act directly into scratch sums_down).
        {
            const d_nr = d_em.nax.?;
            const max_r = downBaseRows(c, scratch.length());
            var done: u32 = 0;
            while (done < rows) {
                const take = @min(rows - done, max_r);
                const rot_d = proj.View{ .buffer = sc.mlp_act, .offset = @as(usize, done) * I * 2 };
                const sums_d = proj.View{ .buffer = scratch, .offset = 0 };
                const o_v = proj.View{ .buffer = sc.o, .offset = @as(usize, done) * H * 2 };
                np.encodeMatmulPrefill(e, d_em.mat, d_nr.kind, d_nr.buf, d_nr.offset, rot_d, sums_d, take, .seq_128x64) catch unreachable;
                sync(e);
                nax_mod.encodeRotateOut(&ex.pipes, e, d_em.mat, sums_d, o_v, .{ .count = take, .x_stride = I, .y_stride = H, .output = .bf16 }) catch unreachable;
                sync(e);
                done += take;
            }
        }

        // 6. Post-FFN norm + next-layer rstd + optional DFlash-2 tap.
        const has_next = (li + 1 < m.layers.len);
        fp.postNormRstd(e, sc.ref("h"), sc.ref("o"), lay.post_ffn_norm, rstd_ref, rows, H, true, has_next, c.post_norm_eps, c.rms_norm_eps);
        sync(e);
        if (opt.drafter) |dr| if (dr.c.tapIndexOf(li)) |tap_idx| {
            dr.encodeTap(e, sc.ref("h"), rows, tap_idx);
            sync(e);
        };
        if (opt.seam) |s| e = s.after(li, e);
    }

    if (opt.drafter) |dr| {
        dr.encodeContextUpdate(k, e, sc.ref("mrows"), rows, false);
    }

    exl3_fuse.encodeTailLogits(m, k, fp, ex, sc, e, opt.logits_rows, false);
}

test "exl3_prefill_fuse matches exl3.zig chunk bounds and never splits below base_max" {
    const c30 = config.Config{
        .layers = 2,
        .hidden = 6656,
        .intermediate = 19968,
        .n_heads = 32,
        .n_kv = 2,
        .head_dim = 128,
    };
    var layers30 = [_]weights.Layer{ undefined, undefined };
    layers30[0].shared_qkvg_suh = true;
    layers30[0].shared_gu_suh = false;
    layers30[1].shared_qkvg_suh = false;
    layers30[1].shared_gu_suh = true;
    const m30 = weights.Model{
        .a = std.testing.allocator,
        .c = c30,
        .embed = undefined,
        .final_norm = undefined,
        .lm_head = undefined,
        .layers = &layers30,
        .has_exl3 = true,
    };
    const sc96 = exl3.scratch_bytes;
    try std.testing.expectEqual(@as(u32, 1024), qkvgBaseRows(c30, sc96, false));
    try std.testing.expectEqual(@as(u32, 2048), qkvgBaseRows(c30, sc96, true));
    try std.testing.expectEqual(@as(u32, 2816), oBaseRows(c30, sc96));
    try std.testing.expectEqual(@as(u32, 512), guBaseRows(c30, sc96, false));
    try std.testing.expectEqual(@as(u32, 1408), downBaseRows(c30, sc96));
    try std.testing.expect(!needsChunk(&m30, sc96, 504, exl3_fuse.unchunkedPeakBytes(c30, 504)));
    try std.testing.expect(needsChunk(&m30, sc96, 505, exl3_fuse.unchunkedPeakBytes(c30, 505)));
    try std.testing.expect(canChunk(&m30, sc96, 505));
    try std.testing.expect(!needsChunk(&m30, sc96, 512, sc96));
    // Rows 513..546 exceed GU base_max=512 even when unchunked peak_bytes <= scratch_len.
    try std.testing.expect(needsChunk(&m30, sc96, 520, sc96));
    try std.testing.expect(canChunk(&m30, sc96, 520));
    try std.testing.expect(canChunk(&m30, sc96, 2048));
    try std.testing.expect(canChunk(&m30, sc96, 8192));

    // Tight scratch where rstd prevents a full base_max chunk must refuse rather than split below base_max.
    const c_tiny = config.Config{ .layers = 1, .hidden = 256, .intermediate = 512, .n_heads = 4, .n_kv = 2, .head_dim = 128 };
    var lay_tiny = [_]weights.Layer{undefined};
    lay_tiny[0].shared_qkvg_suh = false;
    lay_tiny[0].shared_gu_suh = false;
    const m_tiny = weights.Model{
        .a = std.testing.allocator,
        .c = c_tiny,
        .embed = undefined,
        .final_norm = undefined,
        .lm_head = undefined,
        .layers = &lay_tiny,
        .has_exl3 = true,
    };
    const o_base_b: usize = @as(usize, c_tiny.qDim()) * 2 + @as(usize, c_tiny.hidden) * 4 + 32;
    const tight = 128 * o_base_b;
    try std.testing.expectEqual(@as(u32, 128), oBaseRows(c_tiny, tight));
    try std.testing.expect(!canChunk(&m_tiny, tight, 2000));
}
