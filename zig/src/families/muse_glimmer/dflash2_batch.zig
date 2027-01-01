//! Multi-slot batched DFlash-2 speculative drafting in 1 CB (strictly lossless BF16 + Q8_g64 NAX, 0-ULP on S=1..8 Q8).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const store = @import("store.zig");
const kernels = @import("kernels.zig");
const cfg = @import("dflash2_config.zig");
const state_mod = @import("state.zig");
const exl3_w = @import("exl3_weights.zig");
const exl3 = @import("exl3.zig");
const exl3_dflash = @import("exl3_dflash.zig");
const dflash2 = @import("dflash2.zig");

const Ref = store.Ref;
const Drafter = dflash2.Drafter;

pub const max_batch_slots: u32 = 8;

pub const DraftItem = struct {
    slot: u32,
    anchor_tok: u32,
    pos0: u32,
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Validates batch bounds, slot range, token range, and uniqueness (concurrent QK-RoPE writes require disjoint slots).
pub fn validateBatchItems(items: []const DraftItem, allocated_slots: u32, vocab: u32) !void {
    if (items.len == 0) return;
    if (items.len > max_batch_slots or items.len > allocated_slots) return error.InvalidSlot;
    for (items, 0..) |it, i| {
        if (it.slot >= allocated_slots) return error.InvalidSlot;
        if (it.anchor_tok >= vocab) return error.MuseGlimmerTokenOutOfRange;
        for (items[0..i]) |prev| {
            if (prev.slot == it.slot) return error.DuplicateDraftSlot;
        }
    }
}

/// Byte sizes for the 21 per-draft scratch buffers (plus optional `k_tmp`/`v_tmp` growth when `max_rows < S * B`).
pub const ScratchSizes = struct {
    pub const base_count: usize = 21;
    pub const max_count: usize = 23;

    bytes: [max_count]usize,
    grow_kv_tmp: bool,

    pub fn compute(c: cfg.DConfig, logits_stride: u32, want_slots: u32, cur_kv_tmp_bytes: usize) !ScratchSizes {
        if (want_slots == 0 or want_slots > max_batch_slots) return error.InvalidSlot;
        const S: usize = want_slots;
        const B: usize = c.block_size;
        const B1: usize = B - 1;
        const H: usize = c.hidden;
        const I: usize = c.intermediate;
        const Q: usize = c.qDim();
        const KV: usize = c.kvDim();
        const V: usize = @max(c.vocab, logits_stride);
        const DYN: usize = c.convDynDim();
        const MB: usize = S * B;
        const MB1: usize = S * B1;
        const df_part_slots: usize = MB * c.n_heads * 8;
        const need_kv_tmp: usize = MB * KV * 2;
        const grow_kv_tmp = cur_kv_tmp_bytes < need_kv_tmp;
        return .{
            .grow_kv_tmp = grow_kv_tmp,
            .bytes = .{
                MB * H * 2, // 0: x
                MB * H * 2, // 1: h
                MB * DYN * 2, // 2: dyn
                MB * H * 2, // 3: c16
                MB * Q * 2, // 4: q
                MB * Q * 2, // 5: a_out
                df_part_slots * c.head_dim * 4, // 6: part_o
                df_part_slots * 4, // 7: part_m
                df_part_slots * 4, // 8: part_l
                MB * H * 2, // 9: o
                MB * I * 2, // 10: mlp_gate
                MB * I * 2, // 11: mlp_up
                MB * I * 2, // 12: mlp_act
                MB1 * V * 4, // 13: logits
                MB1 * cfg.topk_chunks * cfg.topk_k * 4, // 14: p1_v
                MB1 * cfg.topk_chunks * cfg.topk_k * 4, // 15: p1_i
                MB1 * cfg.topk_k * 4, // 16: uv
                MB1 * cfg.topk_k * 4, // 17: ui
                MB1 * c.sel_rank * 2, // 18: sg_h
                MB1 * 4, // 19: out_drafts
                MB1 * cfg.topk_k * cfg.topk_k * 4, // 20: edge_probs
                if (grow_kv_tmp) need_kv_tmp else 0, // 21: k_tmp
                if (grow_kv_tmp) need_kv_tmp else 0, // 22: v_tmp
            },
        };
    }

    pub fn activeCount(self: ScratchSizes) usize {
        return if (self.grow_kv_tmp) max_count else base_count;
    }
};

/// Allocates all buffers first and commits only on full success; releases all prior buffers on OOM.
pub fn atomicGrow(
    comptime Buf: type,
    ctx: anytype,
    sizes: []const usize,
) !void {
    std.debug.assert(sizes.len <= ScratchSizes.max_count);
    var newly: [ScratchSizes.max_count]Buf = undefined;
    var built: usize = 0;
    errdefer for (0..built) |i| newly[i].deinit();
    for (sizes) |nbytes| {
        newly[built] = try ctx.allocBuf(nbytes);
        built += 1;
    }
    ctx.commit(newly[0..built]);
}

/// Lazily grows draft scratch buffers to hold `want_slots` concurrent 16-row draft blocks (0 extra bytes for 1-slot).
pub fn growDraftBatch(
    dr: *Drafter,
    device: mtl.Device,
    want_slots: u32,
    resident: ?mtl.ResidencySet,
) !void {
    if (want_slots <= dr.sc.draft_slots) return;
    const cur_kv = @min(dr.sc.k_tmp.length(), dr.sc.v_tmp.length());
    const sz = try ScratchSizes.compute(dr.c, dr.logits_stride, want_slots, cur_kv);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const GrowCtx = struct {
        dr: *Drafter,
        device: mtl.Device,
        resident: ?mtl.ResidencySet,
        want_slots: u32,
        grow_kv_tmp: bool,

        fn allocBuf(self: *@This(), nbytes: usize) !mtl.Buffer {
            const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
            return self.device.buffer(nbytes, opts);
        }

        fn commit(self: *@This(), bufs: []const mtl.Buffer) void {
            const sc = &self.dr.sc;
            const dsts = [_]*mtl.Buffer{
                &sc.x,          &sc.h,      &sc.dyn,     &sc.c16,    &sc.q,
                &sc.a_out,      &sc.part_o, &sc.part_m,  &sc.part_l, &sc.o,
                &sc.mlp_gate,   &sc.mlp_up, &sc.mlp_act, &sc.logits, &sc.p1_v,
                &sc.p1_i,       &sc.uv,     &sc.ui,      &sc.sg_h,   &sc.out_drafts,
                &sc.edge_probs, &sc.k_tmp,  &sc.v_tmp,
            };
            for (bufs, 0..) |nb, i| {
                const ob = dsts[i].*;
                dsts[i].* = nb;
                state_mod.State.swapResidency(self.resident, ob, nb);
            }
            if (self.resident) |r| r.requestResidency();
            sc.draft_slots = self.want_slots;
        }
    };

    var ctx = GrowCtx{
        .dr = dr,
        .device = device,
        .resident = resident,
        .want_slots = want_slots,
        .grow_kv_tmp = sz.grow_kv_tmp,
    };
    try atomicGrow(mtl.Buffer, &ctx, sz.bytes[0..sz.activeCount()]);
}

/// Multi-slot EXL3 verify step costs (1..64 rows) matching M5 Ultra NAX m16/m32/m64 0-ULP kernels.
pub const df_shared_costs_exl3 = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 23.0 },  .{ .width = 2, .ms = 23.1 },  .{ .width = 4, .ms = 23.4 },
    .{ .width = 8, .ms = 23.9 },  .{ .width = 12, .ms = 24.5 }, .{ .width = 16, .ms = 25.0 },
    .{ .width = 17, .ms = 30.8 }, .{ .width = 24, .ms = 31.1 }, .{ .width = 32, .ms = 31.4 },
    .{ .width = 33, .ms = 55.5 }, .{ .width = 48, .ms = 56.8 }, .{ .width = 64, .ms = 58.0 },
};

/// Multi-slot BF16 verify costs (1..128 rows) so shared batches don't hit linear extrapolation at row 17.
pub const df_shared_costs_bf16 = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 64.5 },  .{ .width = 16, .ms = 65.5 },   .{ .width = 32, .ms = 70.0 },
    .{ .width = 64, .ms = 86.0 }, .{ .width = 128, .ms = 128.0 },
};

/// Builds `lanes.Model` facts with multi-slot `shared_costs`, `shared_trees = false`, and 0-ULP EXL3 row cap (<=64).
pub fn modelFacts(draft_block: ?u32, has_exl3: bool, max_streams: u32, window: u32, batch_rows: u32) lanes.Model {
    const safe_batch = if (has_exl3) @min(batch_rows, 64) else batch_rows;
    var m = exl3_dflash.modelFacts(draft_block, has_exl3, max_streams, window, safe_batch);
    if (draft_block) |B| {
        m.shared_trees = false;
        m.shared_costs = if (has_exl3) &df_shared_costs_exl3 else &df_shared_costs_bf16;
        if (has_exl3) m.shared_step_ms = 7.2 / @as(f64, @floatFromInt(@max(B -| 1, 1)));
    }
    return m;
}

inline fn dispatchSwizzled(e: mtl.ComputeEncoder, n_tiles: u32, m_tiles: u32, bm: u32, threads: u32) void {
    const grid = if (bm > 16) mtl.Size.of(m_tiles, n_tiles, 1) else mtl.Size.of(n_tiles, m_tiles, 1);
    e.dispatchGroups(grid, mtl.Size.of(threads, 1, 1));
}

/// Dispatches packed Q8_g64 SK=8 NAX GEMM (BM=32/64, 0-ULP with BM=16), or BF16 fallback.
pub fn encodeDenseBatched(
    dr: *const Drafter,
    k: *const kernels.Kernels,
    e: mtl.ComputeEncoder,
    x: Ref,
    bf16_w: Ref,
    wp_buf: ?mtl.Buffer,
    sp_buf: ?mtl.Buffer,
    q8m: cfg.Q8Mat,
    y: Ref,
    f32_out: bool,
    a: kernels.DenseArgs,
) void {
    if (a.rows <= 128 and (a.K & 511) == 0 and (a.N & 15) == 0) {
        if (wp_buf) |wp| if (sp_buf) |sp| {
            if (dr.pipes.q8DensePipeForRows(f32_out, a.rows)) |d| {
                e.setPipeline(d.pipe);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(wp, q8m.wp_off, 1);
                e.setBuffer(sp, q8m.sp_off, 2);
                e.setBuffer(y.buf, y.off, 3);
                e.setValue(a, 4);
                dispatchSwizzled(e, a.N / 16, ceilDiv(a.rows, d.bm), d.bm, d.threads);
                return;
            }
        };
    }
    k.dense(e, x, bf16_w, y, f32_out, a);
}

/// Dispatches fused Q8_g64 SK=8 NAX Gate+Up+SwiGLU (BM=32/16, 0-ULP with BM=16), or BF16 fallback.
pub fn encodeGateUpSwigluBatched(
    dr: *const Drafter,
    k: *const kernels.Kernels,
    e: mtl.ComputeEncoder,
    x: Ref,
    lay: *const cfg.DLayer,
    act: Ref,
    a: kernels.DenseArgs,
) void {
    if (a.rows <= 128 and (a.K & 511) == 0 and (a.N & 15) == 0) {
        if (dr.q8_wp) |wp| if (dr.q8_sp) |sp| {
            if (dr.pipes.q8GuSwigluPipeForRows(a.rows)) |d| {
                e.setPipeline(d.pipe);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(wp, lay.mlp_gate_q8.wp_off, 1);
                e.setBuffer(sp, lay.mlp_gate_q8.sp_off, 2);
                e.setBuffer(wp, lay.mlp_up_q8.wp_off, 3);
                e.setBuffer(sp, lay.mlp_up_q8.sp_off, 4);
                e.setBuffer(act.buf, act.off, 5);
                e.setValue(a, 6);
                dispatchSwizzled(e, a.N / 16, ceilDiv(a.rows, d.bm), d.bm, d.threads);
                return;
            }
        };
    }
    k.gateUpSwiglu(e, x, lay.mlp_gate, lay.mlp_up, act, .{ .buf = dr.sc.mlp_gate }, .{ .buf = dr.sc.mlp_up }, a);
}

pub const LmHeadPlan = struct {
    pipe: mtl.Pipeline,
    grid: mtl.Size,
    threads: u32,
    bm: u32,
};

/// Plans batched Q4_g64 SK=8 NAX lm_head dispatch (BM=16/32/64, 0-ULP with BM=16), or null for fallback.
pub fn planQ4LmHeadBatched(pipes: *const cfg.DfPipelines, rows: u32, hidden: u32, vocab: u32) ?LmHeadPlan {
    if (rows == 0 or rows > 128 or hidden == 0 or vocab == 0 or (hidden & 511) != 0 or (vocab & 15) != 0) return null;
    const d = pipes.q4LmHeadPipeForRows(rows) orelse return null;
    const n_tiles = vocab / 16;
    const m_tiles = ceilDiv(rows, d.bm);
    const grid = if (d.bm > 16) mtl.Size.of(m_tiles, n_tiles, 1) else mtl.Size.of(n_tiles, m_tiles, 1);
    return .{ .pipe = d.pipe, .grid = grid, .threads = d.threads, .bm = d.bm };
}

fn encodeLmHeadBatched(
    dr: *const Drafter,
    k: *const kernels.Kernels,
    exl3_gpu: ?*const exl3.Gpu,
    e: mtl.ComputeEncoder,
    x: Ref,
    target_lm_head: exl3_w.Linear,
    logits: Ref,
    rows: u32,
) void {
    const H = dr.c.hidden;
    const V = dr.c.vocab;
    if (dr.lmh_wp) |wp| if (dr.lmh_sp) |sp| {
        if (planQ4LmHeadBatched(&dr.pipes, rows, H, V)) |plan| {
            e.setPipeline(plan.pipe);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(wp, 0, 1);
            e.setBuffer(sp, 0, 2);
            e.setBuffer(logits.buf, logits.off, 3);
            e.setValue(kernels.DenseArgs{ .K = H, .N = V, .rows = rows, .x_stride = H, .y_stride = dr.logits_stride }, 4);
            e.dispatchGroups(plan.grid, mtl.Size.of(plan.threads, 1, 1));
            return;
        }
    };
    exl3_dflash.encodeDraftLmHead(&dr.pipes, k, exl3_gpu, e, x, target_lm_head, dr.lmh_wp, dr.lmh_sp, logits, dr.logits_stride, rows, H, V);
}

/// Encodes `items.len` draft blocks in 1 CB (`<= 1` bypasses to `encodeDraft`; BF16 `S>=3` verified 0-ULP by target).
pub fn encodeDraftBatch(
    dr: *const Drafter,
    k: *const kernels.Kernels,
    exl3_gpu: ?*const exl3.Gpu,
    e: mtl.ComputeEncoder,
    target_embed: Ref,
    target_lm_head: exl3_w.Linear,
    out_mult: f32,
    softcap: f32,
    items: []const DraftItem,
    need_edges: bool,
) void {
    if (items.len == 0) return;
    if (items.len == 1) {
        dr.encodeDraft(k, exl3_gpu, e, target_embed, target_lm_head, out_mult, softcap, items[0].slot, items[0].anchor_tok, items[0].pos0);
        return;
    }
    std.debug.assert(items.len <= max_batch_slots and items.len <= dr.sc.draft_slots);

    const c = dr.c;
    const n_slots: u32 = @intCast(items.len);
    const B = c.block_size;
    const B1 = B - 1;
    const total_rows = n_slots * B;
    const total_mask = n_slots * B1;
    const H = c.hidden;
    const I = c.intermediate;
    const Q = c.qDim();
    const KV = c.kvDim();
    const DYN = c.convDynDim();
    const ring_mask = dr.ring_size - 1;
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const H4 = H >> 2;
    const part_slot_elems: usize = @as(usize, B) * c.n_heads * 8;

    // 1. Concurrent per-slot block embed into contiguous dr.sc.x[s * B .. (s+1) * B]
    for (items, 0..) |it, s| {
        e.setPipeline(dr.pipes.block_embed);
        e.setBuffer(target_embed.buf, target_embed.off, 0);
        e.setBuffer(dr.sc.x, s * @as(usize, B) * H * 2, 1);
        e.setValue(cfg.DfEmbedArgs{ .hidden = H, .block = B, .anchor_tok = it.anchor_tok, .mask_tok = c.mask_token_id }, 2);
        e.dispatchGroups(mtl.Size.of(ceilDiv(H4, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
    }
    sync(e);

    // 2. Five DFlash-2 layers batched across all total_rows = n_slots * B
    for (dr.layers, 0..) |*lay, li| {
        k.rmsNormPlain(e, .{ .buf = dr.sc.x }, lay.in_norm, .{ .buf = dr.sc.h }, .{ .D = H, .rows = total_rows, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps });
        sync(e);

        encodeDenseBatched(dr, k, e, .{ .buf = dr.sc.h }, lay.aconv_proj, dr.q8_wp, dr.q8_sp, lay.aconv_q8, .{ .buf = dr.sc.dyn }, false, .{ .K = H, .N = DYN, .rows = total_rows, .x_stride = H, .y_stride = DYN });
        sync(e);
        e.setPipeline(dr.pipes.conv_prep);
        e.setBuffer(dr.sc.h, 0, 0);
        e.setBuffer(dr.sc.dyn, 0, 1);
        e.setBuffer(lay.aconv_base.buf, lay.aconv_base.off, 2);
        e.setBuffer(dr.sc.c16, 0, 3);
        e.setValue(cfg.DfConvArgs{ .rows = total_rows, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
        e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(total_rows, 4), 1), mtl.Size.of(64, 4, 1));
        sync(e);

        encodeDenseBatched(dr, k, e, .{ .buf = dr.sc.c16 }, lay.q_proj, dr.q8_wp, dr.q8_sp, lay.q_q8, .{ .buf = dr.sc.q }, false, .{ .K = H, .N = Q, .rows = total_rows, .x_stride = H, .y_stride = Q });
        encodeDenseBatched(dr, k, e, .{ .buf = dr.sc.c16 }, lay.k_proj, dr.q8_wp, dr.q8_sp, lay.k_q8, .{ .buf = dr.sc.k_tmp }, false, .{ .K = H, .N = KV, .rows = total_rows, .x_stride = H, .y_stride = KV });
        encodeDenseBatched(dr, k, e, .{ .buf = dr.sc.c16 }, lay.v_proj, dr.q8_wp, dr.q8_sp, lay.v_q8, .{ .buf = dr.sc.v_tmp }, false, .{ .K = H, .N = KV, .rows = total_rows, .x_stride = H, .y_stride = KV });
        sync(e);

        // Concurrent per-slot QK-norm + RoPE + draft K/V store (disjoint slots & row slices).
        for (items, 0..) |it, s| {
            e.setPipeline(dr.pipes.qk_norm_rope_kv);
            e.setBuffer(dr.sc.q, s * @as(usize, B) * Q * 2, 0);
            e.setBuffer(dr.sc.k_tmp, s * @as(usize, B) * KV * 2, 1);
            e.setBuffer(dr.sc.v_tmp, s * @as(usize, B) * KV * 2, 2);
            e.setBuffer(lay.q_norm.buf, lay.q_norm.off, 3);
            e.setBuffer(lay.k_norm.buf, lay.k_norm.off, 4);
            e.setBuffer(dr.kc[li], 0, 5);
            e.setBuffer(dr.vc[li], 0, 6);
            e.setBuffer(dr.sc.out_drafts, 0, 7);
            e.setValue(cfg.DfQkRopeArgs{
                .rows = B,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .slot = it.slot,
                .pos0 = it.pos0,
                .mode = 1,
                .eps = c.rms_norm_eps,
                .theta = c.rope_theta,
            }, 8);
            e.dispatchGroups(mtl.Size.of(c.n_heads + c.n_kv, B, 1), mtl.Size.of(64, 1, 1));
        }
        sync(e);

        // Concurrent per-slot non-causal sliding-window GQA attention (NAX Split-K or Metal 3.2 fallback).
        const use_nax = (B == 16 and c.head_dim == 128 and dr.pipes.attn_nax != null);
        var slot_splits: [max_batch_slots]u32 = @splat(1);
        var any_split = false;
        for (items, 0..) |it, s| {
            const lo_min: u32 = if (it.pos0 + 1 > c.sliding_window) (it.pos0 + 1 - c.sliding_window) else 0;
            const span: u32 = (it.pos0 + B) - lo_min;
            const df_splits: u32 = if (use_nax and span > 128 and dr.pipes.attn_reduce != null) 8 else 1;
            slot_splits[s] = df_splits;
            if (df_splits > 1) any_split = true;
            const attn_args = cfg.DfAttnArgs{
                .rows = B,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .slot = it.slot,
                .pos0 = it.pos0,
                .window = c.sliding_window,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .splits = df_splits,
                .sm_scale = sm_scale,
            };
            const q_off = s * @as(usize, B) * Q * 2;
            if (use_nax) {
                e.setPipeline(dr.pipes.attn_nax.?);
                e.setBuffer(dr.sc.q, q_off, 0);
                e.setBuffer(dr.kc[li], 0, 1);
                e.setBuffer(dr.vc[li], 0, 2);
                e.setBuffer(dr.sc.a_out, q_off, 3);
                e.setBuffer(dr.sc.part_o, s * part_slot_elems * c.head_dim * 4, 4);
                e.setBuffer(dr.sc.part_m, s * part_slot_elems * 4, 5);
                e.setBuffer(dr.sc.part_l, s * part_slot_elems * 4, 6);
                e.setValue(attn_args, 7);
                e.dispatchGroups(mtl.Size.of(c.n_heads, df_splits, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(dr.pipes.attn);
                e.setBuffer(dr.sc.q, q_off, 0);
                e.setBuffer(dr.kc[li], 0, 1);
                e.setBuffer(dr.vc[li], 0, 2);
                e.setBuffer(dr.sc.a_out, q_off, 3);
                e.setValue(attn_args, 4);
                e.dispatchGroups(mtl.Size.of(c.n_heads, B, 1), mtl.Size.of(128, 1, 1));
            }
        }
        if (any_split) {
            sync(e);
            for (items, 0..) |it, s| {
                const df_splits = slot_splits[s];
                if (df_splits <= 1) continue;
                const attn_args = cfg.DfAttnArgs{
                    .rows = B,
                    .n_heads = c.n_heads,
                    .n_kv = c.n_kv,
                    .slot = it.slot,
                    .pos0 = it.pos0,
                    .window = c.sliding_window,
                    .ring_size = dr.ring_size,
                    .ring_mask = ring_mask,
                    .splits = df_splits,
                    .sm_scale = sm_scale,
                };
                e.setPipeline(dr.pipes.attn_reduce.?);
                e.setBuffer(dr.sc.part_o, s * part_slot_elems * c.head_dim * 4, 0);
                e.setBuffer(dr.sc.part_m, s * part_slot_elems * 4, 1);
                e.setBuffer(dr.sc.part_l, s * part_slot_elems * 4, 2);
                e.setBuffer(dr.sc.a_out, s * @as(usize, B) * Q * 2, 3);
                e.setValue(attn_args, 4);
                e.dispatchGroups(mtl.Size.of(c.n_heads / 4, B, 1), mtl.Size.of(128, 1, 1));
            }
        }
        sync(e);

        encodeDenseBatched(dr, k, e, .{ .buf = dr.sc.a_out }, lay.o_proj, dr.q8_wp, dr.q8_sp, lay.o_q8, .{ .buf = dr.sc.o }, false, .{ .K = Q, .N = H, .rows = total_rows, .x_stride = Q, .y_stride = H });
        sync(e);
        e.setPipeline(dr.pipes.conv_finish_add);
        e.setBuffer(dr.sc.x, 0, 0);
        e.setBuffer(dr.sc.o, 0, 1);
        e.setBuffer(dr.sc.dyn, 0, 2);
        e.setBuffer(lay.aconv_base.buf, lay.aconv_base.off, 3);
        e.setValue(cfg.DfConvArgs{ .rows = total_rows, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
        e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(total_rows, 4), 1), mtl.Size.of(64, 4, 1));
        sync(e);

        k.rmsNormPlain(e, .{ .buf = dr.sc.x }, lay.post_norm, .{ .buf = dr.sc.h }, .{ .D = H, .rows = total_rows, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps });
        sync(e);

        encodeDenseBatched(dr, k, e, .{ .buf = dr.sc.h }, lay.mconv_proj, dr.q8_wp, dr.q8_sp, lay.mconv_q8, .{ .buf = dr.sc.dyn }, false, .{ .K = H, .N = DYN, .rows = total_rows, .x_stride = H, .y_stride = DYN });
        sync(e);
        e.setPipeline(dr.pipes.conv_prep);
        e.setBuffer(dr.sc.h, 0, 0);
        e.setBuffer(dr.sc.dyn, 0, 1);
        e.setBuffer(lay.mconv_base.buf, lay.mconv_base.off, 2);
        e.setBuffer(dr.sc.c16, 0, 3);
        e.setValue(cfg.DfConvArgs{ .rows = total_rows, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
        e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(total_rows, 4), 1), mtl.Size.of(64, 4, 1));
        sync(e);

        encodeGateUpSwigluBatched(dr, k, e, .{ .buf = dr.sc.c16 }, lay, .{ .buf = dr.sc.mlp_act }, .{ .K = H, .N = I, .rows = total_rows, .x_stride = H, .y_stride = I });
        sync(e);

        encodeDenseBatched(dr, k, e, .{ .buf = dr.sc.mlp_act }, lay.mlp_down, dr.q8_wp, dr.q8_sp, lay.mlp_down_q8, .{ .buf = dr.sc.o }, false, .{ .K = I, .N = H, .rows = total_rows, .x_stride = I, .y_stride = H });
        sync(e);
        e.setPipeline(dr.pipes.conv_finish_add);
        e.setBuffer(dr.sc.x, 0, 0);
        e.setBuffer(dr.sc.o, 0, 1);
        e.setBuffer(dr.sc.dyn, 0, 2);
        e.setBuffer(lay.mconv_base.buf, lay.mconv_base.off, 3);
        e.setValue(cfg.DfConvArgs{ .rows = total_rows, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
        e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(total_rows, 4), 1), mtl.Size.of(64, 4, 1));
        sync(e);
    }

    // 3. Concurrent final norm on each slot's mask rows 1..B-1 -> contiguous dr.sc.h[0..total_mask]
    for (0..n_slots) |s| {
        k.rmsNormPlain(
            e,
            .{ .buf = dr.sc.x, .off = (s * @as(usize, B) + 1) * H * 2 },
            dr.norm,
            .{ .buf = dr.sc.h, .off = s * @as(usize, B1) * H * 2 },
            .{ .D = H, .rows = B1, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps },
        );
    }
    sync(e);

    // 4. Batched target LM head + CandidateSelector hidden_projection concurrently.
    encodeLmHeadBatched(dr, k, exl3_gpu, e, .{ .buf = dr.sc.h }, target_lm_head, .{ .buf = dr.sc.logits }, total_mask);
    encodeDenseBatched(dr, k, e, .{ .buf = dr.sc.h }, dr.sel_proj, dr.q8_wp, dr.q8_sp, dr.sel_proj_q8, .{ .buf = dr.sc.sg_h }, false, .{ .K = H, .N = c.sel_rank, .rows = total_mask, .x_stride = H, .y_stride = c.sel_rank });
    sync(e);

    // 5. Batched Softcap + Top-16 pass 1 & pass 2 across all total_mask rows.
    exl3_dflash.encodeDraftTopkP1(&dr.pipes, e, dr.sc.logits, dr.sc.p1_v, dr.sc.p1_i, dr.logits_stride, c.vocab, total_mask, out_mult, softcap);
    sync(e);

    e.setPipeline(dr.pipes.topk_p2);
    e.setBuffer(dr.sc.p1_v, 0, 0);
    e.setBuffer(dr.sc.p1_i, 0, 1);
    e.setBuffer(dr.sc.uv, 0, 2);
    e.setBuffer(dr.sc.ui, 0, 3);
    e.setValue(cfg.DfTopkP2Args{ .rows = total_mask, .n = cfg.topk_chunks * cfg.topk_k, .k = cfg.topk_k }, 4);
    e.dispatchGroups(mtl.Size.of(total_mask, 1, 1), mtl.Size.of(256, 1, 1));
    sync(e);

    // 6. Concurrent per-slot CandidateSelector greedy walk + optional conditional tree edge probabilities.
    for (items, 0..) |it, s| {
        const uv_off = s * @as(usize, B1) * cfg.topk_k * 4;
        const sg_off = s * @as(usize, B1) * c.sel_rank * 2;
        const out_off = s * @as(usize, B1) * 4;
        const edge_off = s * @as(usize, B1) * cfg.topk_k * cfg.topk_k * 4;

        e.setPipeline(dr.pipes.walk);
        e.setBuffer(dr.sc.uv, uv_off, 0);
        e.setBuffer(dr.sc.ui, uv_off, 1);
        e.setBuffer(dr.sc.sg_h, sg_off, 2);
        e.setBuffer(dr.pred_cb.buf, dr.pred_cb.off, 3);
        e.setBuffer(dr.succ_cb.buf, dr.succ_cb.off, 4);
        e.setBuffer(dr.sc.out_drafts, out_off, 5);
        e.setValue(cfg.DfWalkArgs{ .slots = B1, .rank = c.sel_rank, .top = c.sel_top_k, .vocab = c.vocab, .anchor_tok = it.anchor_tok }, 6);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));

        if (need_edges) {
            e.setPipeline(dr.pipes.tree_edges);
            e.setBuffer(dr.sc.uv, uv_off, 0);
            e.setBuffer(dr.sc.ui, uv_off, 1);
            e.setBuffer(dr.sc.sg_h, sg_off, 2);
            e.setBuffer(dr.pred_cb.buf, dr.pred_cb.off, 3);
            e.setBuffer(dr.succ_cb.buf, dr.succ_cb.off, 4);
            e.setBuffer(dr.sc.edge_probs, edge_off, 5);
            e.setValue(cfg.DfTreeEdgesArgs{ .slots = B1, .rank = c.sel_rank, .top = c.sel_top_k, .vocab = c.vocab, .anchor_tok = it.anchor_tok }, 6);
            e.dispatchGroups(mtl.Size.of(c.sel_top_k, B1, 1), mtl.Size.of(256, 1, 1));
        }
    }
}
