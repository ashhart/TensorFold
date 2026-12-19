//! Muse Glimmer 1.5 DFlash-2 speculative drafter (BF16 zero-copy Metal 4).
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const kernels = @import("kernels.zig");
const cfg = @import("dflash2_config.zig");
const loader = @import("dflash2_load.zig");

const Ref = store.Ref;
pub const topk_chunks = cfg.topk_chunks;
pub const topk_k = cfg.topk_k;
pub const DConfig = cfg.DConfig;
pub const Q8SetupArgs = cfg.Q8SetupArgs;
pub const Q8Mat = cfg.Q8Mat;
pub const DLayer = cfg.DLayer;
pub const DfTapArgs = cfg.DfTapArgs;
pub const DfEmbedArgs = cfg.DfEmbedArgs;
pub const DfQkRopeArgs = cfg.DfQkRopeArgs;
pub const DfConvArgs = cfg.DfConvArgs;
pub const DfAttnArgs = cfg.DfAttnArgs;
pub const DfTopkP1Args = cfg.DfTopkP1Args;
pub const DfTopkP2Args = cfg.DfTopkP2Args;
pub const DfWalkArgs = cfg.DfWalkArgs;
pub const DfPipelines = cfg.DfPipelines;

pub const Drafter = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    c: DConfig,
    slots: u32,
    ring_size: u32,
    map: mtl.MappedFile,
    weight_buf: mtl.Buffer,
    pipes: DfPipelines,

    fc: Ref,
    fc_q8: Q8Mat = .{},
    hidden_norm: Ref,
    norm: Ref,
    sel_proj: Ref,
    sel_proj_q8: Q8Mat = .{},
    pred_cb: Ref,
    succ_cb: Ref,
    layers: []DLayer,

    // On-the-fly Q8_g64 tile-packed drafter weights & target lm_head copy (Metal 4 NAX).
    q8_wp: ?mtl.Buffer = null,
    q8_sp: ?mtl.Buffer = null,
    lmh_wp: ?mtl.Buffer = null,
    lmh_sp: ?mtl.Buffer = null,

    kc: []mtl.Buffer,
    vc: []mtl.Buffer,

    // Scratch buffers
    taps_buf: mtl.Buffer,
    ctx_raw: mtl.Buffer,
    ctx: mtl.Buffer,
    k_tmp: mtl.Buffer,
    v_tmp: mtl.Buffer,
    x: mtl.Buffer,
    h: mtl.Buffer,
    dyn: mtl.Buffer,
    c16: mtl.Buffer,
    q: mtl.Buffer,
    a_out: mtl.Buffer,
    part_o: mtl.Buffer,
    part_m: mtl.Buffer,
    part_l: mtl.Buffer,
    o: mtl.Buffer,
    mlp_gate: mtl.Buffer,
    mlp_up: mtl.Buffer,
    mlp_act: mtl.Buffer,
    logits: mtl.Buffer,
    p1_v: mtl.Buffer,
    p1_i: mtl.Buffer,
    uv: mtl.Buffer,
    ui: mtl.Buffer,
    sg_h: mtl.Buffer,
    out_drafts: mtl.Buffer,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        lib: mtl.Library,
        target_cfg: config.Config,
        target_lm_head: Ref,
        dir: []const u8,
        slots: u32,
        max_rows: u32,
        ring_size: u32,
    ) !*Drafter {
        const dr = try gpa.create(Drafter);
        errdefer gpa.destroy(dr);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const c = try DConfig.loadFromDir(aa, io, dir);
        if (c.hidden != target_cfg.hidden or c.vocab != target_cfg.vocab) return error.DrafterTargetMismatch;
        for (c.taps[0..c.ntaps]) |t| if (t >= target_cfg.layers) return error.DrafterTapOutOfRange;

        var loaded = try loader.loadWeights(gpa, aa, device, c, dir);
        errdefer loaded.deinit(gpa);

        var pipes = try DfPipelines.init(device, lib);
        errdefer pipes.deinit();

        var packed_q8 = try loader.packQ8(device, queue, &pipes, c, &loaded, target_lm_head);
        errdefer packed_q8.deinit();

        const map = loaded.map;
        const weight_buf = loaded.weight_buf;
        const fc = loaded.fc;
        const hidden_norm = loaded.hidden_norm;
        const norm = loaded.norm;
        const sel_proj = loaded.sel_proj;
        const pred_cb = loaded.pred_cb;
        const succ_cb = loaded.succ_cb;
        const layers = loaded.layers;
        const fc_q8 = packed_q8.fc_q8;
        const sel_proj_q8 = packed_q8.sel_proj_q8;
        const q8_wp = packed_q8.q8_wp;
        const q8_sp = packed_q8.q8_sp;
        const lmh_wp = packed_q8.lmh_wp;
        const lmh_sp = packed_q8.lmh_sp;
        const KV = c.kvDim();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const kv_row: usize = @as(usize, KV) * 2;
        const kc = try gpa.alloc(mtl.Buffer, c.layers);
        errdefer gpa.free(kc);
        const vc = try gpa.alloc(mtl.Buffer, c.layers);
        errdefer gpa.free(vc);
        var built: usize = 0;
        errdefer for (0..built) |i| {
            kc[i].deinit();
            vc[i].deinit();
        };
        const cache_bytes = @as(usize, slots) * ring_size * kv_row;
        while (built < c.layers) : (built += 1) {
            kc[built] = try device.buffer(cache_bytes, opts);
            errdefer kc[built].deinit();
            vc[built] = try device.buffer(cache_bytes, opts);
        }

        var sc = try loader.DfScratch.init(device, c, max_rows);
        errdefer sc.deinit();

        dr.* = .{
            .a = gpa,
            .arena = arena,
            .c = c,
            .slots = slots,
            .ring_size = ring_size,
            .map = map,
            .weight_buf = weight_buf,
            .pipes = pipes,
            .fc = fc,
            .fc_q8 = fc_q8,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .sel_proj = sel_proj,
            .sel_proj_q8 = sel_proj_q8,
            .pred_cb = pred_cb,
            .succ_cb = succ_cb,
            .layers = layers,
            .q8_wp = q8_wp,
            .q8_sp = q8_sp,
            .lmh_wp = lmh_wp,
            .lmh_sp = lmh_sp,
            .kc = kc,
            .vc = vc,
            .taps_buf = sc.taps_buf,
            .ctx_raw = sc.ctx_raw,
            .ctx = sc.ctx,
            .k_tmp = sc.k_tmp,
            .v_tmp = sc.v_tmp,
            .x = sc.x,
            .h = sc.h,
            .dyn = sc.dyn,
            .c16 = sc.c16,
            .q = sc.q,
            .a_out = sc.a_out,
            .part_o = sc.part_o,
            .part_m = sc.part_m,
            .part_l = sc.part_l,
            .o = sc.o,
            .mlp_gate = sc.mlp_gate,
            .mlp_up = sc.mlp_up,
            .mlp_act = sc.mlp_act,
            .logits = sc.logits,
            .p1_v = sc.p1_v,
            .p1_i = sc.p1_i,
            .uv = sc.uv,
            .ui = sc.ui,
            .sg_h = sc.sg_h,
            .out_drafts = sc.out_drafts,
        };
        return dr;
    }

    pub fn buffers(dr: *const Drafter, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.append(a, dr.weight_buf);
        if (dr.q8_wp) |b| try out.append(a, b);
        if (dr.q8_sp) |b| try out.append(a, b);
        if (dr.lmh_wp) |b| try out.append(a, b);
        if (dr.lmh_sp) |b| try out.append(a, b);
        try out.appendSlice(a, dr.kc);
        try out.appendSlice(a, dr.vc);
        try out.appendSlice(a, &.{
            dr.taps_buf, dr.ctx_raw,    dr.ctx,      dr.k_tmp,  dr.v_tmp,
            dr.x,        dr.h,          dr.dyn,      dr.c16,    dr.q,
            dr.a_out,    dr.part_o,     dr.part_m,   dr.part_l, dr.o,
            dr.mlp_gate, dr.mlp_up,     dr.mlp_act,
            dr.logits,   dr.p1_v,       dr.p1_i,     dr.uv,     dr.ui,
            dr.sg_h,     dr.out_drafts,
        });
    }

    pub fn deinit(dr: *Drafter) void {
        var sc = loader.DfScratch{
            .taps_buf = dr.taps_buf,
            .ctx_raw = dr.ctx_raw,
            .ctx = dr.ctx,
            .k_tmp = dr.k_tmp,
            .v_tmp = dr.v_tmp,
            .x = dr.x,
            .h = dr.h,
            .dyn = dr.dyn,
            .c16 = dr.c16,
            .q = dr.q,
            .a_out = dr.a_out,
            .part_o = dr.part_o,
            .part_m = dr.part_m,
            .part_l = dr.part_l,
            .o = dr.o,
            .mlp_gate = dr.mlp_gate,
            .mlp_up = dr.mlp_up,
            .mlp_act = dr.mlp_act,
            .logits = dr.logits,
            .p1_v = dr.p1_v,
            .p1_i = dr.p1_i,
            .uv = dr.uv,
            .ui = dr.ui,
            .sg_h = dr.sg_h,
            .out_drafts = dr.out_drafts,
        };
        sc.deinit();
        for (dr.kc) |b| b.deinit();
        for (dr.vc) |b| b.deinit();
        dr.a.free(dr.kc);
        dr.a.free(dr.vc);
        if (dr.lmh_sp) |b| b.deinit();
        if (dr.lmh_wp) |b| b.deinit();
        if (dr.q8_sp) |b| b.deinit();
        if (dr.q8_wp) |b| b.deinit();
        dr.pipes.deinit();
        dr.a.free(dr.layers);
        dr.weight_buf.deinit();
        dr.map.deinit();
        dr.arena.deinit();
        dr.a.destroy(dr);
    }

    inline fn sync(e: mtl.ComputeEncoder) void {
        if (e.dispatchType() == .concurrent) e.barrier();
    }

    fn ceilDiv(a: u32, b: u32) u32 {
        return (a + b - 1) / b;
    }

    pub fn encodeTap(dr: *const Drafter, e: mtl.ComputeEncoder, h_ref: Ref, rows: u32, tap_idx: u32) void {
        const H4 = dr.c.hidden >> 2;
        e.setPipeline(dr.pipes.tap);
        e.setBuffer(h_ref.buf, h_ref.off, 0);
        e.setBuffer(dr.taps_buf, 0, 1);
        e.setValue(DfTapArgs{ .rows = rows, .hidden = dr.c.hidden, .ntaps = dr.c.ntaps, .tap_idx = tap_idx }, 2);
        e.dispatchGroups(mtl.Size.of(ceilDiv(H4, 64), ceilDiv(rows, 4), 1), mtl.Size.of(64, 4, 1));
    }

    fn q8Dense(
        dr: *const Drafter,
        k: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        bf16_w: Ref,
        wp_buf: ?mtl.Buffer,
        sp_buf: ?mtl.Buffer,
        q8m: Q8Mat,
        y: Ref,
        f32_out: bool,
        a: kernels.DenseArgs,
    ) void {
        if (a.rows <= 16) {
            if (wp_buf) |wp| if (sp_buf) |sp| {
                if (if (f32_out) dr.pipes.q8_nax_f32 else dr.pipes.q8_nax_bf16) |p| {
                    e.setPipeline(p);
                    e.setBuffer(x.buf, x.off, 0);
                    e.setBuffer(wp, q8m.wp_off, 1);
                    e.setBuffer(sp, q8m.sp_off, 2);
                    e.setBuffer(y.buf, y.off, 3);
                    e.setValue(a, 4);
                    e.dispatchGroups(mtl.Size.of(a.N / 16, ceilDiv(a.rows, 16), 1), mtl.Size.of(256, 1, 1));
                    return;
                }
            };
        }
        k.dense(e, x, bf16_w, y, f32_out, a);
    }

    fn q4LmHead(
        dr: *const Drafter,
        k: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        bf16_w: Ref,
        y: Ref,
        a: kernels.DenseArgs,
    ) void {
        if (dr.lmh_wp) |wp| if (dr.lmh_sp) |sp| {
            if (dr.pipes.q4_nax_f32) |p| {
                e.setPipeline(p);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(wp, 0, 1);
                e.setBuffer(sp, 0, 2);
                e.setBuffer(y.buf, y.off, 3);
                e.setValue(a, 4);
                e.dispatchGroups(mtl.Size.of(a.N / 16, ceilDiv(a.rows, 16), 1), mtl.Size.of(256, 1, 1));
                return;
            }
        };
        k.dense(e, x, bf16_w, y, true, a);
    }

    fn q8GateUpSwiglu(
        dr: *const Drafter,
        k: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        lay: *const DLayer,
        act: Ref,
        a: kernels.DenseArgs,
    ) void {
        if (dr.q8_wp) |wp| if (dr.q8_sp) |sp| {
            if (dr.pipes.q8_nax_gu_swiglu) |p| {
                e.setPipeline(p);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(wp, lay.mlp_gate_q8.wp_off, 1);
                e.setBuffer(sp, lay.mlp_gate_q8.sp_off, 2);
                e.setBuffer(wp, lay.mlp_up_q8.wp_off, 3);
                e.setBuffer(sp, lay.mlp_up_q8.sp_off, 4);
                e.setBuffer(act.buf, act.off, 5);
                e.setValue(a, 6);
                e.dispatchGroups(mtl.Size.of(a.N / 16, ceilDiv(a.rows, 16), 1), mtl.Size.of(256, 1, 1));
                return;
            }
        };
        k.gateUpSwiglu(e, x, lay.mlp_gate, lay.mlp_up, act, .{ .buf = dr.mlp_gate }, .{ .buf = dr.mlp_up }, a);
    }

    /// Stage 1 of DFlash-2 context update: project tapped target residuals -> dr.ctx_raw (overlaps with target lm_head).
    pub fn encodeContextFc(dr: *const Drafter, k: *const kernels.Kernels, e: mtl.ComputeEncoder, rows: u32) void {
        const c = dr.c;
        const H = c.hidden;
        dr.q8Dense(k, e, .{ .buf = dr.taps_buf }, dr.fc, dr.q8_wp, dr.q8_sp, dr.fc_q8, .{ .buf = dr.ctx_raw }, false, .{
            .K = c.ntaps * H,
            .N = H,
            .rows = rows,
            .x_stride = c.ntaps * H,
            .y_stride = H,
        });
    }

    /// Stage 2 of DFlash-2 context update: hidden_norm -> concurrent 5-layer K/V projections -> concurrent QK-norm+RoPE+KV store.
    pub fn encodeContextKv(dr: *const Drafter, k: *const kernels.Kernels, e: mtl.ComputeEncoder, mrows: Ref, rows: u32) void {
        const c = dr.c;
        const H = c.hidden;
        const KV = c.kvDim();
        const ring_mask = dr.ring_size - 1;
        const layer_kv_bytes: usize = @as(usize, rows) * KV * 2;

        k.rmsNormPlain(e, .{ .buf = dr.ctx_raw }, dr.hidden_norm, .{ .buf = dr.ctx }, .{
            .D = H,
            .rows = rows,
            .x_stride = H,
            .y_stride = H,
            .eps = c.rms_norm_eps,
        });
        sync(e);

        // Launch all 10 K/V projections concurrently into per-layer slices of k_tmp/v_tmp.
        for (dr.layers, 0..) |*lay, li| {
            const off = li * layer_kv_bytes;
            dr.q8Dense(k, e, .{ .buf = dr.ctx }, lay.k_proj, dr.q8_wp, dr.q8_sp, lay.k_q8, .{ .buf = dr.k_tmp, .off = off }, false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
            dr.q8Dense(k, e, .{ .buf = dr.ctx }, lay.v_proj, dr.q8_wp, dr.q8_sp, lay.v_q8, .{ .buf = dr.v_tmp, .off = off }, false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
        }
        sync(e);

        // Launch all 5 layers' QK-norm + RoPE + KV cache store concurrently.
        for (dr.layers, 0..) |*lay, li| {
            const off = li * layer_kv_bytes;
            e.setPipeline(dr.pipes.qk_norm_rope_kv);
            e.setBuffer(dr.q, 0, 0);
            e.setBuffer(dr.k_tmp, off, 1);
            e.setBuffer(dr.v_tmp, off, 2);
            e.setBuffer(lay.q_norm.buf, lay.q_norm.off, 3);
            e.setBuffer(lay.k_norm.buf, lay.k_norm.off, 4);
            e.setBuffer(dr.kc[li], 0, 5);
            e.setBuffer(dr.vc[li], 0, 6);
            e.setBuffer(mrows.buf, mrows.off, 7);
            e.setValue(DfQkRopeArgs{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .slot = 0,
                .pos0 = 0,
                .mode = 0,
                .eps = c.rms_norm_eps,
                .theta = c.rope_theta,
            }, 8);
            e.dispatchGroups(mtl.Size.of(c.n_kv, rows, 1), mtl.Size.of(64, 1, 1));
        }
    }

    /// Project tapped target residuals -> hidden_norm -> 5 layers' context K/V into ring cache.
    pub fn encodeContextUpdate(dr: *const Drafter, k: *const kernels.Kernels, e: mtl.ComputeEncoder, mrows: Ref, rows: u32) void {
        dr.encodeContextFc(k, e, rows);
        sync(e);
        dr.encodeContextKv(k, e, mrows, rows);
        sync(e);
    }

    /// Run one 16-row DFlash-2 draft block (anchor at pos0, 15 mask slots) -> 15 drafts in dr.out_drafts.
    pub fn encodeDraft(
        dr: *const Drafter,
        k: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        target_embed: Ref,
        target_lm_head: Ref,
        out_mult: f32,
        softcap: f32,
        slot: u32,
        anchor_tok: u32,
        pos0: u32,
    ) void {
        const c = dr.c;
        const B = c.block_size;
        const B1 = B - 1;
        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const DYN = c.convDynDim();
        const ring_mask = dr.ring_size - 1;
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        // 1. Raw block embed (row 0 = anchor_tok, rows 1..B-1 = mask_token_id) -> dr.x
        {
            const H4 = H >> 2;
            e.setPipeline(dr.pipes.block_embed);
            e.setBuffer(target_embed.buf, target_embed.off, 0);
            e.setBuffer(dr.x, 0, 1);
            e.setValue(DfEmbedArgs{ .hidden = H, .block = B, .anchor_tok = anchor_tok, .mask_tok = c.mask_token_id }, 2);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H4, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);
        }

        // 2. Five DFlash-2 layers
        for (dr.layers, 0..) |*lay, li| {
            // Attention pre-norm -> dr.h
            k.rmsNormPlain(e, .{ .buf = dr.x }, lay.in_norm, .{ .buf = dr.h }, .{ .D = H, .rows = B, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps });
            sync(e);

            // Attention dynamic conv prep: dr.h -> dr.dyn, dr.c16
            dr.q8Dense(k, e, .{ .buf = dr.h }, lay.aconv_proj, dr.q8_wp, dr.q8_sp, lay.aconv_q8, .{ .buf = dr.dyn }, false, .{ .K = H, .N = DYN, .rows = B, .x_stride = H, .y_stride = DYN });
            sync(e);
            e.setPipeline(dr.pipes.conv_prep);
            e.setBuffer(dr.h, 0, 0);
            e.setBuffer(dr.dyn, 0, 1);
            e.setBuffer(lay.aconv_base.buf, lay.aconv_base.off, 2);
            e.setBuffer(dr.c16, 0, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);

            // Q, K, V concurrently from dr.c16
            dr.q8Dense(k, e, .{ .buf = dr.c16 }, lay.q_proj, dr.q8_wp, dr.q8_sp, lay.q_q8, .{ .buf = dr.q }, false, .{ .K = H, .N = Q, .rows = B, .x_stride = H, .y_stride = Q });
            dr.q8Dense(k, e, .{ .buf = dr.c16 }, lay.k_proj, dr.q8_wp, dr.q8_sp, lay.k_q8, .{ .buf = dr.k_tmp }, false, .{ .K = H, .N = KV, .rows = B, .x_stride = H, .y_stride = KV });
            dr.q8Dense(k, e, .{ .buf = dr.c16 }, lay.v_proj, dr.q8_wp, dr.q8_sp, lay.v_q8, .{ .buf = dr.v_tmp }, false, .{ .K = H, .N = KV, .rows = B, .x_stride = H, .y_stride = KV });
            sync(e);

            // QK-norm + RoPE + draft K/V store at pos0..pos0+B-1
            e.setPipeline(dr.pipes.qk_norm_rope_kv);
            e.setBuffer(dr.q, 0, 0);
            e.setBuffer(dr.k_tmp, 0, 1);
            e.setBuffer(dr.v_tmp, 0, 2);
            e.setBuffer(lay.q_norm.buf, lay.q_norm.off, 3);
            e.setBuffer(lay.k_norm.buf, lay.k_norm.off, 4);
            e.setBuffer(dr.kc[li], 0, 5);
            e.setBuffer(dr.vc[li], 0, 6);
            e.setBuffer(dr.out_drafts, 0, 7); // unused in mode=1
            e.setValue(DfQkRopeArgs{
                .rows = B,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .slot = slot,
                .pos0 = pos0,
                .mode = 1,
                .eps = c.rms_norm_eps,
                .theta = c.rope_theta,
            }, 8);
            e.dispatchGroups(mtl.Size.of(c.n_heads + c.n_kv, B, 1), mtl.Size.of(64, 1, 1));
            sync(e);

            // Non-causal sliding-window GQA attention:
            // Split-K=8 NAX for ctx > 128 (256 TGs, 8x shorter loop), splits=1 NAX for short ctx.
            const lo_min: u32 = if (pos0 + 1 > c.sliding_window) (pos0 + 1 - c.sliding_window) else 0;
            const span: u32 = (pos0 + B) - lo_min;
            const df_splits: u32 = if (span > 128 and dr.pipes.attn_reduce != null) 8 else 1;
            const attn_args = DfAttnArgs{
                .rows = B,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .slot = slot,
                .pos0 = pos0,
                .window = c.sliding_window,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .splits = df_splits,
                .sm_scale = sm_scale,
            };
            if (B == 16 and c.head_dim == 128 and dr.pipes.attn_nax != null) {
                e.setPipeline(dr.pipes.attn_nax.?);
                e.setBuffer(dr.q, 0, 0);
                e.setBuffer(dr.kc[li], 0, 1);
                e.setBuffer(dr.vc[li], 0, 2);
                e.setBuffer(dr.a_out, 0, 3);
                e.setBuffer(dr.part_o, 0, 4);
                e.setBuffer(dr.part_m, 0, 5);
                e.setBuffer(dr.part_l, 0, 6);
                e.setValue(attn_args, 7);
                e.dispatchGroups(mtl.Size.of(c.n_heads, df_splits, 1), mtl.Size.of(128, 1, 1));
                if (df_splits > 1) {
                    sync(e);
                    e.setPipeline(dr.pipes.attn_reduce.?);
                    e.setBuffer(dr.part_o, 0, 0);
                    e.setBuffer(dr.part_m, 0, 1);
                    e.setBuffer(dr.part_l, 0, 2);
                    e.setBuffer(dr.a_out, 0, 3);
                    e.setValue(attn_args, 4);
                    e.dispatchGroups(mtl.Size.of(c.n_heads / 4, B, 1), mtl.Size.of(128, 1, 1));
                }
            } else {
                e.setPipeline(dr.pipes.attn);
                e.setBuffer(dr.q, 0, 0);
                e.setBuffer(dr.kc[li], 0, 1);
                e.setBuffer(dr.vc[li], 0, 2);
                e.setBuffer(dr.a_out, 0, 3);
                e.setValue(attn_args, 4);
                e.dispatchGroups(mtl.Size.of(c.n_heads, B, 1), mtl.Size.of(128, 1, 1));
            }
            sync(e);

            // O projection -> dr.o, then conv finish + residual add into dr.x
            dr.q8Dense(k, e, .{ .buf = dr.a_out }, lay.o_proj, dr.q8_wp, dr.q8_sp, lay.o_q8, .{ .buf = dr.o }, false, .{ .K = Q, .N = H, .rows = B, .x_stride = Q, .y_stride = H });
            sync(e);
            e.setPipeline(dr.pipes.conv_finish_add);
            e.setBuffer(dr.x, 0, 0);
            e.setBuffer(dr.o, 0, 1);
            e.setBuffer(dr.dyn, 0, 2);
            e.setBuffer(lay.aconv_base.buf, lay.aconv_base.off, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);

            // MLP pre-norm -> dr.h
            k.rmsNormPlain(e, .{ .buf = dr.x }, lay.post_norm, .{ .buf = dr.h }, .{ .D = H, .rows = B, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps });
            sync(e);

            // MLP dynamic conv prep: dr.h -> dr.dyn, dr.c16
            dr.q8Dense(k, e, .{ .buf = dr.h }, lay.mconv_proj, dr.q8_wp, dr.q8_sp, lay.mconv_q8, .{ .buf = dr.dyn }, false, .{ .K = H, .N = DYN, .rows = B, .x_stride = H, .y_stride = DYN });
            sync(e);
            e.setPipeline(dr.pipes.conv_prep);
            e.setBuffer(dr.h, 0, 0);
            e.setBuffer(dr.dyn, 0, 1);
            e.setBuffer(lay.mconv_base.buf, lay.mconv_base.off, 2);
            e.setBuffer(dr.c16, 0, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);

            // Fused Q8_g64 MLP gate + up + SwiGLU -> dr.mlp_act
            dr.q8GateUpSwiglu(k, e, .{ .buf = dr.c16 }, lay, .{ .buf = dr.mlp_act }, .{ .K = H, .N = I, .rows = B, .x_stride = H, .y_stride = I });
            sync(e);

            // MLP down -> dr.o, then conv finish + residual add into dr.x
            dr.q8Dense(k, e, .{ .buf = dr.mlp_act }, lay.mlp_down, dr.q8_wp, dr.q8_sp, lay.mlp_down_q8, .{ .buf = dr.o }, false, .{ .K = I, .N = H, .rows = B, .x_stride = I, .y_stride = H });
            sync(e);
            e.setPipeline(dr.pipes.conv_finish_add);
            e.setBuffer(dr.x, 0, 0);
            e.setBuffer(dr.o, 0, 1);
            e.setBuffer(dr.dyn, 0, 2);
            e.setBuffer(lay.mconv_base.buf, lay.mconv_base.off, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);
        }

        // 3. Final norm on mask rows 1..B-1 -> dr.h[0..B1]
        k.rmsNormPlain(e, .{ .buf = dr.x, .off = @as(usize, H) * 2 }, dr.norm, .{ .buf = dr.h }, .{
            .D = H,
            .rows = B1,
            .x_stride = H,
            .y_stride = H,
            .eps = c.rms_norm_eps,
        });
        sync(e);

        // 4. Shared target LM head (Q4_g64 ks8 copy: 0.75 GB, 0 acceptance loss) + CandidateSelector hidden_projection concurrently
        dr.q4LmHead(k, e, .{ .buf = dr.h }, target_lm_head, .{ .buf = dr.logits }, .{ .K = H, .N = c.vocab, .rows = B1, .x_stride = H, .y_stride = c.vocab });
        dr.q8Dense(k, e, .{ .buf = dr.h }, dr.sel_proj, dr.q8_wp, dr.q8_sp, dr.sel_proj_q8, .{ .buf = dr.sg_h }, false, .{ .K = H, .N = c.sel_rank, .rows = B1, .x_stride = H, .y_stride = c.sel_rank });
        sync(e);

        // 5. Softcap + Top-16 pass 1 & pass 2
        e.setPipeline(dr.pipes.softcap_topk_p1);
        e.setBuffer(dr.logits, 0, 0);
        e.setBuffer(dr.p1_v, 0, 1);
        e.setBuffer(dr.p1_i, 0, 2);
        e.setValue(DfTopkP1Args{ .vocab = c.vocab, .rows = B1, .chunks = topk_chunks, .out_mult = out_mult, .softcap = softcap }, 3);
        e.dispatchGroups(mtl.Size.of(topk_chunks, B1, 1), mtl.Size.of(256, 1, 1));
        sync(e);

        e.setPipeline(dr.pipes.topk_p2);
        e.setBuffer(dr.p1_v, 0, 0);
        e.setBuffer(dr.p1_i, 0, 1);
        e.setBuffer(dr.uv, 0, 2);
        e.setBuffer(dr.ui, 0, 3);
        e.setValue(DfTopkP2Args{ .rows = B1, .n = topk_chunks * topk_k, .k = topk_k }, 4);
        e.dispatchGroups(mtl.Size.of(B1, 1, 1), mtl.Size.of(256, 1, 1));
        sync(e);

        // 6. CandidateSelector greedy walk -> dr.out_drafts[0..B1]
        e.setPipeline(dr.pipes.walk);
        e.setBuffer(dr.uv, 0, 0);
        e.setBuffer(dr.ui, 0, 1);
        e.setBuffer(dr.sg_h, 0, 2);
        e.setBuffer(dr.pred_cb.buf, dr.pred_cb.off, 3);
        e.setBuffer(dr.succ_cb.buf, dr.succ_cb.off, 4);
        e.setBuffer(dr.out_drafts, 0, 5);
        e.setValue(DfWalkArgs{ .slots = B1, .rank = c.sel_rank, .top = c.sel_top_k, .vocab = c.vocab, .anchor_tok = anchor_tok }, 6);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }
};
