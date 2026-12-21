//! Native CUDA DFlash-2 speculative drafter for Muse-Glimmer-1.5-30B (fractional_q4 & BF16, CUDA-Graph safe).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kern = @import("cuda_kernels.zig");
const q4k = @import("cuda_q4_kernels.zig");
const df2k = @import("cuda_df2_kernels.zig");
const tree_mod = @import("cuda_tree.zig");
const linear = @import("cuda_linear.zig");
const q4_mod = @import("cuda_q4.zig");
const wts_mod = @import("cuda_weights.zig");

const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;
const Q4Mat = q4_mod.Q4Mat;

pub const default_ring_size: u32 = 4096;

pub const DConfig = @import("cuda_df2_config.zig").DConfig;

const MatRef = union(enum) {
    bf16: u64,
    q4: Q4Mat,
};

const DLayer = struct {
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    q_proj: MatRef,
    k_proj: MatRef,
    v_proj: MatRef,
    o_proj: MatRef,
    mlp_gate: MatRef,
    mlp_up: MatRef,
    mlp_down: MatRef,
    aconv_proj: u64,
    aconv_base: u64,
    mconv_proj: u64,
    mconv_base: u64,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    base_ops: *const kern.Ops,
    q4_ops: *const q4k.Q4Ops,
    df_ops: df2k.Df2Ops,
    lin: *linear.LinearRunner,
    c: DConfig,
    slots: u32,
    ring_size: u32,
    max_ctx_rows: u32,
    out_mult: f32,
    softcap: f32,

    fc: MatRef,
    hidden_norm: u64,
    norm: u64,
    sel_proj: u64,
    pred_cb: u64,
    succ_cb: u64,
    layers: []DLayer,

    kc: []u64,
    vc: []u64,

    // Scratch buffers (all fixed-address for CUDA Graph capture).
    taps_buf: u64,
    ctx_raw: u64,
    ctx: u64,
    x: u64,
    h: u64,
    dyn: u64,
    c16: u64,
    q: u64,
    k_tmp: u64,
    v_tmp: u64,
    attn_out: u64,
    o: u64,
    mlp_gate: u64,
    mlp_up: u64,
    mlp_act: u64,
    logits: u64,
    sg_h: u64,
    p1_v: u64,
    p1_i: u64,
    uv: u64,
    ui: u64,
    anchor_dev: u64,
    pos0_dev: u64,
    out_drafts: u64,
    out_parents: u64,
    tree_params_dev: u64,
    splitk_buf: u64,

    buffers: std.ArrayList(DeviceBuffer) = .empty,
    device_bytes: u64 = 0,

    // Per-slot captured draft graph (replays full 5-layer draft + topk + walk + prep_verify).
    draft_graph: ?cuda.graph.Exec = null,
    draft_graph_slot: u32 = std.math.maxInt(u32),
    draft_graph_verify_ids: u64 = 0,
    draft_graph_verify_pos: u64 = 0,
    draft_graph_tree: bool = false,
    host_anchor: [1]u32 = .{0},
    host_tree_params: [1]tree_mod.TreeParams = .{.{}},
    host_pos0: [1]i64 = .{0},
    ctx_graphs: [16]?cuda.graph.Exec = @splat(null),
    ctx_graph_slot: [16]u32 = @splat(std.math.maxInt(u32)),
    ctx_graph_pos: [16]u64 = @splat(0),

    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        s: cuda.Stream,
        base_ops: *const kern.Ops,
        q4_ops: *const q4k.Q4Ops,
        lin: *linear.LinearRunner,
        target_cfg: *const Config,
        dir: []const u8,
        slots: u32,
        max_ctx_rows: u32,
    ) !*Drafter {
        const c = try DConfig.loadFromDir(gpa, io, dir);
        if (c.hidden != target_cfg.hidden or c.vocab != target_cfg.vocab) return error.DrafterTargetMismatch;
        for (c.taps[0..c.ntaps]) |t| if (t >= target_cfg.layers) return error.DrafterTapOutOfRange;

        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();

        var df_ops = try df2k.Df2Ops.load(d);
        errdefer df_ops.unload();

        const dr = try gpa.create(Drafter);
        errdefer gpa.destroy(dr);
        dr.* = .{
            .gpa = gpa,
            .d = d,
            .base_ops = base_ops,
            .q4_ops = q4_ops,
            .df_ops = df_ops,
            .lin = lin,
            .c = c,
            .slots = slots,
            .ring_size = default_ring_size,
            .max_ctx_rows = max_ctx_rows,
            // Meta INT4 assistant packed_quant_config.json: output_multiplier=1.0, no final logit softcapping.
            .out_mult = if (c.quant == .fractional_q4) 1.0 else @floatCast(target_cfg.output_multiplier),
            .softcap = if (c.quant == .fractional_q4) 0.0 else @floatCast(target_cfg.final_logit_softcapping),
            .fc = undefined,
            .hidden_norm = 0,
            .norm = 0,
            .sel_proj = 0,
            .pred_cb = 0,
            .succ_cb = 0,
            .layers = &.{},
            .kc = &.{},
            .vc = &.{},
            .taps_buf = 0,
            .ctx_raw = 0,
            .ctx = 0,
            .x = 0,
            .h = 0,
            .dyn = 0,
            .c16 = 0,
            .q = 0,
            .k_tmp = 0,
            .v_tmp = 0,
            .attn_out = 0,
            .o = 0,
            .mlp_gate = 0,
            .mlp_up = 0,
            .mlp_act = 0,
            .logits = 0,
            .sg_h = 0,
            .p1_v = 0,
            .p1_i = 0,
            .uv = 0,
            .ui = 0,
            .anchor_dev = 0,
            .pos0_dev = 0,
            .out_drafts = 0,
            .out_parents = 0,
            .tree_params_dev = 0,
            .splitk_buf = 0,
        };
        errdefer dr.deinit();

        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const V = c.vocab;
        const DYN = c.convDynDim();
        const R = c.sel_rank;
        const max_k = @max(@max(c.ntaps * H, I), Q);

        var stage_opt: ?q4_mod.RepackStage = if (c.quant == .fractional_q4)
            try q4_mod.RepackStage.init(d, s, q4_ops, 4096, max_k)
        else
            null;
        defer if (stage_opt) |*st| st.deinit();

        dr.fc = try dr.loadMat(&ck, &stage_opt, "fc", H, c.ntaps * H);
        dr.hidden_norm = try dr.uploadBf16(&ck, "hidden_norm.weight", &.{H});
        dr.norm = try dr.uploadBf16(&ck, "norm.weight", &.{H});
        dr.sel_proj = try dr.uploadBf16(&ck, "candidate_selector.hidden_projection.weight", &.{ R, H });
        dr.pred_cb = try dr.uploadBf16(&ck, "candidate_selector.predecessor_codebook", &.{ V, R });
        dr.succ_cb = try dr.uploadBf16(&ck, "candidate_selector.successor_codebook", &.{ V, R });

        dr.layers = try gpa.alloc(DLayer, c.layers);
        var nb: [160]u8 = undefined;
        for (dr.layers, 0..) |*ly, li| {
            ly.* = .{
                .in_norm = try dr.uploadBf16(&ck, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li}), &.{H}),
                .post_norm = try dr.uploadBf16(&ck, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}), &.{H}),
                .q_norm = try dr.uploadBf16(&ck, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}), &.{c.head_dim}),
                .k_norm = try dr.uploadBf16(&ck, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}), &.{c.head_dim}),
                .q_proj = try dr.loadMat(&ck, &stage_opt, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj", .{li}), Q, H),
                .k_proj = try dr.loadMat(&ck, &stage_opt, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj", .{li}), KV, H),
                .v_proj = try dr.loadMat(&ck, &stage_opt, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj", .{li}), KV, H),
                .o_proj = try dr.loadMat(&ck, &stage_opt, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj", .{li}), H, Q),
                .mlp_gate = try dr.loadMat(&ck, &stage_opt, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj", .{li}), I, H),
                .mlp_up = try dr.loadMat(&ck, &stage_opt, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj", .{li}), I, H),
                .mlp_down = try dr.loadMat(&ck, &stage_opt, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj", .{li}), H, I),
                .aconv_proj = try dr.uploadBf16(&ck, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), &.{ DYN, H }),
                .aconv_base = try dr.uploadBf16(&ck, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{li}), &.{ 2, c.conv_k, H }),
                .mconv_proj = try dr.uploadBf16(&ck, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), &.{ DYN, H }),
                .mconv_base = try dr.uploadBf16(&ck, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}), &.{ 2, c.conv_k, H }),
            };
        }

        // Per-layer ring KV caches (BF16).
        dr.kc = try gpa.alloc(u64, c.layers);
        dr.vc = try gpa.alloc(u64, c.layers);
        const kv_bytes: usize = @as(usize, slots) * @as(usize, dr.ring_size) * @as(usize, KV) * 2;
        for (0..c.layers) |li| {
            dr.kc[li] = try dr.allocZero(s, kv_bytes);
            dr.vc[li] = try dr.allocZero(s, kv_bytes);
        }

        // Fixed-address scratch buffers.
        const B: usize = c.block_size;
        const B1: usize = B - 1;
        const CR: usize = @max(max_ctx_rows, c.block_size);
        dr.taps_buf = try dr.allocBuf(CR * @as(usize, c.ntaps) * H * 2);
        dr.ctx_raw = try dr.allocBuf(CR * H * 2);
        dr.ctx = try dr.allocBuf(CR * H * 2);
        dr.x = try dr.allocBuf(B * H * 2);
        dr.h = try dr.allocBuf(B * H * 2);
        dr.dyn = try dr.allocBuf(B * DYN * 2);
        dr.c16 = try dr.allocBuf(B * H * 2);
        dr.q = try dr.allocBuf(B * Q * 2);
        dr.k_tmp = try dr.allocBuf(CR * KV * 2);
        dr.v_tmp = try dr.allocBuf(CR * KV * 2);
        dr.attn_out = try dr.allocBuf(B * Q * 2);
        dr.o = try dr.allocBuf(B * H * 2);
        dr.mlp_gate = try dr.allocBuf(B * I * 2);
        dr.mlp_up = try dr.allocBuf(B * I * 2);
        dr.mlp_act = try dr.allocBuf(B * I * 2);
        dr.logits = try dr.allocBuf(B1 * V * 4);
        dr.sg_h = try dr.allocBuf(B1 * R * 2);
        dr.p1_v = try dr.allocBuf(B1 * df2k.topk_chunks * df2k.topk_k * 4);
        dr.p1_i = try dr.allocBuf(B1 * df2k.topk_chunks * df2k.topk_k * 4);
        dr.uv = try dr.allocBuf(B1 * df2k.topk_k * 4);
        dr.ui = try dr.allocBuf(B1 * df2k.topk_k * 4);
        dr.anchor_dev = try dr.allocZero(s, 256);
        dr.pos0_dev = try dr.allocZero(s, 256);
        dr.out_drafts = try dr.allocZero(s, 256);
        dr.out_parents = try dr.allocZero(s, 256);
        dr.tree_params_dev = try dr.allocZero(s, 256);
        dr.splitk_buf = try dr.allocBuf(8 * 32 * @max(H, Q + 2 * KV) * 4);
        try s.synchronize();
        return dr;
    }

    pub fn deinit(dr: *Drafter) void {
        if (dr.draft_graph) |*g| g.deinit();
        for (&dr.ctx_graphs) |*cg| if (cg.*) |*g| g.deinit();
        for (dr.buffers.items) |*b| b.free();
        dr.buffers.deinit(dr.gpa);
        if (dr.vc.len > 0) dr.gpa.free(dr.vc);
        if (dr.kc.len > 0) dr.gpa.free(dr.kc);
        if (dr.layers.len > 0) dr.gpa.free(dr.layers);
        dr.df_ops.unload();
        dr.gpa.destroy(dr);
    }

    fn allocBuf(dr: *Drafter, bytes: usize) !u64 {
        const len = @max(bytes, 256);
        var b = try DeviceBuffer.alloc(dr.d, len);
        errdefer b.free();
        try dr.buffers.append(dr.gpa, b);
        dr.device_bytes += len;
        return b.ptr;
    }

    fn allocZero(dr: *Drafter, s: cuda.Stream, bytes: usize) !u64 {
        const len = @max(bytes, 256);
        var b = try DeviceBuffer.alloc(dr.d, len);
        errdefer b.free();
        try b.fill8(0, s.handle);
        try dr.buffers.append(dr.gpa, b);
        dr.device_bytes += len;
        return b.ptr;
    }

    fn uploadBf16(dr: *Drafter, ck: *core.Checkpoint, name: []const u8, shape: []const usize) !u64 {
        const t = try ck.expect(name, .bf16, shape);
        var b = try DeviceBuffer.fromHost(dr.d, t.bytes);
        errdefer b.free();
        try dr.buffers.append(dr.gpa, b);
        dr.device_bytes += t.bytes.len;
        return b.ptr;
    }

    fn loadMat(dr: *Drafter, ck: *core.Checkpoint, stage_opt: *?q4_mod.RepackStage, prefix: []const u8, n: usize, k: usize) !MatRef {
        if (stage_opt.*) |*st| {
            return .{ .q4 = try st.loadMat(dr.gpa, &dr.buffers, &dr.device_bytes, ck, prefix, n, k) };
        }
        var nb: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
        return .{ .bf16 = try dr.uploadBf16(ck, name, &.{ n, k }) };
    }

    fn runMat(dr: *const Drafter, s: cuda.Stream, x: u64, mref: MatRef, out: u64, rows: u32, n: u32, k: u32, out_f32: bool) !void {
        switch (mref) {
            .q4 => |qm| {
                const sp: u32 = if (n <= 8192 and k >= 16384) 8 else if (n <= 8192 and k >= 4096) 4 else 1;
                try dr.q4_ops.launchGemmEx(s, x, qm.mma, qm.so, out, dr.splitk_buf, rows, n, k, out_f32, sp);
            },
            .bf16 => |ptr| try dr.lin.project(s, rows, x, ptr, out, n, k, out_f32),
        }
    }

    /// Project tapped target residuals -> hidden_norm -> 5-layer K/V into DFlash-2 ring cache.
    pub fn encodeContextUpdate(dr: *Drafter, s: cuda.Stream, slot: u32, rows: u32, pos_dev: u64) !void {
        if (rows == 0) return;
        if (rows <= 16) {
            const idx: usize = rows - 1;
            const hit = dr.ctx_graphs[idx] != null and dr.ctx_graph_slot[idx] == slot and dr.ctx_graph_pos[idx] == pos_dev;
            if (!hit) {
                if (dr.ctx_graphs[idx]) |*old| {
                    old.deinit();
                    dr.ctx_graphs[idx] = null;
                }
                try cuda.graph.beginCapture(s, .relaxed);
                errdefer {
                    var ab = cuda.graph.endCapture(s) catch null;
                    if (ab) |*g| g.deinit();
                }
                try dr.encodeContextUpdateBody(s, slot, 0, rows, pos_dev);
                var g = try cuda.graph.endCapture(s);
                defer g.deinit();
                dr.ctx_graphs[idx] = try g.instantiate();
                dr.ctx_graph_slot[idx] = slot;
                dr.ctx_graph_pos[idx] = pos_dev;
            }
            try dr.ctx_graphs[idx].?.launchOn(s);
            return;
        }
        try dr.encodeContextUpdateBody(s, slot, 0, rows, pos_dev);
    }

    /// pos_dev is the positions buffer base; row_off selects matching positions and tap rows exactly once.
    pub fn encodeContextUpdateAt(dr: *Drafter, s: cuda.Stream, slot: u32, row_off: u32, rows: u32, pos_dev: u64) !void {
        if (rows == 0) return;
        if (row_off == 0) return dr.encodeContextUpdate(s, slot, rows, pos_dev);
        try dr.encodeContextUpdateBody(s, slot, row_off, rows, pos_dev + @as(u64, row_off) * @sizeOf(i64));
    }

    fn encodeContextUpdateBody(dr: *const Drafter, s: cuda.Stream, slot: u32, row_off: u32, rows: u32, pos_dev: u64) !void {
        if (rows == 0) return;
        const c = dr.c;
        const H = c.hidden;
        const KV = c.kvDim();
        const taps_ptr = dr.taps_buf + @as(u64, row_off) * @as(u64, c.ntaps) * @as(u64, H) * 2;
        try dr.runMat(s, taps_ptr, dr.fc, dr.ctx_raw, rows, H, c.ntaps * H, false);
        try dr.base_ops.launchPlainRmsNorm(s, rows, dr.ctx_raw, false, dr.hidden_norm, dr.ctx, H, c.rms_norm_eps, .bf16);
        for (dr.layers, 0..) |*ly, li| {
            if (ly.k_proj == .q4 and ly.v_proj == .q4) {
                const km = ly.k_proj.q4;
                const vm = ly.v_proj.q4;
                try dr.q4_ops.launchQkvgEx(s, dr.ctx, km.mma, km.so, dr.k_tmp, KV, vm.mma, vm.so, dr.v_tmp, KV, 0, 0, 0, 0, 0, 0, 0, 0, dr.splitk_buf, rows, H, 4);
            } else {
                try dr.runMat(s, dr.ctx, ly.k_proj, dr.k_tmp, rows, KV, H, false);
                try dr.runMat(s, dr.ctx, ly.v_proj, dr.v_tmp, rows, KV, H, false);
            }
            try dr.df_ops.launchQkNormRopeKv(
                s,
                dr.q,
                dr.k_tmp,
                dr.v_tmp,
                ly.q_norm,
                ly.k_norm,
                dr.kc[li],
                dr.vc[li],
                pos_dev,
                rows,
                c.n_heads,
                c.n_kv,
                slot,
                dr.ring_size,
                0,
                c.rms_norm_eps,
                c.rope_theta,
            );
        }
    }

    /// Encode one 16-row DFlash-2 draft pass (reads anchor_dev and pos0_dev on GPU; 100% CUDA-Graph safe).
    pub fn encodeDraftBody(dr: *const Drafter, s: cuda.Stream, target_w: *const wts_mod.Weights, slot: u32, verify_ids_opt: u64, verify_pos_opt: u64) !void {
        return dr.encodeDraftBodyEx(s, target_w, slot, verify_ids_opt, verify_pos_opt, false);
    }
    pub fn encodeDraftBodyEx(dr: *const Drafter, s: cuda.Stream, target_w: *const wts_mod.Weights, slot: u32, verify_ids_opt: u64, verify_pos_opt: u64, use_tree: bool) !void {
        const c = dr.c;
        const B = c.block_size;
        const B1 = B - 1;
        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const DYN = c.convDynDim();
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        if (target_w.q4) |*qw| {
            try dr.q4_ops.launchBlockEmbedRaw(s, qw.embed.packed_ptr, qw.embed.scale_ptr, qw.embed.offset_ptr, dr.anchor_dev, dr.x, H, c.vocab, B, c.mask_token_id);
        } else {
            return error.UnsupportedDtype;
        }

        for (dr.layers, 0..) |*ly, li| {
            try dr.base_ops.launchPlainRmsNorm(s, B, dr.x, false, ly.in_norm, dr.h, H, c.rms_norm_eps, .bf16);
            try dr.lin.project(s, B, dr.h, ly.aconv_proj, dr.dyn, DYN, H, false);
            try dr.df_ops.launchConvPrep(s, dr.h, dr.dyn, ly.aconv_base, dr.c16, B, H, B, c.convGroups(), c.conv_k);

            if (ly.q_proj == .q4) {
                const qm = ly.q_proj.q4;
                const km = ly.k_proj.q4;
                const vm = ly.v_proj.q4;
                try dr.q4_ops.launchQkvgEx(s, dr.c16, qm.mma, qm.so, dr.q, Q, km.mma, km.so, dr.k_tmp, KV, vm.mma, vm.so, dr.v_tmp, KV, 0, 0, 0, 0, dr.splitk_buf, B, H, 4);
            } else {
                try dr.runMat(s, dr.c16, ly.q_proj, dr.q, B, Q, H, false);
                try dr.runMat(s, dr.c16, ly.k_proj, dr.k_tmp, B, KV, H, false);
                try dr.runMat(s, dr.c16, ly.v_proj, dr.v_tmp, B, KV, H, false);
            }
            try dr.df_ops.launchQkNormRopeKv(
                s,
                dr.q,
                dr.k_tmp,
                dr.v_tmp,
                ly.q_norm,
                ly.k_norm,
                dr.kc[li],
                dr.vc[li],
                dr.pos0_dev,
                B,
                c.n_heads,
                c.n_kv,
                slot,
                dr.ring_size,
                1,
                c.rms_norm_eps,
                c.rope_theta,
            );
            try dr.df_ops.launchAttn(s, dr.q, dr.kc[li], dr.vc[li], dr.attn_out, dr.pos0_dev, B, c.n_heads, c.n_kv, slot, c.sliding_window, dr.ring_size, sm_scale);
            if (ly.o_proj == .q4) {
                const qm = ly.o_proj.q4;
                const sp = try dr.q4_ops.launchGemmRawSplitk(s, dr.attn_out, qm.mma, qm.so, dr.o, dr.splitk_buf, B, H, Q, false, 8);
                try dr.df_ops.launchConvFinishAddEx(s, dr.x, dr.o, dr.dyn, ly.aconv_base, B, H, B, c.convGroups(), c.conv_k, dr.splitk_buf, sp);
            } else {
                try dr.runMat(s, dr.attn_out, ly.o_proj, dr.o, B, H, Q, false);
                try dr.df_ops.launchConvFinishAdd(s, dr.x, dr.o, dr.dyn, ly.aconv_base, B, H, B, c.convGroups(), c.conv_k);
            }

            try dr.base_ops.launchPlainRmsNorm(s, B, dr.x, false, ly.post_norm, dr.h, H, c.rms_norm_eps, .bf16);
            try dr.lin.project(s, B, dr.h, ly.mconv_proj, dr.dyn, DYN, H, false);
            try dr.df_ops.launchConvPrep(s, dr.h, dr.dyn, ly.mconv_base, dr.c16, B, H, B, c.convGroups(), c.conv_k);

            switch (ly.mlp_gate) {
                .q4 => |gm| {
                    const um = ly.mlp_up.q4;
                    try dr.q4_ops.launchGateUpSwiglu(s, dr.c16, gm.mma, gm.so, um.mma, um.so, dr.mlp_act, B, I, H);
                },
                .bf16 => {
                    try dr.runMat(s, dr.c16, ly.mlp_gate, dr.mlp_gate, B, I, H, false);
                    try dr.runMat(s, dr.c16, ly.mlp_up, dr.mlp_up, B, I, H, false);
                    try dr.base_ops.launchSwiglu(s, dr.mlp_gate, dr.mlp_up, dr.mlp_act, @as(u64, B) * I, .bf16);
                },
            }
            if (ly.mlp_down == .q4) {
                const qm = ly.mlp_down.q4;
                const sp = try dr.q4_ops.launchGemmRawSplitk(s, dr.mlp_act, qm.mma, qm.so, dr.o, dr.splitk_buf, B, H, I, false, 8);
                try dr.df_ops.launchConvFinishAddEx(s, dr.x, dr.o, dr.dyn, ly.mconv_base, B, H, B, c.convGroups(), c.conv_k, dr.splitk_buf, sp);
            } else {
                try dr.runMat(s, dr.mlp_act, ly.mlp_down, dr.o, B, H, I, false);
                try dr.df_ops.launchConvFinishAdd(s, dr.x, dr.o, dr.dyn, ly.mconv_base, B, H, B, c.convGroups(), c.conv_k);
            }
        }

        const x_mask = dr.x + @as(u64, H) * 2;
        try dr.base_ops.launchPlainRmsNorm(s, B1, x_mask, false, dr.norm, dr.h, H, c.rms_norm_eps, .bf16);

        if (target_w.q4) |*qw| {
            try dr.q4_ops.launchGemm(s, dr.h, qw.lm_head.mma, qw.lm_head.so, dr.logits, B1, c.vocab, H, true);
        } else {
            try dr.lin.project(s, B1, dr.h, target_w.lm_head, dr.logits, c.vocab, H, true);
        }
        try dr.lin.project(s, B1, dr.h, dr.sel_proj, dr.sg_h, c.sel_rank, H, false);

        try dr.df_ops.launchTopk(s, dr.logits, dr.p1_v, dr.p1_i, dr.uv, dr.ui, c.vocab, B1, dr.out_mult, dr.softcap);
        if (use_tree) {
            try tree_mod.launchTreeWalk(dr.df_ops.tree_walk, s, dr.uv, dr.ui, dr.sg_h, dr.pred_cb, dr.succ_cb, dr.anchor_dev, dr.tree_params_dev, dr.out_drafts, dr.out_parents, B1, c.sel_rank, c.sel_top_k, c.vocab);
        } else {
            try dr.df_ops.launchWalk(s, dr.uv, dr.ui, dr.sg_h, dr.pred_cb, dr.succ_cb, dr.anchor_dev, dr.out_drafts, B1, c.sel_rank, c.sel_top_k, c.vocab);
        }
        if (verify_ids_opt != 0 and verify_pos_opt != 0) {
            try dr.df_ops.launchPrepVerify(s, dr.anchor_dev, dr.out_drafts, dr.pos0_dev, verify_ids_opt, verify_pos_opt, B);
        }
    }

    /// Run draft pass using cached CUDA Graph when enabled; updates anchor_dev/pos0_dev asynchronously first.
    pub fn runDraft(dr: *Drafter, s: cuda.Stream, target_w: *const wts_mod.Weights, slot: u32, anchor_tok: u32, pos0: u64, verify_ids_opt: u64, verify_pos_opt: u64, use_graph: bool) !void {
        return dr.runDraftEx(s, target_w, slot, anchor_tok, pos0, verify_ids_opt, verify_pos_opt, null, use_graph);
    }
    pub fn runDraftTree(dr: *Drafter, s: cuda.Stream, target_w: *const wts_mod.Weights, slot: u32, anchor_tok: u32, pos0: u64, params: tree_mod.TreeParams, use_graph: bool) !void {
        return dr.runDraftEx(s, target_w, slot, anchor_tok, pos0, 0, 0, params, use_graph);
    }
    fn runDraftEx(dr: *Drafter, s: cuda.Stream, target_w: *const wts_mod.Weights, slot: u32, anchor_tok: u32, pos0: u64, verify_ids_opt: u64, verify_pos_opt: u64, tree_pr: ?tree_mod.TreeParams, use_graph: bool) !void {
        const use_tree = (tree_pr != null);
        dr.host_anchor[0] = anchor_tok;
        dr.host_pos0[0] = @intCast(pos0);
        try dr.d.check(dr.d.api.cuMemcpyHtoDAsync_v2(dr.anchor_dev, &dr.host_anchor, 4, s.handle), "cuMemcpyHtoDAsync");
        try dr.d.check(dr.d.api.cuMemcpyHtoDAsync_v2(dr.pos0_dev, &dr.host_pos0, 8, s.handle), "cuMemcpyHtoDAsync");
        if (tree_pr) |tp| {
            dr.host_tree_params[0] = tp;
            try dr.d.check(dr.d.api.cuMemcpyHtoDAsync_v2(dr.tree_params_dev, &dr.host_tree_params, @sizeOf(tree_mod.TreeParams), s.handle), "cuMemcpyHtoDAsync");
        }
        if (!use_graph) return dr.encodeDraftBodyEx(s, target_w, slot, verify_ids_opt, verify_pos_opt, use_tree);
        const hit = dr.draft_graph != null and dr.draft_graph_slot == slot and
            dr.draft_graph_verify_ids == verify_ids_opt and dr.draft_graph_verify_pos == verify_pos_opt and dr.draft_graph_tree == use_tree;
        if (!hit) {
            if (dr.draft_graph) |*old| {
                old.deinit();
                dr.draft_graph = null;
            }
            try dr.encodeDraftBodyEx(s, target_w, slot, verify_ids_opt, verify_pos_opt, use_tree);
            try s.synchronize();
            try cuda.graph.beginCapture(s, .relaxed);
            errdefer {
                var aborted = cuda.graph.endCapture(s) catch null;
                if (aborted) |*g| g.deinit();
            }
            try dr.encodeDraftBodyEx(s, target_w, slot, verify_ids_opt, verify_pos_opt, use_tree);
            var g = try cuda.graph.endCapture(s);
            defer g.deinit();
            var exec = try g.instantiate();
            errdefer exec.deinit();
            dr.draft_graph = exec;
            dr.draft_graph_slot = slot;
            dr.draft_graph_verify_ids = verify_ids_opt;
            dr.draft_graph_verify_pos = verify_pos_opt;
            dr.draft_graph_tree = use_tree;
            return;
        }
        try dr.draft_graph.?.launchOn(s);
    }
    pub fn readDrafts(dr: *const Drafter, s: cuda.Stream, out: []u32) !void {
        try s.synchronize();
        try cuda.memory.download(dr.d, dr.out_drafts, std.mem.sliceAsBytes(out));
    }
    pub fn readDraftTree(dr: *const Drafter, s: cuda.Stream, out_toks: []u32, out_parents: []i32) !usize {
        try s.synchronize();
        var raw_p: [16]i32 = @splat(-1);
        try cuda.memory.download(dr.d, dr.out_parents, std.mem.sliceAsBytes(&raw_p));
        const n: usize = @intCast(@min(@max(raw_p[15], 0), @as(i32, @intCast(@min(out_toks.len, out_parents.len)))));
        if (n > 0) {
            try cuda.memory.download(dr.d, dr.out_drafts, std.mem.sliceAsBytes(out_toks[0..n]));
            @memcpy(out_parents[0..n], raw_p[0..n]);
        }
        return n;
    }
    pub fn compactTaps(dr: *const Drafter, s: cuda.Stream, path_nibbles: u64, kept_len: u32) !void {
        try tree_mod.launchTapsCompact(dr.df_ops.taps_compact, s, dr.taps_buf, path_nibbles, kept_len, dr.c.ntaps * dr.c.hidden);
    }
};
