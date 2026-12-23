//! Native CUDA DFlash-2 speculative drafter for Muse-Glimmer-1.5-30B (fractional_q4, NVFP4, BF16; CUDA-Graph safe).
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
const mat = @import("cuda_df2_mat.zig");
const nv = @import("cuda_nvfp4.zig");

const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;
const Q4Mat = q4_mod.Q4Mat;

pub const default_ring_size: u32 = 4096;
pub const max_draft_graphs: usize = 64;
pub const max_ctx_graphs: usize = 64;

pub const DConfig = @import("cuda_df2_config.zig").DConfig;

pub const DraftGraphKey = struct {
    slot: u32,
    verify_ids: u64,
    verify_pos: u64,
    use_tree: bool,
};

pub const DraftGraphEntry = struct {
    valid: bool = false,
    key: DraftGraphKey = undefined,
    exec: cuda.graph.Exec = undefined,
    used: u64 = 0,
};

pub const DraftGraphCache = struct {
    entries: [max_draft_graphs]DraftGraphEntry = @splat(.{}),
    tick: u64 = 0,
    enabled: bool = true,
    captures: u64 = 0,
    replays: u64 = 0,

    pub fn deinit(c: *DraftGraphCache) void {
        for (&c.entries) |*e| {
            if (e.valid) {
                e.exec.deinit();
                e.valid = false;
            }
        }
    }

    pub fn find(c: *DraftGraphCache, key: DraftGraphKey) ?*DraftGraphEntry {
        for (&c.entries) |*e| {
            if (e.valid and std.meta.eql(e.key, key)) return e;
        }
        return null;
    }

    pub fn allocVictim(c: *DraftGraphCache) *DraftGraphEntry {
        var victim: *DraftGraphEntry = &c.entries[0];
        for (&c.entries) |*e| {
            if (!e.valid) return e;
            if (e.used < victim.used) victim = e;
        }
        if (victim.valid) {
            victim.exec.deinit();
            victim.valid = false;
        }
        return victim;
    }
};

pub const CtxGraphKey = struct {
    slot: u32,
    row_off: u32,
    rows: u32,
    pos_dev: u64,
};

pub const CtxGraphEntry = struct {
    valid: bool = false,
    key: CtxGraphKey = undefined,
    exec: cuda.graph.Exec = undefined,
    used: u64 = 0,
};

pub const CtxGraphCache = struct {
    entries: [max_ctx_graphs]CtxGraphEntry = @splat(.{}),
    seen_offset_keys: [16]?CtxGraphKey = @splat(null),
    seen_cursor: usize = 0,
    tick: u64 = 0,
    enabled: bool = true,
    captures: u64 = 0,
    replays: u64 = 0,

    pub fn deinit(c: *CtxGraphCache) void {
        for (&c.entries) |*e| {
            if (e.valid) {
                e.exec.deinit();
                e.valid = false;
            }
        }
    }

    pub fn find(c: *CtxGraphCache, key: CtxGraphKey) ?*CtxGraphEntry {
        for (&c.entries) |*e| {
            if (e.valid and std.meta.eql(e.key, key)) return e;
        }
        return null;
    }

    /// Two-hit promotion for non-zero `row_off`: one-off offsets run eagerly,
    /// while steady-state multi-stream offsets promote to the LRU graph cache.
    pub fn shouldCapture(c: *CtxGraphCache, key: CtxGraphKey) bool {
        if (key.row_off == 0) return true;
        for (c.seen_offset_keys) |maybe| {
            if (maybe) |k| if (std.meta.eql(k, key)) return true;
        }
        c.seen_offset_keys[c.seen_cursor] = key;
        c.seen_cursor = (c.seen_cursor + 1) % c.seen_offset_keys.len;
        return false;
    }

    pub fn allocVictim(c: *CtxGraphCache) *CtxGraphEntry {
        var victim: *CtxGraphEntry = &c.entries[0];
        for (&c.entries) |*e| {
            if (!e.valid) return e;
            if (e.used < victim.used) victim = e;
        }
        if (victim.valid) {
            victim.exec.deinit();
            victim.valid = false;
        }
        return victim;
    }
};

const MatRef = mat.MatRef;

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
    mats: mat.Runner,
    block: mat.BlockEmbed = .{},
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

    // Bounded LRU CUDA Graph caches across active stream slots (prevents C>=2 thrashing).
    draft_graphs: DraftGraphCache = .{},
    host_anchor: [1]u32 = .{0},
    host_tree_params: [1]tree_mod.TreeParams = .{.{}},
    host_pos0: [1]i64 = .{0},
    ctx_graphs: CtxGraphCache = .{},

    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        s: cuda.Stream,
        base_ops: *const kern.Ops,
        q4_ops: *const q4k.Q4Ops,
        lin: *linear.LinearRunner,
        nv_ops: ?*const nv.Ops,
        target_w: *const wts_mod.Weights,
        dir: []const u8,
        slots: u32,
        max_ctx_rows: u32,
    ) !*Drafter {
        const target_cfg = &target_w.config;
        const c = try DConfig.loadFromDir(gpa, io, dir);
        if (c.hidden != target_cfg.hidden or c.vocab != target_cfg.vocab) return error.DrafterTargetMismatch;
        for (c.taps[0..c.ntaps]) |t| if (t >= target_cfg.layers) return error.DrafterTapOutOfRange;

        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();

        // deinit() owns dr and df_ops from here, so it is the one errdefer: a failed load frees each exactly once
        const dr = try gpa.create(Drafter);
        dr.* = .{
            .gpa = gpa,
            .d = d,
            .base_ops = base_ops,
            .q4_ops = q4_ops,
            .df_ops = df2k.Df2Ops.load(d) catch |err| {
                gpa.destroy(dr);
                return err;
            },
            .lin = lin,
            .mats = .{ .q4_ops = q4_ops, .lin = lin, .nv_ops = nv_ops },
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

        var q4_stage: ?q4_mod.RepackStage = if (c.quant == .fractional_q4) try q4_mod.RepackStage.init(d, s, q4_ops, 4096, max_k) else null;
        defer if (q4_stage) |*st| st.deinit();
        var nv_stage: ?nv.Stage = if (c.quant == .modelopt_nvfp4) try nv.Stage.init(d, s, nv_ops orelse return error.BuiltWithoutKernels, max_k) else null;
        defer if (nv_stage) |*st| st.deinit();
        const ld: mat.Loader = .{
            .gpa = gpa,
            .d = d,
            .ck = &ck,
            .buffers = &dr.buffers,
            .bytes = &dr.device_bytes,
            .q4 = if (q4_stage) |*st| st else null,
            .nv = if (nv_stage) |*st| st else null,
        };

        dr.fc = try ld.load("fc", H, c.ntaps * H);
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
                .q_proj = try ld.load(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj", .{li}), Q, H),
                .k_proj = try ld.load(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj", .{li}), KV, H),
                .v_proj = try ld.load(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj", .{li}), KV, H),
                .o_proj = try ld.load(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj", .{li}), H, Q),
                .mlp_gate = try ld.load(try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj", .{li}), I, H),
                .mlp_up = try ld.load(try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj", .{li}), I, H),
                .mlp_down = try ld.load(try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj", .{li}), H, I),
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
        dr.mats.splitk = dr.splitk_buf;
        var nv_mats: std.ArrayList(MatRef) = .empty;
        defer nv_mats.deinit(gpa);
        try nv_mats.append(gpa, dr.fc);
        for (dr.layers) |ly| try nv_mats.appendSlice(gpa, &.{ ly.q_proj, ly.k_proj, ly.v_proj, ly.o_proj, ly.mlp_gate, ly.mlp_up, ly.mlp_down });
        // the target's lm_head takes the draft block's B1 rows; the drafter's own matrices take up to CR rows
        var part = dr.mats.partBytes(CR, nv_mats.items);
        if (target_w.nvfp4) |nw| part = @max(part, dr.mats.partBytes(B1, &.{.{ .nv = nw.lm_head }}));
        if (part > 0) dr.mats.part = try dr.allocBuf(part);
        dr.block = try mat.BlockEmbed.init(d, target_w, try dr.allocBuf(64), c.block_size, c.mask_token_id);
        try s.synchronize();
        return dr;
    }

    pub fn deinit(dr: *Drafter) void {
        dr.draft_graphs.deinit();
        dr.ctx_graphs.deinit();
        for (dr.buffers.items) |*b| b.free();
        dr.buffers.deinit(dr.gpa);
        if (dr.vc.len > 0) dr.gpa.free(dr.vc);
        if (dr.kc.len > 0) dr.gpa.free(dr.kc);
        if (dr.layers.len > 0) dr.gpa.free(dr.layers);
        dr.block.deinit();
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

    fn runMat(dr: *const Drafter, s: cuda.Stream, x: u64, mref: MatRef, out: u64, rows: u32, n: u32, k: u32, out_f32: bool) !void {
        return dr.runMatRows(s, x, mref, out, rows, n, k, out_f32, rows);
    }

    pub fn runMatRows(dr: *const Drafter, s: cuda.Stream, x: u64, mref: MatRef, out: u64, rows: u32, n: u32, k: u32, out_f32: bool, dispatch_rows: u32) !void {
        switch (mref) {
            .q4 => |qm| {
                const sp: u32 = if (n <= 8192 and k >= 16384) 8 else if (n <= 8192 and k >= 4096) 4 else 1;
                try dr.q4_ops.launchGemmExRows(s, x, qm.mma, qm.so, out, dr.splitk_buf, rows, n, k, out_f32, sp, dispatch_rows);
            },
            .bf16 => |ptr| try dr.lin.project(s, rows, x, ptr, out, n, k, out_f32),
            .nv => return dr.mats.run(s, x, mref, out, rows, n, k, out_f32),
        }
    }

    pub const encodeContextUpdate = @import("cuda_dflash2_context.zig").encodeContextUpdate;
    pub const encodeContextUpdateAt = @import("cuda_dflash2_context.zig").encodeContextUpdateAt;
    pub const encodeContextPrefillAt = @import("cuda_dflash2_context.zig").encodeContextPrefillAt;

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

        try dr.block.run(s, &dr.mats, target_w, dr.anchor_dev, dr.x, H, B, c.mask_token_id);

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
                .bf16, .nv => {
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
        } else if (target_w.nvfp4) |*nw| {
            try dr.runMat(s, dr.h, .{ .nv = nw.lm_head }, dr.logits, B1, c.vocab, H, true);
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
        if (!use_graph or !dr.draft_graphs.enabled) return dr.encodeDraftBodyEx(s, target_w, slot, verify_ids_opt, verify_pos_opt, use_tree);
        const key: DraftGraphKey = .{
            .slot = slot,
            .verify_ids = verify_ids_opt,
            .verify_pos = verify_pos_opt,
            .use_tree = use_tree,
        };
        dr.draft_graphs.tick += 1;
        if (dr.draft_graphs.find(key)) |hit| {
            hit.used = dr.draft_graphs.tick;
            dr.draft_graphs.replays += 1;
            try hit.exec.launchOn(s);
            return;
        }
        try dr.encodeDraftBodyEx(s, target_w, slot, verify_ids_opt, verify_pos_opt, use_tree);
        try s.synchronize();
        cuda.graph.beginCapture(s, .relaxed) catch |err| {
            if (err == error.GraphNotPermitted) {
                dr.draft_graphs.enabled = false;
                return;
            }
            return err;
        };
        dr.encodeDraftBodyEx(s, target_w, slot, verify_ids_opt, verify_pos_opt, use_tree) catch |err| {
            var aborted = cuda.graph.endCapture(s) catch null;
            if (aborted) |*g| g.deinit();
            return err;
        };
        var g = try cuda.graph.endCapture(s);
        defer g.deinit();
        const exec = g.instantiate() catch |err| {
            if (err == error.GraphNotPermitted) {
                dr.draft_graphs.enabled = false;
                return;
            }
            return err;
        };
        const victim = dr.draft_graphs.allocVictim();
        victim.* = .{ .valid = true, .key = key, .exec = exec, .used = dr.draft_graphs.tick };
        dr.draft_graphs.captures += 1;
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
