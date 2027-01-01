//! Muse-Glimmer-1.5-30B CUDA forward engine: BF16/FP16, Q4, NVFP4, EXL3, DFlash-2, vision, cvec, and Graphs.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kernels = @import("cuda_kernels.zig");
const q4k = @import("cuda_q4_kernels.zig");
const linear = @import("cuda_linear.zig");
const weights = @import("cuda_weights.zig");
const kv_mod = @import("cuda_kv.zig");
const cvec_mod = @import("cuda_cvec.zig");
const df2_mod = @import("cuda_dflash2.zig");
const graph_mod = @import("cuda_graph.zig");
const q4_fwd = @import("cuda_q4_forward.zig");
const nv_fwd = @import("cuda_nvfp4_forward.zig");
const exl3_fwd = @import("cuda_exl3_forward.zig");
const dense_fwd = @import("cuda_dense_forward.zig");
const tree_mod = @import("cuda_tree.zig");
const vis_mod = @import("cuda_vision.zig");
const vk = @import("cuda_vision_kernels.zig");
const prefill_mod = @import("cuda_prefill.zig");
const prefill_plan = @import("cuda_prefill_plan.zig");

const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;

const splitkv_chunk_rows: usize = 64;
const splitkv_global_splits: u32 = 16;
const splitkv_exl3_global_splits: u32 = 64;
const splitkv_sliding_splits: u32 = 8;

/// Split-KV grouping plan: preserves exact 16/8-split arithmetic for existing dense/Q4/NVFP4 formats.
pub fn splitKvPlan(is_exl3: bool, dt: cfg_mod.Dtype, rows: u32, is_full: bool) struct { splits: u32, chunk_rows: u32 } {
    _ = rows;
    if (is_exl3 and dt == .bf16) return .{ .splits = if (is_full) splitkv_exl3_global_splits else splitkv_sliding_splits, .chunk_rows = 16 };
    return .{ .splits = if (is_full) splitkv_global_splits else splitkv_sliding_splits, .chunk_rows = @intCast(splitkv_chunk_rows) };
}

/// One stream's token span in a forward call: KV slot, starting position, token IDs, and a draft tree's row parents.
pub const Chain = struct {
    slot: usize,
    p0: u64,
    tokens: []const u32,
    parents: ?[]const i32 = null, // each row's parent row (row 0: -1); null: a chain
};

/// Exact greedy argmax result from `tf_mg_argmax_f32` with non-finite logit flag.
pub const Pick = struct {
    token: u32,
    nonfinite: bool,
};

pub const Scratch = struct {
    ids: u64,
    positions: u64,
    residual: u64,
    normed: u64,
    sublayer: u64,
    q: u64,
    k: u64,
    v: u64,
    gate: u64,
    attn_out: u64,
    mlp_gate: u64,
    mlp_up: u64,
    mlp_act: u64,
    logits: u64,
    pick_tokens: u64,
    pick_nonfinite: u64,
    part_o: u64 = 0,
    part_m: u64 = 0,
    part_l: u64 = 0,
    q4_splitk: u64 = 0,
    rope_inv_freq: u64 = 0,
    tree_masks: u64 = 0,
    tree_base_dev: u64 = 0,
    kv_layers: u64 = 0,
};

/// Executes exact BF16/FP16, Meta fractional_q4, ModelOpt NVFP4, and EXL3 prefill, decode, and verify.
pub const Engine = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    ops: *const kernels.Ops,
    q4_ops: ?*const q4k.Q4Ops = null,
    nv: nv_fwd.Nv = .{},
    prompt_pass: bool = false,
    prefill_mma: nv_fwd.Prefill = .{},
    exl3_dense: ?cuda.exl3.Dense = null,
    tree_ops: ?tree_mod.TreeOps = null,
    vis_ops: ?*const vk.VisionOps = null,
    active_vis: ?vis_mod.VisOverride = null,
    active_tree: bool = false,
    w: *const weights.Weights,
    kv: *kv_mod.KvCache,
    lin: *linear.LinearRunner,
    cvec: ?*const cvec_mod.ControlVector = null,
    drafter: ?*df2_mod.Drafter = null,
    graphs: graph_mod.GraphCache = .{},
    use_graphs: bool = false,
    max_batch_rows: usize,
    max_logit_rows: usize,
    normed_cap_rows: usize,
    logit_cap_rows: usize,
    host_ids: []u32,
    host_pos: []i64,
    host_tree_masks: [layout.shared_trees.mask_rows]u16 = @splat(0),
    host_tree_base: [layout.shared_trees.bases]i64 = @splat(0),
    host_kept: [layout.max_logit_rows]i64 = @splat(0), // kept paths' positions, by window row; no pass stages here
    /// Only a dense checkpoint has them; the quantized formats still order their own calls.
    rounds: ?dense_fwd.Rounds = null,
    sc: Scratch,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    scratch_bytes: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, ops: *const kernels.Ops, w: *const weights.Weights, kv: *kv_mod.KvCache, lin: *linear.LinearRunner, max_batch_rows: usize) !Engine {
        if (max_batch_rows == 0 or max_batch_rows > kv.max_chunk_rows) return error.UnsupportedOption;
        const cfg = &w.config;
        const elem: usize = cfg.dtype.byteSize();
        const rows = max_batch_rows;
        const logit_rows: usize = @min(rows, layout.max_logit_rows);
        const exl3_bf16_head = if (w.exl3) |ew| ew.lm_head == .bf16 else false;
        const normed_rows: usize = if (exl3_bf16_head) exl3_fwd.normedCapRows(rows) else rows;
        const logit_buf_rows: usize = if (exl3_bf16_head) exl3_fwd.logitCapRows(logit_rows) else layout.logitBufferRows(cfg, rows);
        const h = cfg.hidden;
        const q_dim = cfg.heads * cfg.head_dim;
        const kv_dim = cfg.kv_heads * cfg.head_dim;
        const inter = cfg.intermediate;
        var e: Engine = .{
            .gpa = gpa,
            .d = d,
            .s = s,
            .ops = ops,
            .w = w,
            .kv = kv,
            .lin = lin,
            .max_batch_rows = rows,
            .max_logit_rows = logit_rows,
            .normed_cap_rows = normed_rows,
            .logit_cap_rows = logit_buf_rows,
            .host_ids = &.{},
            .host_pos = &.{},
            .sc = undefined,
        };
        errdefer e.deinit();
        e.host_ids = try gpa.alloc(u32, rows);
        e.host_pos = try gpa.alloc(i64, rows);
        if (w.q4 == null and w.nvfp4 == null and w.exl3 == null) e.rounds = try dense_fwd.Rounds.init(gpa, cfg.layers);
        e.sc = .{
            .ids = try e.allocBuf(rows * @sizeOf(u32)),
            .positions = try e.allocBuf(rows * @sizeOf(i64)),
            .residual = try e.allocBuf(rows * h * @sizeOf(f32)),
            .normed = try e.allocBuf(normed_rows * h * elem),
            .sublayer = try e.allocBuf(rows * h * elem),
            .q = try e.allocBuf(rows * q_dim * elem),
            .k = try e.allocBuf(rows * kv_dim * elem),
            .v = try e.allocBuf(rows * kv_dim * elem),
            .gate = try e.allocBuf(rows * q_dim * elem),
            .attn_out = try e.allocBuf(rows * q_dim * elem),
            .mlp_gate = try e.allocBuf(rows * inter * elem),
            .mlp_up = try e.allocBuf(rows * inter * elem),
            .mlp_act = try e.allocBuf(rows * inter * elem),
            .logits = try e.allocBuf(if (cfg.tp.rank == 0) logit_buf_rows * cfg.vocab * @sizeOf(f32) else 0),
            .pick_tokens = try e.allocBuf(logit_rows * @sizeOf(u32)),
            .pick_nonfinite = try e.allocBuf(logit_rows * @sizeOf(u32)),
        };
        if (exl3_bf16_head) {
            try d.check(d.api.cuMemsetD8_v2(e.sc.normed + @as(u64, rows) * @as(u64, h) * @as(u64, elem), 0, exl3_fwd.lm_head_pad_rows * h * elem), "cuMemsetD8");
        }
        if (w.exl3 != null) try exl3_fwd.init(&e);
        return e;
    }

    /// Attach Q4/fused/Split-KV kernel module, allocate Split-KV partial scratch, and enable CUDA Graphs.
    pub fn attachTurbo(e: *Engine, q4_ops: *const q4k.Q4Ops, enable_graphs: bool) !void {
        const cfg = &e.w.config;
        const p_rows: usize = @min(e.max_batch_rows, splitkv_chunk_rows);
        const max_splits: usize = if (e.w.exl3 != null and cfg.dtype == .bf16) splitkv_exl3_global_splits else splitkv_global_splits;
        const split_rows: usize = if (e.w.exl3 != null and cfg.dtype == .bf16) @min(e.max_batch_rows, 16) else p_rows;
        const slots = @max(split_rows * cfg.heads * max_splits, p_rows * cfg.heads * 8);
        e.sc.part_o = try e.allocBuf(slots * cfg.head_dim * @sizeOf(f32));
        e.sc.part_m = try e.allocBuf(slots * @sizeOf(f32));
        e.sc.part_l = try e.allocBuf(slots * @sizeOf(f32));
        const qkvg_cols = 2 * cfg.heads * cfg.head_dim + 2 * cfg.kv_heads * cfg.head_dim;
        const sk_cols = @max(cfg.hidden, qkvg_cols);
        const sk_rows: usize = @min(e.max_batch_rows, q4k.splitk_max_rows);
        e.sc.q4_splitk = try e.allocBuf(8 * sk_rows * sk_cols * @sizeOf(f32));
        const half = cfg.head_dim / 2;
        const inv_host = try e.gpa.alloc(f64, half);
        defer e.gpa.free(inv_host);
        const base_theta: f64 = blk: {
            for (0..cfg.layers) |li| {
                const th = cfg.layer_theta[li];
                if (th > 0.0) break :blk th;
            }
            break :blk 500000.0;
        };
        for (0..half) |p_i| {
            inv_host[p_i] = std.math.pow(f64, base_theta, -2.0 * @as(f64, @floatFromInt(p_i)) / @as(f64, @floatFromInt(cfg.head_dim)));
        }
        e.sc.rope_inv_freq = try e.allocBuf(half * @sizeOf(f64));
        try e.d.check(e.d.api.cuMemcpyHtoD_v2(e.sc.rope_inv_freq, inv_host.ptr, half * @sizeOf(f64)), "cuMemcpyHtoD");
        e.tree_ops = tree_mod.TreeOps.load(&e.ops.ops_mod) catch null;
        const tree_bytes = layout.treeTables(cfg).bytes();
        e.sc.tree_masks = try e.allocBuf(@intCast(tree_bytes[0]));
        e.sc.tree_base_dev = try e.allocBuf(@intCast(tree_bytes[1]));
        const descs = try tree_mod.buildLayerDescs(e.gpa, e.kv);
        defer e.gpa.free(descs);
        e.sc.kv_layers = try e.allocBuf(descs.len * @sizeOf(tree_mod.KvLayerDesc));
        try e.d.check(e.d.api.cuMemcpyHtoD_v2(e.sc.kv_layers, descs.ptr, descs.len * @sizeOf(tree_mod.KvLayerDesc)), "cuMemcpyHtoD");
        e.q4_ops = q4_ops;
        e.use_graphs = enable_graphs;
        e.graphs.enabled = enable_graphs;
    }

    pub fn deinit(e: *Engine) void {
        e.graphs.deinit();
        if (e.rounds) |*r| r.deinit(e.gpa);
        if (e.exl3_dense) |*de| de.unload();
        for (e.buffers.items) |*b| b.free();
        e.buffers.deinit(e.gpa);
        e.gpa.free(e.host_ids);
        e.gpa.free(e.host_pos);
        e.* = undefined;
    }

    pub fn allocBuf(e: *Engine, bytes: usize) !u64 {
        const len = @max(bytes, 256);
        var b = try DeviceBuffer.alloc(e.d, len);
        errdefer b.free();
        try e.buffers.append(e.gpa, b);
        e.scratch_bytes += len;
        return b.ptr;
    }

    fn uploadAsync(e: *const Engine, dst: u64, bytes: []const u8) !void {
        try e.d.check(e.d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, e.s.handle), "cuMemcpyHtoDAsync");
    }

    /// After a failure: wait for what was queued, so staging it still reads is free to reuse.
    pub fn drain(e: *const Engine) void {
        e.s.synchronize() catch {};
    }

    /// Whether this engine verifies draft trees: its format and kernels do, and --tp's other ranks replay chains alone.
    pub fn takesTrees(e: *const Engine) bool {
        return e.tree_ops != null and e.nv.tp == null and (e.w.q4 != null or e.w.exl3 != null or e.w.nvfp4 != null);
    }

    fn hasActiveCvec(e: *const Engine) bool {
        const cv = e.cvec orelse return false;
        return cv.buf != null and cv.scale != 0.0;
    }

    /// Execute one batched forward pass over `chains`; optionally compute logits + argmax for `emit_count` rows.
    pub fn forwardChains(e: *Engine, chains: []const Chain, emit_from: usize, emit_count: usize) !void {
        return e.forwardChainsWithOptions(chains, emit_from, emit_count, .{});
    }

    pub fn forwardChainsWithOptions(e: *Engine, chains: []const Chain, emit_from: usize, emit_count: usize, options: prefill_plan.ForwardOptions) !void {
        if (chains.len == 0) return error.BadChain;
        if (anyTree(chains)) {
            if (options.kv_only_final_layer or !options.write_taps or e.prompt_pass) return error.BadWindow;
            if (chains.len == 1) {
                const c = chains[0];
                if (emit_from != 0 or emit_count != c.tokens.len) return error.BadWindow;
                return e.forwardTree(c.slot, c.p0, c.tokens, c.parents.?);
            }
            if (e.w.nvfp4 == null or e.nv.tp != null) return error.ChainsOnly;
        }
        const cfg = &e.w.config;
        var total_rows: usize = 0;
        for (chains, 0..) |c, idx| {
            if (c.tokens.len == 0 or c.slot >= e.kv.streams) return error.BadChain;
            for (chains[0..idx]) |prev| if (prev.slot == c.slot) return error.BadChain;
            const end_pos = std.math.add(u64, c.p0, @intCast(c.tokens.len)) catch return error.PastContext;
            if (end_pos > @as(u64, e.kv.plan.context)) return error.PastContext;
            for (c.tokens) |tok| if (tok >= cfg.vocab) return error.InvalidConfig;
            total_rows += c.tokens.len;
        }
        if (total_rows > e.max_batch_rows) return error.BadWindow;
        if (emit_count > e.max_logit_rows or emit_from > total_rows or emit_count > total_rows - emit_from) return error.BadWindow;
        const write_taps = options.write_taps and e.drafter != null and total_rows <= e.drafter.?.max_ctx_rows;
        const taps: []const u32 = if (e.drafter) |dr| dr.c.taps[0..dr.c.ntaps] else &.{};
        if (options.kv_only_final_layer and (e.active_tree or !prefill_plan.shouldSkipFinalLayerPostKv(false, emit_count, chains.len == 1, cfg.layers, write_taps, taps, false))) return error.BadWindow;
        if (e.nv.tp) |t| return nv_fwd.stepped(e, t, chains, total_rows, emit_from, emit_count, options);
        return e.pass(chains, total_rows, emit_from, emit_count, options);
    }

    /// The pass forwardChains checked (at --tp, after rank 0's step): ids and positions up, then the layers.
    pub fn pass(e: *Engine, chains: []const Chain, total_rows: usize, emit_from: usize, emit_count: usize, options: prefill_plan.ForwardOptions) !void {
        const host_ids = e.host_ids[0..total_rows];
        const host_pos = e.host_pos[0..total_rows];
        var cursor: usize = 0;
        for (chains) |c| {
            for (c.tokens, 0..) |tok, k| {
                host_ids[cursor + k] = tok;
                host_pos[cursor + k] = @intCast(c.p0 + @as(u64, k));
            }
            cursor += c.tokens.len;
        }
        errdefer e.drain();
        if (anyTree(chains)) try e.stageTrees(chains, total_rows);
        try e.uploadAsync(e.sc.ids, std.mem.sliceAsBytes(host_ids));
        try e.uploadAsync(e.sc.positions, std.mem.sliceAsBytes(host_pos));

        const write_taps = options.write_taps and e.drafter != null and total_rows <= e.drafter.?.max_ctx_rows;
        const kv_only_final_layer = options.kv_only_final_layer;
        if (e.use_graphs and chains.len == 1 and total_rows <= 16 and e.active_vis == null) {
            const Ctx = struct { eng: *Engine, slot: usize, rows: usize, ef: usize, ec: usize, taps: bool, kv_only: bool };
            const ctx: Ctx = .{ .eng = e, .slot = chains[0].slot, .rows = total_rows, .ef = emit_from, .ec = emit_count, .taps = write_taps, .kv_only = kv_only_final_layer };
            const key: graph_mod.Key = .{
                .slot = @intCast(chains[0].slot),
                .rows = @intCast(total_rows),
                .emit_from = @intCast(emit_from),
                .emit_count = @intCast(emit_count),
                .has_taps = write_taps,
                .has_cvec = e.hasActiveCvec(),
                .kv_only_final_layer = kv_only_final_layer,
                .prompt = e.prompt_pass and e.nv.ops != null,
            };
            try e.graphs.run(e.s, key, ctx, struct {
                fn rec(c: Ctx) !void {
                    try c.eng.runSingleSlotLayers(c.slot, c.rows, c.ef, c.ec, c.taps, c.kv_only);
                }
            }.rec);
            return;
        }
        try e.runLayers(chains, total_rows, emit_from, emit_count, write_taps, kv_only_final_layer);
    }

    fn anyTree(chains: []const Chain) bool {
        return for (chains) |c| {
            if (c.parents != null) break true;
        } else false;
    }

    /// Stage each tree chain's row positions, its masks at its rows' offset and its base at its index.
    fn stageTrees(e: *Engine, chains: []const Chain, total_rows: usize) !void {
        if (e.tree_ops == null or total_rows > e.host_tree_masks.len or chains.len > e.host_tree_base.len) return error.BadWindow;
        const masks = e.host_tree_masks[0..total_rows];
        @memset(masks, 0);
        var off: usize = 0;
        for (chains, e.host_tree_base[0..chains.len]) |c, *base| {
            const n = c.tokens.len;
            if (c.parents) |p| {
                if (p.len != n) return error.BadWindow;
                try tree_mod.buildTreeMeta(c.p0, p, e.host_pos[off..][0..n], masks[off..][0..n]);
            }
            base.* = @intCast(c.p0);
            off += n;
        }
        try e.uploadAsync(e.sc.tree_masks, std.mem.sliceAsBytes(masks));
        try e.uploadAsync(e.sc.tree_base_dev, std.mem.sliceAsBytes(e.host_tree_base[0..chains.len]));
    }

    fn runSingleSlotLayers(e: *Engine, slot: usize, total_rows: usize, emit_from: usize, emit_count: usize, write_taps: bool, kv_only_final_layer: bool) !void {
        const dummy_chain = [_]Chain{.{ .slot = slot, .p0 = 0, .tokens = e.host_ids[0..total_rows] }};
        try e.runLayers(&dummy_chain, total_rows, emit_from, emit_count, write_taps, kv_only_final_layer);
    }

    pub fn launchAttention(e: *const Engine, rows: u32, q_ptr: u64, k_cache: u64, v_cache: u64, g_ptr: u64, a_ptr: u64, p_ptr: u64, kv_slots: u64, ring_win: u32, is_full: bool) !void {
        const tree: [2]u64 = if (e.active_tree) .{ e.sc.tree_masks, e.sc.tree_base_dev } else .{ 0, 0 };
        return e.launchAttentionOver(tree, rows, q_ptr, k_cache, v_cache, g_ptr, a_ptr, p_ptr, kv_slots, ring_win, is_full);
    }

    /// `tree`: the chain's own ancestor masks and base on the device (0, 0: it has no tree).
    pub fn launchAttentionOver(e: *const Engine, tree: [2]u64, rows: u32, q_ptr: u64, k_cache: u64, v_cache: u64, g_ptr: u64, a_ptr: u64, p_ptr: u64, kv_slots: u64, ring_win: u32, is_full: bool) !void {
        const cfg = &e.w.config;
        const dt = cfg.dtype;
        const sm_scale: f32 = cfg.smScaleF32();
        // NVFP4: prompt rows take one split so chunk cuts and resumed tails keep the same bits
        if (e.q4_ops) |q4_ops| {
            if (rows > 128 or (e.prompt_pass and e.nv.ops != null)) {
                if (dt == .bf16) {
                    const prompt = if (e.prompt_pass and tree[0] == 0) e.prefill_mma.select(ring_win) else null;
                    try q4_ops.launchGqaFlashMmaWith(prompt orelse q4_ops.gqa_flash_mma, e.s, rows, q_ptr, k_cache, v_cache, g_ptr, a_ptr, p_ptr, @intCast(cfg.heads), @intCast(cfg.kv_heads), kv_slots, ring_win, sm_scale);
                } else {
                    try q4_ops.launchGqaPrefillFlash(e.s, rows, q_ptr, k_cache, v_cache, g_ptr, a_ptr, p_ptr, @intCast(cfg.heads), @intCast(cfg.kv_heads), kv_slots, ring_win, sm_scale, dt);
                }
                return;
            }
            if (e.sc.part_o != 0 and e.max_batch_rows > 0) {
                const plan = splitKvPlan(e.w.exl3 != null, dt, rows, is_full);
                const chunk_cap: u32 = @intCast(@min(@as(usize, plan.chunk_rows), e.max_batch_rows));
                const q_row_bytes: u64 = @as(u64, cfg.heads * cfg.head_dim) * dt.byteSize();
                var off: u32 = 0;
                while (off < rows) {
                    const take: u32 = @min(chunk_cap, rows - off);
                    if (dt == .bf16) {
                        try q4_ops.launchGqaFlashMmaEx(e.s, take, q_ptr + @as(u64, off) * q_row_bytes, k_cache, v_cache, g_ptr + @as(u64, off) * q_row_bytes, a_ptr + @as(u64, off) * q_row_bytes, p_ptr + @as(u64, off) * @sizeOf(i64), tree[0], tree[1], e.sc.part_o, e.sc.part_m, e.sc.part_l, @intCast(cfg.heads), @intCast(cfg.kv_heads), kv_slots, ring_win, plan.splits, sm_scale);
                    } else {
                        try q4_ops.launchGqaSplitKvGated(e.s, take, q_ptr + @as(u64, off) * q_row_bytes, k_cache, v_cache, g_ptr + @as(u64, off) * q_row_bytes, a_ptr + @as(u64, off) * q_row_bytes, p_ptr + @as(u64, off) * @sizeOf(i64), e.sc.part_o, e.sc.part_m, e.sc.part_l, @intCast(cfg.heads), @intCast(cfg.kv_heads), kv_slots, ring_win, plan.splits, sm_scale, dt);
                    }
                    off += take;
                }
                return;
            }
        }
        try e.ops.launchGqaDecodeGated(e.s, rows, q_ptr, k_cache, v_cache, g_ptr, a_ptr, p_ptr, @intCast(cfg.heads), @intCast(cfg.kv_heads), kv_slots, ring_win, sm_scale, dt);
    }

    fn runLayers(e: *Engine, chains: []const Chain, total_rows: usize, emit_from: usize, emit_count: usize, write_taps: bool, kv_only_final_layer: bool) !void {
        if (e.w.q4 != null) return q4_fwd.run(e, chains, total_rows, emit_from, emit_count, write_taps, kv_only_final_layer);
        if (e.w.nvfp4 != null) return nv_fwd.run(e, chains, total_rows, emit_from, emit_count, write_taps, kv_only_final_layer);
        if (e.w.exl3 != null) return exl3_fwd.run(e, chains, total_rows, emit_from, emit_count, write_taps, kv_only_final_layer);
        try dense_fwd.run(e, chains, total_rows, emit_from, emit_count, write_taps, kv_only_final_layer);
    }

    pub fn applyVisionOverrides(e: *const Engine, chains: []const Chain) !void {
        const vis = e.active_vis orelse return;
        const vops = e.vis_ops orelse return error.BuiltWithoutKernels;
        try vis_mod.applyOverrides(vops, e.s, vis, chains, e.sc.residual, @intCast(e.w.config.hidden));
    }

    /// Execute one combined DFlash-2 draft + 16-row target verify round in a single CUDA Graph (1 sync/round!).
    pub fn speculativeRound(e: *Engine, slot: usize, pos0: u64, anchor_tok: u32, out_drafts: []u32, out_picks: []Pick) !usize {
        const dr = e.drafter orelse return error.NoDraftHead;
        if (e.nv.tp != null) return error.BadWindow; // no step tells --tp's other ranks of it
        const B: usize = dr.c.block_size;
        const B1: usize = B - 1;
        if (out_drafts.len < B1 or out_picks.len < B) return error.BadWindow;
        if (pos0 + @as(u64, B) > @as(u64, e.kv.plan.context)) return error.PastContext;

        dr.host_anchor[0] = anchor_tok;
        dr.host_pos0[0] = @intCast(pos0);
        try dr.d.check(dr.d.api.cuMemcpyHtoDAsync_v2(dr.anchor_dev, &dr.host_anchor, 4, e.s.handle), "cuMemcpyHtoDAsync");
        try dr.d.check(dr.d.api.cuMemcpyHtoDAsync_v2(dr.pos0_dev, &dr.host_pos0, 8, e.s.handle), "cuMemcpyHtoDAsync");

        const Ctx = struct { eng: *Engine, dr: *df2_mod.Drafter, slot: usize, b: usize };
        const ctx: Ctx = .{ .eng = e, .dr = dr, .slot = slot, .b = B };
        const key: graph_mod.Key = .{
            .slot = @intCast(slot),
            .rows = @intCast(B),
            .emit_from = 0,
            .emit_count = @intCast(B),
            .has_taps = true,
            .has_cvec = e.hasActiveCvec(),
            .combined_draft = true,
        };
        try e.graphs.run(e.s, key, ctx, struct {
            fn rec(c: Ctx) !void {
                try c.dr.encodeDraftBody(c.eng.s, c.eng.w, @intCast(c.slot), c.eng.sc.ids, c.eng.sc.positions);
                try c.eng.runSingleSlotLayers(c.slot, c.b, 0, c.b, true, false);
            }
        }.rec);

        try e.readPicks(out_picks[0..B]);
        try cuda.memory.download(e.d, dr.out_drafts, std.mem.sliceAsBytes(out_drafts[0..B1]));
        var acc: usize = 1;
        while (acc < B) : (acc += 1) {
            if (out_picks[acc - 1].nonfinite) return error.NonFiniteLogits;
            if (out_picks[acc - 1].token != out_drafts[acc - 1]) break;
        }
        if (out_picks[acc - 1].nonfinite) return error.NonFiniteLogits;
        // Commit accepted target taps to DFlash-2 context ring KV cache (positions already in sc.positions!).
        try dr.encodeContextUpdate(e.s, @intCast(slot), @intCast(acc), e.sc.positions);
        return acc;
    }

    /// Synchronize and download `out.len` greedy argmax picks (and non-finite flags) from the last forward.
    pub fn readPicks(e: *const Engine, out: []Pick) !void {
        if (out.len == 0) return;
        if (out.len > e.max_logit_rows) return error.BadWindow;
        try e.s.synchronize();
        var toks: [layout.max_logit_rows]u32 = undefined;
        var nfs: [layout.max_logit_rows]u32 = undefined;
        try cuda.memory.download(e.d, e.sc.pick_tokens, std.mem.sliceAsBytes(toks[0..out.len]));
        try cuda.memory.download(e.d, e.sc.pick_nonfinite, std.mem.sliceAsBytes(nfs[0..out.len]));
        for (out, 0..) |*dst, i| {
            dst.* = .{ .token = toks[i], .nonfinite = nfs[i] != 0 };
        }
    }

    /// Synchronize and download `rows` FP32 logit rows (`rows * vocab` floats) from the last forward.
    pub fn readLogits(e: *const Engine, rows: usize, dst: []f32) !void {
        if (rows == 0) return;
        if (rows > @min(e.max_logit_rows, e.logit_cap_rows) or dst.len < rows * e.w.config.vocab) return error.BadWindow;
        try e.s.synchronize();
        const count = rows * e.w.config.vocab;
        try cuda.memory.download(e.d, e.sc.logits, std.mem.sliceAsBytes(dst[0..count]));
    }

    /// Chunked prefill for one stream; updates DFlash-2 context KV if attached, emits final prompt token pick.
    pub fn prefill(e: *Engine, slot: usize, start_pos: u64, tokens: []const u32) !Pick {
        e.prompt_pass = true;
        defer e.prompt_pass = false;
        return prefill_mod.prefill(e, slot, start_pos, tokens, Pick);
    }

    /// Nodes an NVFP4 stream's draft walk may grow when `d` drafts are asked for (0: draft the chain instead).
    pub fn treeNodes(e: *const Engine, pos0: u64, d: usize, most: usize) usize {
        if (e.tree_ops == null or e.w.nvfp4 == null or e.nv.tp != null) return 0; // --tp's ranks replay chains
        // The NVFP4 lane runs a 16-row tile for any narrower window, so the walk fills it where rows and context allow.
        const room: usize = @intCast(@min(@as(u64, e.nv.rows), @as(u64, e.kv.plan.context) -| pos0) -| 1);
        const nodes = @min(most, room);
        return if (nodes < d) 0 else nodes;
    }

    /// Execute one 16-node DFlash-2 tree verify pass (graph-captured, 0-ULP bit-exact to serial).
    pub fn forwardTree(e: *Engine, slot: usize, base_pos: u64, tokens: []const u32, parents: []const i32) !void {
        const n = tokens.len;
        if (n == 0 or n > 16 or n != parents.len or slot >= e.kv.streams or !e.takesTrees() or (e.w.nvfp4 != null and n > e.max_logit_rows)) return error.BadWindow;
        if (base_pos + @as(u64, n) > @as(u64, e.kv.plan.context)) return error.PastContext;
        for (tokens) |tok| if (tok >= e.w.config.vocab) return error.InvalidConfig;
        try tree_mod.buildTreeMeta(base_pos, parents, e.host_pos[0..n], e.host_tree_masks[0..n]);
        @memcpy(e.host_ids[0..n], tokens);
        e.host_tree_base[0] = @intCast(base_pos);
        errdefer e.drain();
        try e.uploadAsync(e.sc.ids, std.mem.sliceAsBytes(e.host_ids[0..n]));
        try e.uploadAsync(e.sc.positions, std.mem.sliceAsBytes(e.host_pos[0..n]));
        try e.uploadAsync(e.sc.tree_masks, std.mem.sliceAsBytes(e.host_tree_masks[0..n]));
        try e.uploadAsync(e.sc.tree_base_dev, std.mem.sliceAsBytes(e.host_tree_base[0..1]));
        const write_taps = e.drafter != null and n <= e.drafter.?.max_ctx_rows;
        e.active_tree = true;
        defer e.active_tree = false;
        if (e.use_graphs) {
            const Ctx = struct { eng: *Engine, slot: usize, rows: usize, taps: bool };
            const key: graph_mod.Key = .{ .slot = @intCast(slot), .rows = @intCast(n), .emit_from = 0, .emit_count = @intCast(n), .has_taps = write_taps, .has_cvec = e.hasActiveCvec(), .is_tree = true };
            try e.graphs.run(e.s, key, Ctx{ .eng = e, .slot = slot, .rows = n, .taps = write_taps }, struct {
                fn rec(c: Ctx) !void {
                    try c.eng.runSingleSlotLayers(c.slot, c.rows, 0, c.rows, c.taps, false);
                }
            }.rec);
            return;
        }
        try e.runSingleSlotLayers(slot, n, 0, n, write_taps, false);
    }

    /// Compact a kept path's KV to slots [base_pos..], and its taps and positions to its window's first rows.
    pub fn compactTreePath(e: *Engine, slot: usize, base_pos: u64, row_off: usize, max_rows: usize, path: []const u32) !void {
        if (row_off > e.host_kept.len or max_rows > e.host_kept.len - row_off) return error.BadWindow;
        const nibs = try tree_mod.packPathNibbles(path, max_rows);
        if (!tree_mod.isContiguousPath(path)) {
            const tops = &(e.tree_ops orelse return error.BuiltWithoutKernels);
            const kv_elems: u32 = @intCast(e.w.config.kv_heads * e.w.config.head_dim);
            try tops.launchKvCompactPath(e.s, e.kv.stream_bufs[slot].ptr, e.sc.kv_layers, @intCast(e.w.config.layers), base_pos, nibs, @intCast(path.len), kv_elems);
            if (e.drafter) |dr| {
                const elems = dr.c.ntaps * dr.c.hidden;
                try tree_mod.launchTapsCompact(dr.df_ops.taps_compact, e.s, dr.taps_buf + @as(u64, row_off) * elems * @sizeOf(u16), nibs, @intCast(path.len), elems);
            }
        }
        const kept = e.host_kept[row_off..][0..path.len]; // another window's upload may still be reading its own
        for (kept, 0..) |*p, i| p.* = @intCast(base_pos + @as(u64, i));
        try e.uploadAsync(e.sc.positions + @as(u64, row_off) * @sizeOf(i64), std.mem.sliceAsBytes(kept));
    }

    /// Single-token autoregressive decode step for one stream.
    pub fn decodeStep(e: *Engine, slot: usize, pos: u64, token: u32) !Pick {
        try e.forwardChains(&.{.{ .slot = slot, .p0 = pos, .tokens = &.{token} }}, 0, 1);
        var pick: [1]Pick = undefined;
        try e.readPicks(&pick);
        if (pick[0].nonfinite) return error.NonFiniteLogits;
        return pick[0];
    }
};
