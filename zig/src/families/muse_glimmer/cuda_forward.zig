//! Muse-Glimmer-1.5-30B CUDA multi-layer forward, chunked prefill, and multi-stream decode execution engine.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kernels = @import("cuda_kernels.zig");
const linear = @import("cuda_linear.zig");
const weights = @import("cuda_weights.zig");
const kv_mod = @import("cuda_kv.zig");

const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;

/// One stream's contiguous token span in a forward call: KV slot, starting position, and token IDs.
pub const Chain = struct {
    slot: usize,
    p0: u64,
    tokens: []const u32,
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
};

/// Executes exact verbatim BF16/FP16 Muse-Glimmer-1.5-30B prefill and decode on CUDA.
pub const Engine = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    ops: *const kernels.Ops,
    w: *const weights.Weights,
    kv: *kv_mod.KvCache,
    lin: *linear.LinearRunner,
    max_batch_rows: usize,
    max_logit_rows: usize,
    host_ids: []u32,
    host_pos: []i64,
    sc: Scratch,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    scratch_bytes: u64 = 0,

    pub fn init(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        s: cuda.Stream,
        ops: *const kernels.Ops,
        w: *const weights.Weights,
        kv: *kv_mod.KvCache,
        lin: *linear.LinearRunner,
        max_batch_rows: usize,
    ) !Engine {
        if (max_batch_rows == 0 or max_batch_rows > kv.max_chunk_rows) return error.UnsupportedOption;
        const cfg = &w.config;
        const elem: usize = cfg.dtype.byteSize();
        const rows = max_batch_rows;
        const logit_rows = @min(rows, layout.max_logit_rows);
        const h = cfg.hidden;
        const q_dim = cfg.heads * cfg.head_dim;
        const kv_dim = cfg.kv_heads * cfg.head_dim;
        const inter = cfg.intermediate;
        const host_ids = try gpa.alloc(u32, rows);
        errdefer gpa.free(host_ids);
        const host_pos = try gpa.alloc(i64, rows);
        errdefer gpa.free(host_pos);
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
            .host_ids = host_ids,
            .host_pos = host_pos,
            .sc = undefined,
        };
        errdefer e.deinit();
        e.sc = .{
            .ids = try e.allocBuf(rows * @sizeOf(u32)),
            .positions = try e.allocBuf(rows * @sizeOf(i64)),
            .residual = try e.allocBuf(rows * h * @sizeOf(f32)),
            .normed = try e.allocBuf(rows * h * elem),
            .sublayer = try e.allocBuf(rows * h * elem),
            .q = try e.allocBuf(rows * q_dim * elem),
            .k = try e.allocBuf(rows * kv_dim * elem),
            .v = try e.allocBuf(rows * kv_dim * elem),
            .gate = try e.allocBuf(rows * q_dim * elem),
            .attn_out = try e.allocBuf(rows * q_dim * elem),
            .mlp_gate = try e.allocBuf(rows * inter * elem),
            .mlp_up = try e.allocBuf(rows * inter * elem),
            .mlp_act = try e.allocBuf(rows * inter * elem),
            .logits = try e.allocBuf(logit_rows * cfg.vocab * @sizeOf(f32)),
            .pick_tokens = try e.allocBuf(logit_rows * @sizeOf(u32)),
            .pick_nonfinite = try e.allocBuf(logit_rows * @sizeOf(u32)),
        };
        return e;
    }

    pub fn deinit(e: *Engine) void {
        for (e.buffers.items) |*b| b.free();
        e.buffers.deinit(e.gpa);
        e.gpa.free(e.host_ids);
        e.gpa.free(e.host_pos);
        e.* = undefined;
    }

    fn allocBuf(e: *Engine, bytes: usize) !u64 {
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

    /// Execute one batched forward pass over `chains`; optionally compute logits + argmax for `emit_count` rows.
    pub fn forwardChains(
        e: *Engine,
        chains: []const Chain,
        emit_from: usize,
        emit_count: usize,
    ) !void {
        if (chains.len == 0) return error.BadChain;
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
        try e.uploadAsync(e.sc.ids, std.mem.sliceAsBytes(host_ids));
        try e.uploadAsync(e.sc.positions, std.mem.sliceAsBytes(host_pos));
        try e.runLayers(chains, total_rows, emit_from, emit_count);
    }

    fn runLayers(
        e: *Engine,
        chains: []const Chain,
        total_rows: usize,
        emit_from: usize,
        emit_count: usize,
    ) !void {
        const cfg = &e.w.config;
        const dt = cfg.dtype;
        const elem: u64 = dt.byteSize();
        const rows_u32: u32 = @intCast(total_rows);
        const h: u32 = @intCast(cfg.hidden);
        const q_dim: u32 = @intCast(cfg.heads * cfg.head_dim);
        const kv_dim: u32 = @intCast(cfg.kv_heads * cfg.head_dim);
        const inter: u32 = @intCast(cfg.intermediate);
        const vocab: u32 = @intCast(cfg.vocab);
        const rms_eps: f32 = @floatCast(cfg.rms_norm_eps);
        const post_eps: f32 = @floatCast(cfg.post_norm_eps);
        const qk_scale: f32 = @floatCast(cfg.qk_scale_factor);
        const sm_scale: f32 = cfg.smScaleF32();
        const q_row_bytes: u64 = @as(u64, q_dim) * elem;
        const kv_row_bytes: u64 = @as(u64, kv_dim) * elem;
        const h_row_bytes: u64 = @as(u64, h) * elem;

        try e.ops.launchEmbed(e.s, rows_u32, e.w.embed_tokens, e.sc.ids, e.sc.residual, h, vocab, rms_eps, dt);
        try e.ops.launchCenteredRmsNorm(
            e.s,
            rows_u32,
            e.sc.residual,
            true,
            e.w.layers[0].input_layernorm,
            e.sc.normed,
            h,
            rms_eps,
            dt,
        );

        for (e.w.layers, 0..) |ly, li| {
            try e.lin.project(e.s, rows_u32, e.sc.normed, ly.q_proj, e.sc.q, q_dim, h, false);
            try e.lin.project(e.s, rows_u32, e.sc.normed, ly.k_proj, e.sc.k, kv_dim, h, false);
            try e.lin.project(e.s, rows_u32, e.sc.normed, ly.v_proj, e.sc.v, kv_dim, h, false);
            try e.lin.project(e.s, rows_u32, e.sc.normed, ly.gate_proj, e.sc.gate, q_dim, h, false);

            const kv_slots = e.kv.slotsForLayer(li);
            const ring_win = e.kv.ringWindowForLayer(li);
            const theta = if (cfg.isFull(li)) 0.0 else cfg.layer_theta[li];
            var row_off: u64 = 0;
            for (chains) |c| {
                const c_rows: u32 = @intCast(c.tokens.len);
                const k_cache = e.kv.kPtr(c.slot, li);
                const v_cache = e.kv.vPtr(c.slot, li);
                const q_ptr = e.sc.q + row_off * q_row_bytes;
                const k_ptr = e.sc.k + row_off * kv_row_bytes;
                const v_ptr = e.sc.v + row_off * kv_row_bytes;
                const g_ptr = e.sc.gate + row_off * q_row_bytes;
                const a_ptr = e.sc.attn_out + row_off * q_row_bytes;
                const p_ptr = e.sc.positions + row_off * @sizeOf(i64);
                try e.ops.launchRopeKvWrite(
                    e.s,
                    c_rows,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    k_cache,
                    v_cache,
                    p_ptr,
                    @intCast(cfg.heads),
                    @intCast(cfg.kv_heads),
                    @intCast(cfg.head_dim),
                    kv_slots,
                    ring_win,
                    theta,
                    qk_scale,
                    rms_eps,
                    dt,
                );
                try e.ops.launchGqaDecodeGated(
                    e.s,
                    c_rows,
                    q_ptr,
                    k_cache,
                    v_cache,
                    g_ptr,
                    a_ptr,
                    p_ptr,
                    @intCast(cfg.heads),
                    @intCast(cfg.kv_heads),
                    kv_slots,
                    ring_win,
                    sm_scale,
                    dt,
                );
                row_off += c_rows;
            }

            try e.lin.project(e.s, rows_u32, e.sc.attn_out, ly.o_proj, e.sc.sublayer, h, q_dim, false);
            try e.ops.launchPostNormResidual(
                e.s,
                rows_u32,
                e.sc.residual,
                e.sc.sublayer,
                ly.post_attention_layernorm,
                ly.pre_feedforward_layernorm,
                e.sc.normed,
                h,
                post_eps,
                rms_eps,
                true,
                dt,
            );
            try e.lin.project(e.s, rows_u32, e.sc.normed, ly.mlp_gate_proj, e.sc.mlp_gate, inter, h, false);
            try e.lin.project(e.s, rows_u32, e.sc.normed, ly.mlp_up_proj, e.sc.mlp_up, inter, h, false);
            try e.ops.launchSwiglu(e.s, e.sc.mlp_gate, e.sc.mlp_up, e.sc.mlp_act, @as(u64, total_rows) * inter, dt);
            try e.lin.project(e.s, rows_u32, e.sc.mlp_act, ly.mlp_down_proj, e.sc.sublayer, h, inter, false);

            const is_last = (li + 1 == e.w.layers.len);
            const next_w = if (is_last) e.w.final_norm else e.w.layers[li + 1].input_layernorm;
            try e.ops.launchPostNormResidual(
                e.s,
                rows_u32,
                e.sc.residual,
                e.sc.sublayer,
                ly.post_feedforward_layernorm,
                next_w,
                e.sc.normed,
                h,
                post_eps,
                rms_eps,
                !is_last,
                dt,
            );
        }

        if (emit_count == 0) return;
        const emit_u32: u32 = @intCast(emit_count);
        const head_in = e.sc.normed + @as(u64, emit_from) * h_row_bytes;
        try e.lin.project(e.s, emit_u32, head_in, e.w.lm_head, e.sc.logits, vocab, h, true);
        try e.ops.launchLogitSoftcap(
            e.s,
            e.sc.logits,
            @as(u64, emit_count) * vocab,
            @floatCast(cfg.output_multiplier),
            @floatCast(cfg.final_logit_softcapping),
        );
        try e.ops.launchArgmaxF32(e.s, emit_u32, e.sc.logits, e.sc.pick_tokens, e.sc.pick_nonfinite, vocab);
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
        if (rows > e.max_logit_rows or dst.len < rows * e.w.config.vocab) return error.BadWindow;
        try e.s.synchronize();
        const count = rows * e.w.config.vocab;
        try cuda.memory.download(e.d, e.sc.logits, std.mem.sliceAsBytes(dst[0..count]));
    }

    /// Chunked prefill for one stream; emits logits and greedy argmax for the final prompt token.
    pub fn prefill(e: *Engine, slot: usize, start_pos: u64, tokens: []const u32) !Pick {
        if (tokens.len == 0) return error.BadChain;
        var at: usize = 0;
        while (at < tokens.len) {
            const take = @min(e.max_batch_rows, tokens.len - at);
            const is_last = (at + take == tokens.len);
            try e.forwardChains(
                &.{.{ .slot = slot, .p0 = start_pos + @as(u64, at), .tokens = tokens[at..][0..take] }},
                if (is_last) take - 1 else 0,
                @intFromBool(is_last),
            );
            at += take;
        }
        var pick: [1]Pick = undefined;
        try e.readPicks(&pick);
        if (pick[0].nonfinite) return error.NonFiniteLogits;
        return pick[0];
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
