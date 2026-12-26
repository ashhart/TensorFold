//! Muse Glimmer's BF16 and FP16 pass: the family's mega_dispatch round, one engine call for each span of it.
const std = @import("std");
const mega = @import("mega_dispatch");
const fwd = @import("cuda_forward.zig");

const Engine = fwd.Engine;
const Chain = fwd.Chain;

/// The post-norm residual norms the next block's input too, and a chain attends right after its own store.
const fusions = [_]mega.Fusion{ &.{ .write, .read }, &.{ .positions, .attend } };

/// The passes an engine makes, laid out once when it starts and run for every token.
pub const Rounds = struct {
    steps: []const mega.Step,
    /// To the picked tokens.
    picks: mega.Plan,
    /// To the final norm, when no row wants logits.
    residual: mega.Plan,
    /// To the last layer's keys and values, when nothing reads its residual.
    keys: mega.Plan,

    pub fn init(gpa: std.mem.Allocator, layers: usize) !Rounds {
        if (layers == 0) return error.InvalidConfig;
        const blocks = try gpa.alloc(mega.Block, 2 * layers);
        defer gpa.free(blocks);
        for (0..layers) |i| {
            blocks[2 * i] = .{ .part = .attention, .layer = @intCast(i) };
            blocks[2 * i + 1] = .{ .part = .dense, .layer = @intCast(i) };
        }
        const steps = try mega.round(gpa, mega.programs.muse_glimmer, blocks, &.{ .head, .greedy });
        errdefer gpa.free(steps);
        const residual = mega.through(steps, .{ .part = .close, .role = .read }).?;
        const keys = mega.through(steps, .{ .part = .attention, .role = .positions, .layer = @intCast(layers - 1) }).?;
        var picks = try mega.Plan.init(gpa, steps, &fusions);
        errdefer picks.deinit(gpa);
        var no_logits = try mega.Plan.init(gpa, residual, &fusions);
        errdefer no_logits.deinit(gpa);
        return .{ .steps = steps, .picks = picks, .residual = no_logits, .keys = try mega.Plan.init(gpa, keys, &fusions) };
    }

    pub fn deinit(r: *Rounds, gpa: std.mem.Allocator) void {
        r.keys.deinit(gpa);
        r.residual.deinit(gpa);
        r.picks.deinit(gpa);
        gpa.free(r.steps);
        r.* = undefined;
    }
};

pub fn run(e: *const Engine, chains: []const Chain, total_rows: usize, emit_from: usize, emit_count: usize, write_taps: bool, kv_only_final_layer: bool) !void {
    const rounds = e.rounds.?;
    const plan = if (kv_only_final_layer) rounds.keys else if (emit_count == 0) rounds.residual else rounds.picks;
    try plan.run(Pass{
        .e = e,
        .chains = chains,
        .rows = @intCast(total_rows),
        .emit_from = emit_from,
        .emit = @intCast(emit_count),
        .write_taps = write_taps,
    });
}

/// One pass over rows already on the device.
const Pass = struct {
    e: *const Engine,
    chains: []const Chain,
    rows: u32,
    emit_from: usize,
    emit: u32,
    write_taps: bool,

    pub fn launch(p: Pass, span: []const mega.Step) !void {
        const e = p.e;
        const cfg = &e.w.config;
        const dt = cfg.dtype;
        const h: u32 = @intCast(cfg.hidden);
        const q_dim: u32 = @intCast(cfg.heads * cfg.head_dim);
        const kv_dim: u32 = @intCast(cfg.kv_heads * cfg.head_dim);
        const inter: u32 = @intCast(cfg.intermediate);
        const vocab: u32 = @intCast(cfg.vocab);
        const rms_eps: f32 = @floatCast(cfg.rms_norm_eps);
        const ly = e.w.layers[span[0].layer];
        switch (span[0].role) {
            .embed => {
                try e.ops.launchEmbed(e.s, p.rows, e.w.embed_tokens, e.sc.ids, e.sc.residual, h, vocab, rms_eps, dt);
                try e.applyVisionOverrides(p.chains);
            },
            .read => {
                const norm = p.normOf(span[0]);
                try e.ops.launchRmsNorm(e.s, p.rows, e.sc.residual, true, norm.w, e.sc.normed, h, rms_eps, norm.centered, dt);
            },
            .qkv => {
                try e.lin.project(e.s, p.rows, e.sc.normed, ly.q_proj, e.sc.q, q_dim, h, false);
                try e.lin.project(e.s, p.rows, e.sc.normed, ly.k_proj, e.sc.k, kv_dim, h, false);
                try e.lin.project(e.s, p.rows, e.sc.normed, ly.v_proj, e.sc.v, kv_dim, h, false);
                try e.lin.project(e.s, p.rows, e.sc.normed, ly.gate_proj, e.sc.gate, q_dim, h, false);
            },
            .positions => try p.attention(span),
            .project_out => try e.lin.project(e.s, p.rows, e.sc.attn_out, ly.o_proj, e.sc.sublayer, h, q_dim, false),
            .gate_up => {
                try e.lin.project(e.s, p.rows, e.sc.normed, ly.mlp_gate_proj, e.sc.mlp_gate, inter, h, false);
                try e.lin.project(e.s, p.rows, e.sc.normed, ly.mlp_up_proj, e.sc.mlp_up, inter, h, false);
            },
            .act => try e.ops.launchSwiglu(e.s, e.sc.mlp_gate, e.sc.mlp_up, e.sc.mlp_act, @as(u64, p.rows) * inter, dt),
            .down => try e.lin.project(e.s, p.rows, e.sc.mlp_act, ly.mlp_down_proj, e.sc.sublayer, h, inter, false),
            .write => try p.write(span[0], span[1]),
            .head => {
                const head_in = e.sc.normed + @as(u64, p.emit_from) * h * dt.byteSize();
                try e.lin.project(e.s, p.emit, head_in, e.w.lm_head, e.sc.logits, vocab, h, true);
                try e.ops.launchLogitSoftcap(e.s, e.sc.logits, @as(u64, p.emit) * vocab, @floatCast(cfg.output_multiplier), @floatCast(cfg.final_logit_softcapping));
            },
            .greedy => try e.ops.launchArgmaxF32(e.s, p.emit, e.sc.logits, e.sc.pick_tokens, e.sc.pick_nonfinite, vocab),
            else => return error.UnsupportedStep,
        }
    }

    /// Each chain stores its keys and values and attends to them, unless the pass ends at the store.
    fn attention(p: Pass, span: []const mega.Step) !void {
        const e = p.e;
        const cfg = &e.w.config;
        const dt = cfg.dtype;
        const li: usize = span[0].layer;
        const kv_slots = e.kv.slotsForLayer(li);
        const ring_win = e.kv.ringWindowForLayer(li);
        const is_full = cfg.isFull(li);
        const theta = if (is_full) 0.0 else cfg.layer_theta[li];
        const q_row_bytes: u64 = @as(u64, cfg.heads * cfg.head_dim) * dt.byteSize();
        const kv_row_bytes: u64 = @as(u64, cfg.kv_heads * cfg.head_dim) * dt.byteSize();
        var row_off: u64 = 0;
        for (p.chains) |c| {
            const c_rows: u32 = @intCast(c.tokens.len);
            const k_cache = e.kv.kPtr(c.slot, li);
            const v_cache = e.kv.vPtr(c.slot, li);
            const q_ptr = e.sc.q + row_off * q_row_bytes;
            const k_ptr = e.sc.k + row_off * kv_row_bytes;
            const v_ptr = e.sc.v + row_off * kv_row_bytes;
            const g_ptr = e.sc.gate + row_off * q_row_bytes;
            const a_ptr = e.sc.attn_out + row_off * q_row_bytes;
            const p_ptr = e.sc.positions + row_off * @sizeOf(i64);
            try e.ops.launchRopeKvWrite(e.s, c_rows, q_ptr, k_ptr, v_ptr, k_cache, v_cache, p_ptr, @intCast(cfg.heads), @intCast(cfg.kv_heads), @intCast(cfg.head_dim), kv_slots, ring_win, theta, @floatCast(cfg.qk_scale_factor), @floatCast(cfg.rms_norm_eps), dt);
            if (span.len > 1) try e.launchAttention(c_rows, q_ptr, k_cache, v_cache, g_ptr, a_ptr, p_ptr, kv_slots, ring_win, is_full);
            row_off += c_rows;
        }
    }

    /// A block's post-norm residual, and the norm the next step reads it through.
    fn write(p: Pass, step: mega.Step, next: mega.Step) !void {
        const e = p.e;
        const cfg = &e.w.config;
        const dt = cfg.dtype;
        const h: u32 = @intCast(cfg.hidden);
        const rms_eps: f32 = @floatCast(cfg.rms_norm_eps);
        const post_eps: f32 = @floatCast(cfg.post_norm_eps);
        const li: usize = step.layer;
        const ly = e.w.layers[li];
        const norm = p.normOf(next);
        if (step.part == .attention) return e.ops.launchPostNormResidual(e.s, p.rows, e.sc.residual, e.sc.sublayer, ly.post_attention_layernorm, norm.w, e.sc.normed, h, post_eps, rms_eps, norm.centered, dt);
        if (e.q4_ops) |q4_ops| {
            const cv_ptr: u64 = if (e.cvec) |cv| cv.dirPtr(li) else 0;
            const cv_scale: f32 = if (e.cvec) |cv| cv.scale else 0.0;
            var tap_ptr: u64 = 0;
            var ntaps: u32 = 0;
            var tap_idx: i32 = -1;
            if (e.drafter) |dr| if (p.rows <= dr.max_ctx_rows) if (dr.c.tapIndexOf(li)) |ti| {
                if (p.write_taps) tap_ptr = dr.taps_buf;
                ntaps = dr.c.ntaps;
                tap_idx = ti;
            };
            // Suppressing stores must retain the fused update and residual rounding of a tapped layer.
            if (cv_ptr != 0 or tap_idx >= 0) return q4_ops.launchPostNormResidualFused(e.s, p.rows, e.sc.residual, e.sc.sublayer, ly.post_feedforward_layernorm, cv_ptr, cv_scale, tap_ptr, ntaps, tap_idx, norm.w, e.sc.normed, h, post_eps, rms_eps, norm.centered, dt);
        }
        return e.ops.launchPostNormResidual(e.s, p.rows, e.sc.residual, e.sc.sublayer, ly.post_feedforward_layernorm, norm.w, e.sc.normed, h, post_eps, rms_eps, norm.centered, dt);
    }

    /// The weights a step norms the residual with. Layer norms are stored less one, the final norm is not.
    fn normOf(p: Pass, read: mega.Step) struct { w: u64, centered: bool } {
        const w = p.e.w;
        return switch (read.part) {
            .attention => .{ .w = w.layers[read.layer].input_layernorm, .centered = true },
            .dense => .{ .w = w.layers[read.layer].pre_feedforward_layernorm, .centered = true },
            else => .{ .w = w.final_norm, .centered = false },
        };
    }
};

test "a pass that wants no logits stops at the final norm, and one that wants no residual at the last store" {
    var rounds = try Rounds.init(std.testing.allocator, 3);
    defer rounds.deinit(std.testing.allocator);
    const full = rounds.picks;
    try std.testing.expectEqual(1 + 3 * 11 + 3, full.steps.len);
    try std.testing.expectEqual(full.steps.len - 3 * 3, full.spans.len);
    try std.testing.expectEqual(full.steps.len - 2, rounds.residual.steps.len);
    try std.testing.expectEqual(full.spans.len - 2, rounds.residual.spans.len);
    try std.testing.expectEqual(1 + 2 * 11 + 3, rounds.keys.steps.len);
    try std.testing.expectEqual(1, rounds.keys.spans[rounds.keys.spans.len - 1]);
    try std.testing.expectError(error.InvalidConfig, Rounds.init(std.testing.allocator, 0));
}

fn roundTrip(gpa: std.mem.Allocator) !void {
    var rounds = try Rounds.init(gpa, 2);
    rounds.deinit(gpa);
}

test "an engine that cannot get memory for its rounds keeps none of it" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, roundTrip, .{});
}
