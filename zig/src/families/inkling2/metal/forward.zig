//! Mini's whole 48-visit forward, encoded entirely on Metal for prompt chunks and decode.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const metal_reset = @import("reset.zig");
const forward_experts = @import("forward_experts.zig");
const forward_attention = @import("forward_attention.zig");
const forward_dispatch = @import("forward_dispatch.zig");
pub const runtime = forward_dispatch.runtime;
pub const copyBf16 = forward_dispatch.copyBf16;
const loop = @import("loop.zig");
const attention_dense = @import("forward_attention_dense.zig");
const affine4 = @import("affine4.zig");
const tree = @import("tree.zig");
const conv = @import("forward_conv.zig");
const state = @import("state.zig");
const sample = @import("sample.zig");
const model_file = @import("model.zig");
const explain = @import("explain.zig");
const prof = @import("profile.zig");
const visit_impl = @import("forward_visit.zig");
const Model = model_file.Model;
const commit = @import("commit.zig");
const projection = @import("forward_projection.zig");
pub const DenseArgs = projection.DenseArgs;
pub const DenseStep = projection.DenseStep;
pub const denseStep = projection.denseStep;
pub const dense = projection.dense;
pub const encodeDense = projection.encodeDense;
const encodeProjection = projection.encodeProjection;
pub const VisitProjection = projection.VisitProjection;
pub const encodeVisitProjections = projection.encodeVisitProjections;

pub const Ref = state.Ref;
pub const RowMeta = attention.RowMeta;
pub const Draw = sample.Draw;
pub const DrawMode = sample.DrawMode;
pub const drawMode = sample.drawMode;
pub const Segment = struct { cache: *state.Cache, rows: usize, parents: ?[]const i32 = null };
pub const fusedConv = forward_attention.fusedConv;
pub const postConv = forward_attention.postConv;
pub const convInputsForAttention = forward_attention.convInputsForAttention;
pub const SegMeta = struct { is_tree: bool = false, max_depth: u32 = 0 };
/// The BF16 rows [off, off + rows * hidden * 2) of `buf` replace the normed embeddings of chunk rows [row, row + rows).
pub const ImageRows = struct { row: u32, rows: u32, buf: mtl.Buffer, off: usize = 0 };
pub const Options = struct {
    all: bool = false,
    prompt: bool = false,
    decode: bool = false,
    logits: bool = true,
    ids: ?Ref = null,
    meta: ?attention.RowMeta = null,
    draw: ?Draw = null,
    draws: []const ?Draw = &.{},
    flight: ?*commit.Set(mtl) = null,
    taps: ?state.Ref = null,
    images: []const ImageRows = &.{},
    profile: ?*prof.Profiler = null,

    // Verify sets all, queue sets decode. A queued prompt tail may set neither, even when it is one row.
    fn parallelRanks(o: *const Options, rows: usize, tensor_units: bool) bool {
        return rows == 1 and tensor_units and !o.prompt and (o.decode or o.all);
    }
};

test "only one-row M5 decode and verify spread gate ranks across two SIMD groups" {
    const verify: Options = .{ .all = true };
    const queue: Options = .{ .decode = true };
    const prompt: Options = .{ .prompt = true };
    const chunk: Options = .{};
    try std.testing.expect(verify.parallelRanks(1, true));
    try std.testing.expect(queue.parallelRanks(1, true));
    try std.testing.expect(!verify.parallelRanks(1, false));
    try std.testing.expect(!verify.parallelRanks(2, true));
    try std.testing.expect(!prompt.parallelRanks(1, true));
    try std.testing.expect(!chunk.parallelRanks(1, true));
}

pub const FinalPlan = @import("forward_final.zig").Plan;
pub const finalPlan = @import("forward_final.zig").plan;

const NormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 };

pub fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}
pub fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}
pub fn row(buf: mtl.Buffer, i: usize, row_bytes: usize) Ref {
    return at(buf, i * row_bytes);
}
pub fn a(x_: Ref) attention.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}
pub fn l(x_: Ref) loop.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}
pub fn arRow(s: *state.Scratch, role: usize, rows: usize, i: usize, gated: bool) Ref {
    return at(if (gated) s.gated else s.ar, (role * rows + i) * state.hidden * 4);
}
pub fn messageRow(s: *state.Scratch, core: usize, role: usize, i: usize) Ref {
    return at(s.messages, ((i * state.message_entries + core * 4 + role) * state.hidden) * 4);
}

/// Only the original M5 model loads this pipeline. A chain supplied as parents is still a parented window.
fn verifyGates(m: *const Model, segments: []const Segment, rows: usize, options: Options) bool {
    return rows >= loop.mma_rows and rows <= 16 and options.all and !options.prompt and !options.decode and
        segments.len == 1 and segments[0].parents == null and segments[0].cache.pending == rows and
        m.loop.gates_verify != null and !m.serial_chains;
}

/// One controller over every row: m's rows are a token's message entries apart; the bits equal per-row `loop.gates`.
pub fn gates(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, h: Ref, msg: Ref, c: model_file.Controller, out: Ref, rows: usize, single_rank: bool, verify: bool) !void {
    const stride: u32 = state.message_entries * state.hidden;
    switch (explain.reportGate(rows, m.loop.gates_mma != null, verify)) {
        .verify => return loop.gatesVerify(&m.loop, e, l(h), l(msg), l(r(c.down)), l(r(c.forget)), l(r(c.gain)), l(out), @intCast(rows)),
        .mma => return loop.gatesRows(&m.loop, e, l(h), l(msg), stride, l(r(c.down)), l(r(c.forget)), l(r(c.gain)), l(out), @intCast(rows)),
        .scalar => {
            loop.encodeGates(mtl.ComputeEncoder, &m.loop, e, l(h), l(msg), l(r(c.down)), l(r(c.forget)), l(r(c.gain)), l(out), 1, single_rank);
            return;
        },
        .split => {},
    }
    loop.gatesSplit(&m.loop, e, l(h), l(msg), stride, l(r(c.down)), l(r(c.forget)), l(r(c.gain)), l(out), l(at(s.gate_norm, 0)), l(at(s.gate_zeta, 0)), @intCast(rows));
}

pub fn captureTap(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, rows: usize, channel: usize) void {
    std.debug.assert(channel < state.feature_taps);
    runtime(m, e, .capture_tap, &.{ from, to }, rows * state.hidden, channel);
}
pub fn widen(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .widen, &.{ from, to }, count, 0);
}

pub fn norm(m: *const Model, e: mtl.ComputeEncoder, input: Ref, weight: ck.Tensor, out: Ref, rows: usize) void {
    e.setPipeline(m.norm);
    e.setBuffer(input.buf, input.off, 0);
    e.setBuffer(weight.buffer, weight.offset, 1);
    e.setValue(NormArgs{ .rows = @intCast(rows), .width = state.hidden, .eps = 1e-6 }, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn projectBf16(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    encodeProjection(mtl.ComputeEncoder, m, e, weight, input, out, rows);
}

/// A visit's projection: `affine4`, or for BF16 `dense`, simdgroup matrices, or register-tiled bf16 on M5+.
pub fn project(m: *const Model, e: mtl.ComputeEncoder, weight: model_file.DenseWeight, input: Ref, out: Ref, rows: usize) void {
    switch (weight) {
        .bf16 => |t| projectBf16(m, e, t, input, out, rows),
        .affine4 => |q| affine4.dense(&(m.affine4 orelse unreachable), e, input, q, out, @intCast(rows)),
    }
}

pub fn projectPrompt(m: *const Model, e: mtl.ComputeEncoder, prompt: bool, weight: model_file.DenseWeight, input: Ref, out: Ref, rows: usize) !void {
    switch (weight) {
        .bf16 => |t| {
            const k = t.shape[t.rank - 1];
            if (prompt and m.experts.units != null and t.dtype == .bf16 and (k == 2304 or k == 3072)) {
                return experts.denseUnits(&m.experts, e, x(input), x(r(t)), x(out), @intCast(rows), @intCast(t.shape[t.rank - 2]), @intCast(k));
            }
            projectBf16(m, e, t, input, out, rows);
        },
        .affine4 => project(m, e, weight, input, out, rows),
    }
}

pub fn canPreFuse(v: *const layer_plan.Visit) bool {
    return v.layer != 0 and !(v.pass > 1 and v.layer == 6);
}

pub fn canPreFuseNorm(plan: *const layer_plan.Plan, v: *const layer_plan.Visit) bool {
    return canPreFuse(v) and !v.hasMessages() and plan.at(v.layer).kind == .local;
}
pub fn bankAndReset(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, rows: usize) void {
    // The second completed block of the previous pass is B12; its final p is P18.
    if (m.batch_reset) metal_reset.copyBF16Rows(m, e, at(s.blocks, 2 * state.hidden * 2), at(s.bank0, 0), rows) else for (0..rows) |i| {
        copyBf16(m, e, at(s.blocks, (i * state.block_slots + 2) * state.hidden * 2), row(s.bank0, i, state.hidden * 2), state.hidden);
    }
    copyBf16(m, e, at(s.p, 0), at(s.bank1, 0), rows * state.hidden);
    e.barrier();
    loop.crossPassMessageAttention(&m.loop, e, l(at(s.bank0, 0)), l(at(s.bank1, 0)), l(r(m.weights.cross_queries)), l(r(m.weights.cross_kv_queries)), l(at(s.messages, 0)), @intCast(rows));
    // The prelude p is restored, but every visit's KV and convolution state remains live.
    copyBf16(m, e, at(s.prelude, 0), at(s.p, 0), rows * state.hidden);
    e.barrier();
}

pub fn prepareAttentionInputs(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, rows: usize, pre_fused: bool, pre_fused_norm: bool, single_rank: bool, verify: bool) !void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    if (v.layer == 0) {
        glue.normBf16(&m.glue, e, at(s.p, 0), r(w.attn.q_norm), at(s.q_norm, 0), @intCast(rows));
        return;
    }
    if (pre_fused_norm) return;
    if (!pre_fused) {
        metal_reset.cachedAttention(m, e, s, v, rows);
        e.barrier();
    }
    if (v.hasMessages()) {
        const controllers = w.controllers.?;
        const core = v.layer - 6;
        var roles: [3]loop.Gate = undefined;
        for (&roles, 0..) |*g, role| {
            const c = controllers[role];
            const source_role = if (lp.kind == .local) 0 else role;
            g.* = .{ .h = l(arRow(s, source_role, rows, 0, false)), .m = l(messageRow(s, core, role, 0)), .down = l(r(c.down)), .forget = l(r(c.forget)), .gain = l(r(c.gain)), .out = l(arRow(s, role, rows, 0, true)) };
        }
        if (rows == 1 and m.fewer_launches) {
            loop.gatesDecode(&m.loop, e, &roles, true);
        } else if (rows == 1 or verify or (m.loop.gates_mma != null and rows >= loop.mma_rows)) {
            for (controllers[0..3], 0..) |c, role| try gates(m, e, s, arRow(s, if (lp.kind == .local) 0 else role, rows, 0, false), messageRow(s, core, role, 0), c, arRow(s, role, rows, 0, true), rows, single_rank, verify);
        } else {
            explain.reportRoles(rows, roles.len);
            loop.gatesEach(&m.loop, e, &roles, @intCast(rows), state.message_entries * state.hidden);
        }
        e.barrier();
    }
    const gated = v.hasMessages();
    // An ungated local visit has exactly one AR result and one norm result; Q/K/V alias.
    if (!gated and lp.kind == .local) {
        norm(m, e, arRow(s, 0, rows, 0, false), w.attn.q_norm, at(s.q_norm, 0), rows);
    } else {
        norm(m, e, arRow(s, 0, rows, 0, gated), w.attn.q_norm, at(s.q_norm, 0), rows);
        norm(m, e, arRow(s, 1, rows, 0, gated), w.attn.k_norm, at(s.k_norm, 0), rows);
        norm(m, e, arRow(s, 2, rows, 0, gated), w.attn.v_norm, at(s.v_norm, 0), rows);
    }
}

fn commitFullHistories(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, segments: []const Segment, meta: []const SegMeta) void {
    if (fusedConv(segments, meta)) {
        for (segments) |seg| if (seg.cache.pending != null) conv.commitHistories(m, e, seg.cache, seg.rows);
    } else for (segments) |seg| for (0..state.visit_slots) |slot| for (0..state.conv_states) |cs| copyBf16(m, e, forward_attention.staged(s, seg.cache, seg.rows, slot, cs, seg.rows), seg.cache.history(slot, cs), 3 * state.convWidth(cs));
}

pub fn run(m: *const Model, s: *state.Scratch, cache: *state.Cache, ids: []const u32, options: Options) !void {
    return runShared(m, s, &.{.{ .cache = cache, .rows = ids.len }}, ids, options);
}

/// Image rows ride one segment's chunk, fit their buffer, and replace only placeholder tokens.
fn checkImages(m: *const Model, ids: []const u32, segments: usize, options: Options) !void {
    if (options.images.len == 0) return;
    if (segments != 1 or options.ids != null) return error.Inkling2ImageRows;
    for (options.images) |im| {
        const end = @as(usize, im.row) + im.rows;
        if (im.rows == 0 or end > ids.len or im.off + @as(usize, im.rows) * state.hidden * 2 > im.buf.length()) return error.Inkling2ImageRows;
        for (ids[im.row..end]) |id| if (id != m.config.image_token) return error.Inkling2ImageRows;
    }
}

pub fn runShared(m: *const Model, s: *state.Scratch, segments: []const Segment, ids: []const u32, options: Options) !void {
    if (comptime @import("builtin").is_test and @hasDecl(mtl, "recordForward")) return mtl.recordForward(m, s, segments, ids, options, sample.encodeForwardDraw);
    const rows = ids.len;
    if (!options.logits and (options.all or options.draw != null or options.draws.len > 0)) return error.Inkling2SkippedLogits;
    if (rows == 0 or rows > s.rows or segments.len == 0 or segments.len > state.max_segments) return error.Inkling2RowsExceeded;
    // A segment wider than a window stages in the scratch from row 0, so it must be the pass's only one.
    if (segments.len != 1) for (segments) |seg| if (seg.rows > state.window_rows) return error.Inkling2StagedSegments;
    if ((options.all and rows > state.batch_rows) or (!options.all and segments.len != 1)) return error.Inkling2RowsExceeded;
    const final = try sample.validatedFinalPlan(finalPlan(rows, options.all, options.taps != null), options.meta != null and (segments.len != 1 or rows != 1 or segments[0].parents != null), options.draw, options.draws, options.all, segments.len);
    var seg_meta: [state.max_segments]SegMeta = undefined;
    var total: usize = 0;
    var base: usize = 0;
    for (segments, 0..) |seg, si| {
        if (seg.rows == 0 or seg.rows > state.max_rows or seg.cache.len + seg.rows > seg.cache.capacity) return error.Inkling2ContextFull;
        if (seg.rows > state.window_rows and seg.cache.pending != null) return error.Inkling2CacheTransaction;
        if (seg.cache.pending) |pending| if (pending != seg.rows) return error.Inkling2CacheTransaction;
        total += seg.rows;
        if (seg.parents) |ps| {
            if (ps.len != seg.rows or seg.rows > state.window_rows) return error.Inkling2RowsExceeded;
            var depths: [state.window_rows]u32 = undefined;
            try state.validateParents(ps, depths[0..seg.rows]);
            const is_tree = !state.isChain(ps);
            var max_depth: u32 = 0;
            for (0..seg.rows) |i| {
                const d = if (is_tree) depths[i] else @as(u32, @intCast(i));
                max_depth = @max(max_depth, d);
                s.pos.slice(i32, rows)[base + i] = @intCast(seg.cache.len + d);
                s.seg_of.slice(i32, rows)[base + i] = @intCast(si);
            }
            seg_meta[si] = .{ .is_tree = is_tree, .max_depth = max_depth };
            if (is_tree) {
                if (rows > state.batch_rows) return error.Inkling2RowsExceeded;
                state.buildConvSrc(ps, s.conv_src.slice(u32, rows * 4)[base * 4 ..][0 .. seg.rows * 4]);
                state.buildTreePaths(ps, depths[0..seg.rows], s.tree_paths.slice(u32, rows * state.window_rows)[base * state.window_rows ..][0 .. seg.rows * state.window_rows]);
            }
            s.segs.slice(ap.Seg, state.max_segments)[si] = .{ .row0 = 0, .n = @intCast(seg.rows), .p0 = @intCast(seg.cache.len), .off = 0 };
        } else {
            seg_meta[si] = .{ .is_tree = false, .max_depth = @intCast(seg.rows - 1) };
            if (options.meta == null) for (0..seg.rows) |i| {
                s.pos.slice(i32, rows)[base + i] = @intCast(seg.cache.len + i);
                s.seg_of.slice(i32, rows)[base + i] = @intCast(si);
            };
            if (options.meta == null) s.segs.slice(ap.Seg, state.max_segments)[si] = .{ .row0 = 0, .n = @intCast(seg.rows), .p0 = @intCast(seg.cache.len), .off = 0 };
        }
        base += seg.rows;
    }
    if (total != rows) return error.Inkling2Segments;
    const verify = verifyGates(m, segments, rows, options);
    if (options.ids == null) {
        for (ids) |id| if (id >= m.config.text.vocab) return error.Inkling2Token;
        @memcpy(s.ids.slice(u32, rows), ids);
    }
    try checkImages(m, ids, segments.len, options);
    const use_fused_conv = fusedConv(segments, seg_meta[0..segments.len]);
    if (use_fused_conv) conv.prepareConvTables(m, s, segments);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const trace = if (options.flight == null) options.profile else null;
    const visits = m.weight_plan.visits[0..m.weight_plan.n_visits];
    if (trace) |p| p.visit_count = visits.len;
    var committed: commit.Set(mtl) = .{};
    errdefer committed.abort();
    var cb = m.queue.commandBuffer();
    var need_backup = false;
    for (segments) |seg| if (seg.cache.pending != null and !seg.cache.conv_backed_up) {
        need_backup = true;
    };
    if (need_backup) {
        const blit = cb.blit();
        for (segments) |seg| if (seg.cache.pending != null and !seg.cache.conv_backed_up) seg.cache.backupBlit(blit);
        blit.end();
        if (trace) |p| {
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("inkling2_loop forward backup: {s}", .{msg});
                return error.GpuFailed;
            }
            p.completed(.cache, 0, cb.gpuSeconds() * 1e3);
        }
    }
    var e: mtl.ComputeEncoder = if (trace == null) cb.compute(.concurrent) else undefined;
    var scope = prof.begin(trace, e, .embedding, 0);
    errdefer scope.cancel();
    e = scope.encoder;
    if (use_fused_conv) conv.declareConvResources(e, s, segments);
    switch (m.weights.embed) {
        .bf16 => |w| glue.embedNorm(&m.glue, e, options.ids orelse at(s.ids, 0), r(w), r(m.weights.embed_norm), at(s.p, 0), @intCast(rows)),
        .affine4 => |q| affine4.embedNorm(&(m.affine4 orelse unreachable), e, options.ids orelse at(s.ids, 0), q, r(m.weights.embed_norm), at(s.p, 0), @intCast(rows)),
    }
    if (options.images.len > 0) {
        e.barrier();
        for (options.images) |im| copyBf16(m, e, at(im.buf, im.off), at(s.p, im.row * state.hidden * 2), im.rows * state.hidden);
    }
    e.barrier();
    // The original gate assigns one ordered dot to each of 64 threads. Keep the router's chain choice separate.
    const single_rank = m.serial_chains or options.parallelRanks(rows, m.attention.units);
    for (visits, 0..) |*v, vi| {
        const prev_fused = vi > 0 and canPreFuse(v);
        const prev_fused_norm = vi > 0 and canPreFuseNorm(&m.weight_plan, v);
        const next_v: ?*const layer_plan.Visit = if (vi + 1 < visits.len) &visits[vi + 1] else null;
        try visit_impl.transition(m, s, segments, use_fused_conv, trace, &scope, &e, .attention, vi);
        try visit_impl.visit(m, &e, s, v, prev_fused, prev_fused_norm, next_v, final.work_rows, segments, seg_meta[0..segments.len], rows, options.taps, options.meta, options.decode, options.prompt, single_rank, verify, trace, &scope, vi);
        if (trace == null and commit.pieceBoundary(vi, visits.len, m.commit_visits)) {
            try commit.submit(mtl, &committed, &cb, &e, m.queue, true);
            for (segments) |seg| if (seg.cache.pending != null) {
                seg.cache.conv_backed_up = true;
            };
            if (use_fused_conv) conv.declareConvResources(e, s, segments);
        }
    }
    try visit_impl.transition(m, s, segments, use_fused_conv, trace, &scope, &e, .head, 0);
    if (options.taps) |to| captureTap(m, e, at(s.mlp_normed, 0), to, final.capture_rows, 3);
    const logits = if (options.all) at(s.logits_all, 0) else at(segments[0].cache.logits, 0);
    if (options.logits) {
        switch (m.weights.unembed) {
            .bf16 => |w| if (m.experts.units != null) {
                try experts.logitsUnits(&m.experts, e, x(at(s.mlp_normed, final.logits_row * state.hidden * 2)), x(r(w)), x(logits), @intCast(final.logits_rows), m.config.text.unpadded_vocab);
            } else {
                glue.logits(&m.glue, e, at(s.mlp_normed, final.logits_row * state.hidden * 2), r(w), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);
            },
            .affine4 => |q| affine4.logits(&(m.affine4 orelse unreachable), e, at(s.mlp_normed, final.logits_row * state.hidden * 2), q, logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab),
        }
        try visit_impl.transition(m, s, segments, use_fused_conv, trace, &scope, &e, .sampling, 0);
        if (options.draw != null or options.draws.len > 0) {
            e.barrier();
            sample.encodeForwardDraw(m, e, s, logits, options.draw, options.draws, m.config.text.unpadded_vocab);
        }
    }
    try visit_impl.transition(m, s, segments, use_fused_conv, trace, &scope, &e, .cache, 0);
    commitFullHistories(m, e, s, segments, seg_meta[0..segments.len]);
    if (trace == null) {
        try commit.submit(mtl, &committed, &cb, &e, m.queue, false);
    } else try scope.end();
    for (segments) |seg| if (seg.cache.pending != null) {
        seg.cache.conv_backed_up = true;
    };
    if (options.flight) |flight| {
        committed.moveTo(flight);
        return;
    }
    if (trace != null) return;
    if (committed.wait()) |msg| {
        std.log.err("inkling2_loop forward: {s}", .{msg});
        return error.GpuFailed;
    }
}

fn x(ref: Ref) experts.Ref {
    return .{ .buf = ref.buf, .off = ref.off };
}

/// Single-row pre-attention visit stage for the CPU-affine4 serial reference (zero runtime cost on forward).
pub fn serialVisitPreAttn(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, prev_fused: bool, taps: ?state.Ref) !void {
    if (taps) |to| {
        const channel: ?usize = switch (v.cache_slot) {
            5 => 0,
            23 => 1,
            41 => 2,
            else => null,
        };
        if (channel) |ch| captureTap(m, e, at(s.p, 0), to, 1, ch);
    }
    if (v.pass > 1 and v.layer == 6) bankAndReset(m, e, s, 1);
    if (v.layer != 0 and !prev_fused) widen(m, e, at(s.p, 0), at(s.partial, 0), state.hidden);
    try prepareAttentionInputs(m, e, s, v, 1, prev_fused, false, m.serial_chains, false);
}

/// Single-row attention stage for the CPU-affine4 serial reference.
pub fn serialVisitAttend(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, cache: *state.Cache) !void {
    const segs = [_]Segment{.{ .cache = cache, .rows = 1 }};
    const meta = [_]SegMeta{.{ .is_tree = false, .max_depth = 0 }};
    var enc = e;
    var scope: prof.Profiler.Scope = .{ .encoder = enc };
    conv.declareConvResources(enc, s, &segs);
    try visit_impl.attendSegments(m, &enc, s, v, &segs, &meta, null, false, false, null, &scope, 0);
}

/// Single-row post-attention conv, residual, router, MoE, and loop stage for the CPU-affine4 serial reference.
pub fn serialVisitPostAttn(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, next_v: ?*const layer_plan.Visit, cache: *state.Cache) !void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    forward_attention.staticPostConv(m, e, s, cache, v.cache_slot, 2, at(s.attn_dense, 0), w.attn_conv, at(s.attn_conv, 0), 0, 1, false);
    glue.attnPartialAr(&m.glue, e, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, 0), 1, lp.mlp_sources, if (lp.boundary) lp.blocks_in + 1 else 0);
    if (v.hasMessages()) {
        try gates(m, e, s, at(s.mlp_ar, 0), messageRow(s, v.layer - 6, 3, 0), w.controllers.?[3], at(s.mlp_gated, 0), 1, m.serial_chains, false);
        norm(m, e, at(s.mlp_gated, 0), w.mlp_norm, at(s.mlp_normed, 0), 1);
    } else norm(m, e, at(s.mlp_ar, 0), w.mlp_norm, at(s.mlp_normed, 0), 1);
    glue.router(&m.glue, e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), 1);
    try forward_experts.routed(m, e, s, v.layer, 1);
    forward_attention.staticPostConv(m, e, s, cache, v.cache_slot, 3, at(s.mlp_out, 0), w.mlp_conv, at(s.mlp_conv, 0), 0, 1, false);
    if (next_v) |nv| {
        if (canPreFuse(nv)) {
            const lp_next = m.weight_plan.at(nv.layer);
            glue.mlpPartialAr(&m.glue, e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.attn_queries[nv.layer - 1]), at(s.p, 0), at(s.partial, 0), at(s.ar, 0), 1, lp_next.attn_sources, lp_next.attn_queries);
        } else runtime(m, e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, state.hidden, 0);
        if (v.cache_slot == 5) copyBf16(m, e, at(s.p, 0), at(s.prelude, 0), state.hidden);
    } else {
        glue.mlpPartialAr(&m.glue, e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.output_query), at(s.p, 0), at(s.partial, 0), at(s.mlp_ar, 0), 1, m.weight_plan.final_sources, 1);
    }
}

/// Single-row final RMSNorm, tap 3 capture, and conv history commit for the CPU-affine4 serial reference.
pub fn serialFinalNormAndCommit(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, taps: ?state.Ref) void {
    norm(m, e, at(s.mlp_ar, 0), m.weights.norm, at(s.mlp_normed, 0), 1);
    if (taps) |to| captureTap(m, e, at(s.mlp_normed, 0), to, 1, 3);
    const serial_meta = [_]SegMeta{.{ .is_tree = false, .max_depth = 0 }};
    commitFullHistories(m, e, s, &.{.{ .cache = cache, .rows = 1 }}, &serial_meta);
    for (0..state.visit_slots) |slot| for (2..state.conv_states) |cs| {
        copyBf16(m, e, cache.staged(slot, cs, 1), cache.history(slot, cs), 3 * state.convWidth(cs));
    };
}

test "strided gates require exactly one straight pending verify window on an eligible model" {
    var m: Model = undefined;
    m.loop.gates_verify = .{ .id = @ptrFromInt(1) };
    m.serial_chains = false;
    var cache: state.Cache = undefined;
    var seg = Segment{ .cache = &cache, .rows = 8 };
    const all = Options{ .all = true };
    const expect = std.testing.expect;
    for (1..18) |n| {
        seg.rows = n;
        cache.pending = n;
        try expect(verifyGates(&m, &.{seg}, n, all) == (n >= 8 and n <= 16));
    }
    seg.rows = 8;
    cache.pending = 8;
    try expect(!verifyGates(&m, &.{seg}, 8, .{}));
    try expect(!verifyGates(&m, &.{seg}, 8, .{ .all = true, .prompt = true }));
    try expect(!verifyGates(&m, &.{seg}, 8, .{ .all = true, .decode = true }));
    try expect(!verifyGates(&m, &.{ seg, seg }, 16, all));
    seg.parents = &.{ -1, 0, 1, 2, 3, 4, 5, 6 };
    try expect(!verifyGates(&m, &.{seg}, 8, all));
    seg.parents = null;
    cache.pending = null;
    try expect(!verifyGates(&m, &.{seg}, 8, all));
    cache.pending = 7;
    try expect(!verifyGates(&m, &.{seg}, 8, all));
    cache.pending = 8;
    m.serial_chains = true;
    try expect(!verifyGates(&m, &.{seg}, 8, all));
    m.serial_chains = false;
    m.loop.gates_verify = null;
    try expect(!verifyGates(&m, &.{seg}, 8, all));
}
