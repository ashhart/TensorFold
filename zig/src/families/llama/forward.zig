//! Llama's rows through every layer in one command buffer: row kernels to 32 rows, tensor-unit matmuls past them.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const cfg = @import("config.zig");
const looped = @import("looped.zig");
const st = @import("state.zig");
const wts = @import("weights.zig");
const tfq5_metal = @import("../../core/tfq5_metal.zig");
const rows = @import("../../core/row_projection.zig");
const affine_mm = @import("../../core/affine_mm.zig");
const mv = @import("../../core/bf16_matvec.zig");
const Model = @import("model.zig").Model;
const loop = @import("../../core/loop_order.zig");
const Glue = @import("model.zig").Glue;

/// The glue kernels' constants (glue.metal's ll_args).
const Args = extern struct { rows: u32 = 0, width: u32 = 0, heads: u32 = 0, eps: f32 = 0 };
/// The q, k and v preparation's constants (glue.metal's ll_prep_args).
const PArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, pos: u32, stride: u32 };
/// The bf16 row projection's constants (core/bf16_matvec.metal's tf_bf16_mv_args).
const MArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
/// The int4 row projection's constants (glue.metal's ll_q4_args).
const Q4Args = extern struct { rows: u32, n0: u32, n1: u32, n2: u32, k: u32, ldy: u32 };
/// The decode attention's constants (glue.metal's ll_vec_args).
const VArgs = extern struct { rows: u32, pos: u32, heads: u32, groups: u32, blocks: u32, chunk: u32, first: u32, scale: f32 };
/// The MLX embedding's constants (glue.metal's ll_affine_args).
const EArgs = extern struct { rows: u32, width: u32, bits: u32, group: u32 };

const Enc = struct {
    e: mtl.ComputeEncoder,
    m: *const Model,
    s: *st.Scratch,
    row_prompt: bool = false,

    fn glue(x: Enc, g: Glue, args: anytype, bufs: []const B, grid: [3]usize, group: [3]usize, groups: bool) void {
        x.e.setPipeline(x.m.pipe(g));
        for (bufs, 0..) |r, slot| {
            if (r.args) x.e.setValue(args, slot) else x.e.setBuffer(r.buf, r.off, slot);
        }
        const g3 = mtl.Size.of(grid[0], grid[1], grid[2]);
        const t3 = mtl.Size.of(group[0], group[1], group[2]);
        if (groups) x.e.dispatchGroups(g3, t3) else x.e.dispatchThreads(g3, t3);
    }

    /// y [rows, d.n] (rows `ldy` apart, at byte `out_off`) = x W^T: the GEMM a prompt chunk, the row kernels a window.
    fn dense(x: Enc, d: wts.Dense, in: mtl.Buffer, out: mtl.Buffer, out_off: usize, n_rows: usize, ldy: usize) void {
        const e = x.e;
        if (d.tfq5) |w5| {
            const pipes = &x.m.tfq5_pipes.?;
            if (n_rows <= 8) {
                tfq5_metal.encodeDecode(
                    pipes,
                    e,
                    w5,
                    .{ .buf = in },
                    .{ .buf = out, .off = out_off },
                    .{ .buf = x.s.tfq5_partials },
                    @intCast(n_rows),
                    @intCast(d.k),
                    @intCast(ldy),
                    0,
                    false,
                    false,
                ) catch unreachable;
            } else {
                tfq5_metal.encodePromptNax(
                    pipes,
                    e,
                    w5,
                    .{ .buf = in },
                    .{ .buf = x.s.tfq5_xrot },
                    .{ .buf = out, .off = out_off },
                    @intCast(n_rows),
                    @intCast(d.k),
                    @intCast(ldy),
                    false,
                    false,
                ) catch unreachable;
            }
            return;
        }
        if (d.affine) |w| return x.affine(w, in, out, out_off, n_rows, ldy);
        if (d.int4) |q| {
            if (n_rows <= st.batch_rows) return x.q4Rows(&.{d}, in, out, out_off, n_rows, ldy);
            const ma = MArgs{ .rows = @intCast(n_rows), .n = @intCast(d.n), .k = @intCast(d.k), .ldy = @intCast(ldy) };
            // a prompt chunk: W as bf16 (as the decompressor makes it) into the scratch, then the bf16 GEMM on it
            x.glue(.q4_dequant, ma, &.{ bo(d.buf, d.off), t(q.scales), t(q.zeros), A, b(x.s.wq) }, .{ d.k / 8, d.n, 1 }, .{ 128, 2, 1 }, false);
            return x.gemmOn(.{ .buf = x.s.wq, .off = 0, .n = d.n, .k = d.k }, in, out, out_off, n_rows, ldy);
        }
        if (n_rows <= st.batch_rows) {
            // the row variant; one-row decode shares each X load over the configured adjacent outputs
            const variant: Glue = if (n_rows <= 1) switch (x.m.matvec_outputs) {
                .one => .matvec_1,
                .two => .matvec_1_o2,
                .four => .matvec_1_o4,
                .eight => .matvec_1_o8,
            } else if (n_rows <= 2) .matvec_2 else if (n_rows <= 4) .matvec_4 else if (n_rows <= 8) .matvec_8 else if (n_rows <= 16) .matvec_16 else .matvec_32;
            const pair = x.row_prompt and n_rows == 16 and looped.pairedProjection(d.k, d.n);
            e.setPipeline(x.m.pipe(if (pair) .matvec_16_o2 else variant));
            e.setBuffer(in, 0, 0);
            e.setBuffer(d.buf, d.off, 1);
            e.setValue(MArgs{ .rows = @intCast(n_rows), .n = @intCast(d.n), .k = @intCast(d.k), .ldy = @intCast(ldy) }, 2);
            e.setBuffer(out, out_off, 3);
            e.dispatchGroups(mtl.Size.of(mv.groups(d.n, if (pair) .two else mv.forRows(n_rows, x.m.matvec_outputs)), 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        x.gemmOn(d, in, out, out_off, n_rows, ldy);
    }

    /// An MLX affine W in place: the shared row kernels a window, affine_mm's tiles a prompt chunk, both at ldy.
    fn affine(x: Enc, w: rows.Weights, in: mtl.Buffer, out: mtl.Buffer, out_off: usize, n_rows: usize, ldy: usize) void {
        const e = x.e;
        if (n_rows > st.batch_rows) {
            // each group's input sums, the bias's operand, then the codes on the tensor units
            const p = x.m.mm.?;
            const k: u32 = @intCast(w.k);
            affine_mm.rowSums(e, p, @intCast(w.group), b(in), b(x.s.wq), @intCast(n_rows), k);
            const q = .{ .w = bo(w.w, w.w_off), .s = bo(w.scales, w.s_off), .b = bo(w.biases, w.b_off), .n = @as(u32, @intCast(w.n)), .k = k };
            affine_mm.denseBatch(e, p, b(in), b(x.s.wq), q, bo(out, out_off), @intCast(n_rows), 1, .{ .x_row = @intCast(w.k), .y_row = @intCast(ldy) });
            return;
        }
        // validated at load (rows.affine); a forward has rows, and each caller's ldy holds the projection's n
        const call = rows.callStrided(&x.m.rows.?, w, n_rows, ldy) catch unreachable;
        e.setPipeline(call.pipeline);
        e.setBuffer(in, 0, 0);
        e.setBuffer(w.w, w.w_off, 1);
        e.setBuffer(w.scales, w.s_off, 2);
        e.setBuffer(w.biases, w.b_off, 3);
        e.setValue(call.dims, 4);
        e.setBuffer(out, out_off, 5);
        e.dispatchGroups(mtl.Size.of(call.groups, 1, 1), mtl.Size.of(call.threads, 1, 1));
    }

    /// Up to three int4 tensors on the same input as one dispatch of the row kernel, their columns side by side.
    fn q4Rows(x: Enc, parts: []const wts.Dense, in: mtl.Buffer, out: mtl.Buffer, out_off: usize, n_rows: usize, ldy: usize) void {
        var n: [3]u32 = @splat(0);
        var bufs: [12]B = undefined;
        bufs[0] = b(in);
        for (0..3) |i| {
            const d = parts[@min(i, parts.len - 1)];
            const q = d.int4.?;
            if (i < parts.len) n[i] = @intCast(d.n);
            bufs[1 + 3 * i ..][0..3].* = .{ bo(d.buf, d.off), t(q.scales), t(q.zeros) };
        }
        bufs[10] = A;
        bufs[11] = bo(out, out_off);
        const qa = Q4Args{ .rows = @intCast(n_rows), .n0 = n[0], .n1 = n[1], .n2 = n[2], .k = @intCast(parts[0].k), .ldy = @intCast(ldy) };
        const variant: Glue = if (n_rows <= 1) .q4_matvec_1 else if (n_rows <= 2) .q4_matvec_2 else if (n_rows <= 4) .q4_matvec_4 else if (n_rows <= 8) .q4_matvec_8 else if (n_rows <= 16) .q4_matvec_16 else .q4_matvec_32;
        x.glue(variant, qa, &bufs, .{ (n[0] + n[1] + n[2] + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, true);
    }

    /// The tensor-unit GEMM of a prompt chunk on bf16 d.
    fn gemmOn(x: Enc, d: wts.Dense, in: mtl.Buffer, out: mtl.Buffer, out_off: usize, n_rows: usize, ldy: usize) void {
        const e = x.e;
        const M: usize = n_rows;
        const tn = (d.n + 127) / 128;
        const tm = (M + 63) / 64;
        e.setPipeline(x.m.gemm.?[@intFromBool(M % 64 == 0)][@intFromBool(d.n % 128 == 0)]);
        e.setBuffer(in, 0, 0);
        e.setBuffer(d.buf, d.off, 1);
        var p: [16]i32 = @splat(0);
        const vals = [_]usize{ M, d.n, d.k, d.k, d.k, ldy, tn, tm, 2, d.k / 256, 0, 0, 0, 0, 0 };
        for (vals, 0..) |v, i| p[i] = @intCast(v);
        e.setBytes(std.mem.asBytes(&p), 2);
        e.setBuffer(out, out_off, 3);
        e.dispatchThreads(mtl.Size.of(@as(usize, tn << 2) * 32, (tm + 3) / 4 * 4, 2), mtl.Size.of(32, 4, 2));
    }
};

pub const B = struct { buf: mtl.Buffer = undefined, off: usize = 0, args: bool = false };
fn b(buf: mtl.Buffer) B {
    return .{ .buf = buf };
}
fn bo(buf: mtl.Buffer, off: usize) B {
    return .{ .buf = buf, .off = off };
}
fn t(x: wts.Tensor) B {
    return .{ .buf = x.buffer, .off = x.offset };
}
const A = B{ .args = true };

/// All rows' logits or the last's; ids on the GPU; the last row drawn on the GPU; committed unwaited into `flight`.
pub const Out = struct { all: bool = false, timing: ?*Timing = null, ids: ?B = null, draw: ?Draw = null, flight: ?*mtl.CommandBuffer = null };

/// A GPU draw of the last row's logits: argmax, or the keyed sampler at `position` (lanes' gpu_rule and gpu_full).
pub const Draw = struct {
    how: union(enum) { greedy, sampled: struct { sampling: lanes.Sampling, position: u64 } },
    out: B,
};

/// A forward's host encoding and GPU seconds (tf-llama-run's bench).
pub const Timing = struct { encode: f64 = 0, gpu: f64 = 0 };

/// A stream's rows in a forward: the next `rows` of ids at positions cache.len.., its keys and values into its cache.
pub const Segment = struct { cache: *st.Cache, rows: usize };

const SingleLayerSegment = struct { cache: *st.SingleLayerCache, rows: usize };

/// One stream's `ids` at positions cache.len.. (len unmoved).
pub fn run(m: *const Model, s: *st.Scratch, cache: *st.Cache, ids: []const u32, out: Out) !void {
    return runShared(m, s, &.{.{ .cache = cache, .rows = ids.len }}, ids, out);
}

/// Several streams' rows in one forward, each segment's attention over its own cache: every row keeps its solo bits.
pub fn runShared(m: *const Model, s: *st.Scratch, segments: []const Segment, ids: []const u32, out: Out) !void {
    return runImpl(m, s, segments, ids, out, false, .none);
}

const Prompt = enum { none, intermediate, last };

/// A row prompt's intermediate chunks only populate KV. Even a reuse mark stores no logits.
pub fn runPrompt(m: *const Model, s: *st.Scratch, cache: *st.Cache, ids: []const u32, last: bool) !void {
    const mode: Prompt = if (!m.config.row_prompts) .none else if (last) .last else .intermediate;
    const segments = [_]Segment{.{ .cache = cache, .rows = ids.len }};
    return runImpl(m, s, &segments, ids, .{}, false, mode);
}

/// Qwen3 single-chunk prompt-only pooling: the final normalized last row in s.x, using O(1) single-layer KV.
pub fn runHidden(m: *const Model, s: *st.Scratch, cache: *st.SingleLayerCache, ids: []const u32) !void {
    const segments = [_]SingleLayerSegment{.{ .cache = cache, .rows = ids.len }};
    return runImpl(m, s, &segments, ids, .{}, true, .none);
}

/// Qwen3 multi-chunk prompt-only pooling: layer-major pass sharing one KV layer across all layers, last row in small.x.
pub fn runHiddenLayerMajor(m: *const Model, small: *st.Scratch, prompt: *st.Scratch, cache: *st.SingleLayerCache, hidden_buf: mtl.Buffer, ids: []const u32) !void {
    const c = &m.config;
    if (ids.len == 0 or ids.len > cache.capacity) return error.LlamaContextFull;
    if (c.loops != 1) return error.LlamaLoopedHidden;
    for (ids) |id| if (id >= c.vocab) return error.InvalidLlamaToken;
    const h = c.hidden;
    const W = m.weights;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var at: usize = 0;
    while (at < ids.len) {
        const n = @min(st.prompt_rows, ids.len - at);
        const sc = if (n <= st.batch_rows) small else prompt;
        @memcpy(sc.ids.slice(u32, n), ids[at..][0..n]);
        const cb = m.queue.commandBuffer();
        const x = Enc{ .e = cb.compute(.serial), .m = m, .s = sc };
        embedTo(x, b(sc.ids), bo(hidden_buf, at * h * 2), n);
        x.e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("llama hidden embed: {s}", .{msg});
            return error.GpuFailed;
        }
        at += n;
    }
    const cb = m.queue.commandBuffer();
    const enc = cb.compute(.serial);
    for (W.layers, 0..) |l, i| {
        cache.len = 0;
        var pos: usize = 0;
        while (pos < ids.len) {
            const n = @min(st.prompt_rows, ids.len - pos);
            const sc = if (n <= st.batch_rows) small else prompt;
            const resid = bo(hidden_buf, pos * h * 2);
            const x = Enc{ .e = enc, .m = m, .s = sc };
            const normed = Args{ .rows = @intCast(n), .width = @intCast(h), .eps = c.eps };
            x.glue(.norm, normed, &.{ resid, t(l.input_norm), A, b(sc.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
            const segments = [_]SingleLayerSegment{.{ .cache = cache, .rows = n }};
            try layer(x, &segments, l, i, n, true, null, resid);
            cache.len += n;
            pos += n;
        }
    }
    const x_end = Enc{ .e = enc, .m = m, .s = small };
    x_end.glue(.norm, Args{ .rows = 1, .width = @intCast(h), .eps = c.eps }, &.{ bo(hidden_buf, (ids.len - 1) * h * 2), t(W.norm), A, b(small.x) }, .{ 1, 1, 1 }, .{ 256, 1, 1 }, true);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("llama hidden forward: {s}", .{msg});
        return error.GpuFailed;
    }
}

/// Partial forward through layer `layer_sem`, copying BF16 residuals at `layer_lex` and `layer_sem` (synced).
pub fn runPartial(
    m: *const Model,
    s: *st.Scratch,
    cache: *st.Cache,
    ids: []const u32,
    layer_lex: usize,
    layer_sem: usize,
    out_lex_bf16: []u16,
    out_sem_bf16: []u16,
) !void {
    const n = ids.len;
    const c = &m.config;
    if (n == 0 or n > s.rows) return error.LlamaRowsExceeded;
    if (cache.len + n > cache.capacity) return error.LlamaContextFull;
    if (layer_lex > layer_sem or layer_sem >= m.weights.layers.len or c.loops != 1) return error.InvalidLayerTap;
    for (ids) |id| if (id >= c.vocab) return error.InvalidLlamaToken;
    @memcpy(s.ids.slice(u32, n), ids);

    const h = c.hidden;
    const nr: u32 = @intCast(n);
    const segments = [_]Segment{.{ .cache = cache, .rows = n }};
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    var cb = m.queue.commandBuffer();
    var x = Enc{ .e = cb.compute(.serial), .m = m, .s = s };
    const W = m.weights;
    x.glue(.embed, Args{ .rows = nr, .width = @intCast(h) }, &.{ b(s.ids), bo(W.embed.buf, W.embed.off), A, b(s.resid) }, .{ h, n, 1 }, .{ 256, 1, 1 }, false);
    const normed = Args{ .rows = nr, .width = @intCast(h), .eps = c.eps };
    x.glue(.norm, normed, &.{ b(s.resid), t(W.layers[0].input_norm), A, b(s.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);

    var i: usize = 0;
    while (i <= layer_sem) : (i += 1) {
        const next_norm: ?wts.Tensor = if (i < layer_sem) W.layers[i + 1].input_norm else null;
        try layer(x, &segments, W.layers[i], i, n, false, next_norm, b(x.s.resid));
        if (i == layer_lex and layer_lex < layer_sem) {
            // Strict wait before CPU memcpy from shared `s.resid` -> zero GPU race!
            x.e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("llama partial forward: {s}", .{msg});
                return error.GpuFailed;
            }
            @memcpy(out_lex_bf16[0 .. n * h], s.resid.slice(u16, n * h));
            cb = m.queue.commandBuffer();
            x = Enc{ .e = cb.compute(.serial), .m = m, .s = s };
        }
    }
    x.e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("llama partial forward: {s}", .{msg});
        return error.GpuFailed;
    }
    const resid_slice = s.resid.slice(u16, n * h);
    @memcpy(out_sem_bf16[0 .. n * h], resid_slice);
    if (layer_lex == layer_sem) {
        @memcpy(out_lex_bf16[0 .. n * h], resid_slice);
    }
}

fn runImpl(m: *const Model, s: *st.Scratch, segments: anytype, ids: []const u32, out: Out, comptime hidden_only: bool, prompt: Prompt) !void {
    const n = ids.len;
    const c = &m.config;
    if (n == 0 or n > s.rows or (out.all and n > st.batch_rows) or (!out.all and segments.len != 1)) return error.LlamaRowsExceeded;
    if (hidden_only and c.loops != 1) return error.LlamaLoopedHidden; // the last pass's rows are not in s.x
    var total: usize = 0;
    for (segments) |seg| {
        if (seg.rows == 0 or seg.cache.len + seg.rows > seg.cache.capacity) return error.LlamaContextFull;
        // row prompts have no tensor-unit GEMM or prompt attention: every forward is decode windows
        if ((segments.len > 1 or c.row_prompts) and seg.rows > st.window_rows) return error.LlamaRowsExceeded;
        total += seg.rows;
    }
    if (total != n) return error.InvalidLlamaSegments;
    if (out.ids == null) {
        for (ids) |id| if (id >= c.vocab) return error.InvalidLlamaToken;
        @memcpy(s.ids.slice(u32, n), ids);
    }
    if (out.draw != null and (out.all or segments.len != 1)) return error.InvalidLlamaSegments;
    const h = c.hidden;
    const nr: u32 = @intCast(n);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const t0 = if (out.timing != null) seconds() else 0;
    const cb = m.queue.commandBuffer();
    var x = Enc{ .e = cb.compute(.serial), .m = m, .s = s, .row_prompt = prompt != .none };
    const W = m.weights;
    embed(x, out.ids orelse b(s.ids), n);
    const normed = Args{ .rows = nr, .width = @intCast(h), .eps = c.eps };
    x.glue(.norm, normed, &.{ b(s.resid), t(W.layers[0].input_norm), A, b(s.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
    // a looped stack's later passes: s.x and s.resid trade buffers, so the normed pass output is the next residual
    var swapped = s.*;
    std.mem.swap(mtl.Buffer, &swapped.resid, &swapped.x);
    const order = try loop.Order.init(c.layers, 0, c.layers, c.loops);
    for (0..order.len) |slot| {
        const v = order.at(slot);
        if (v.repeat_start) {
            x.s = if (v.pass % 2 == 1) &swapped else s;
            x.glue(.norm, normed, &.{ b(x.s.resid), t(W.layers[v.layer].input_norm), A, b(x.s.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
        }
        // the add closing a pass norms by the model's norm: the next pass's input, or the head's rows
        const next: ?wts.Tensor = if (slot + 1 == order.len) null else if (order.at(slot + 1).repeat_start) W.norm else W.layers[order.at(slot + 1).layer].input_norm;
        try layer(x, segments, W.layers[v.layer], slot, n, hidden_only, next, b(x.s.resid));
    }
    const r = x.s.resid; // the normed rows go to x.s.x: s.x may be r's buffer
    if (out.all) {
        x.glue(.norm, normed, &.{ b(r), t(W.norm), A, b(x.s.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
        x.dense(W.head, x.s.x, s.logits_all, 0, n, c.vocab);
    } else if (prompt != .intermediate) {
        x.glue(.norm, normed, &.{ bo(r, (n - 1) * h * 2), t(W.norm), A, b(x.s.x) }, .{ 1, 1, 1 }, .{ 256, 1, 1 }, true);
        if (!hidden_only) {
            x.dense(W.head, x.s.x, segments[0].cache.logits, 0, 1, c.vocab);
            if (out.draw) |d| pick(x, segments[0].cache.logits, d);
        }
    }
    x.e.end();
    if (out.timing) |tm| tm.encode += seconds() - t0;
    cb.commit();
    if (out.flight) |f| {
        f.* = cb.retain();
        return;
    }
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("llama forward: {s}", .{msg});
        return error.GpuFailed;
    }
    if (out.timing) |tm| tm.gpu += cb.gpuSeconds();
}

fn seconds() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
}

/// The draw of one logits row on the GPU into `d.out`: ll_argmax, or tf_sample_full one 1024-thread threadgroup.
fn pick(x: Enc, logits: mtl.Buffer, d: Draw) void {
    const e = x.e;
    const vocab: u32 = @intCast(x.m.config.vocab);
    switch (d.how) {
        .greedy => {
            e.setPipeline(x.m.pipe(.argmax));
            e.setBuffer(logits, 0, 0);
            e.setBuffer(d.out.buf, d.out.off, 1);
            e.setValue(vocab, 2);
        },
        .sampled => |sd| {
            // the kernel indexes these by row: one row, padded as Nemotron's launches pad them
            const r = lanes.gpu_rule.rule(sd.sampling);
            var seeds: [16]u32 = @splat(0);
            var positions: [8]u32 = @splat(0);
            var cfgs: [32]f32 = @splat(0);
            var caps: [8]u32 = @splat(0);
            seeds[0..2].* = r.seedHalves();
            positions[0] = @intCast(sd.position);
            cfgs[0..4].* = r.cfg();
            caps[0] = r.top_k;
            e.setPipeline(x.m.sample_full);
            e.setBuffer(logits, 0, 0);
            e.setBytes(std.mem.sliceAsBytes(&seeds), 1);
            e.setBytes(std.mem.sliceAsBytes(&positions), 2);
            e.setBytes(std.mem.sliceAsBytes(&cfgs), 3);
            e.setBytes(std.mem.sliceAsBytes(&caps), 4);
            e.setBuffer(d.out.buf, d.out.off, 5);
            e.setBuffer(d.out.buf, d.out.off, 6);
            e.setValue(vocab, 7);
        },
    }
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
}

/// The embedding rows of the `n` token ids at `ids` into the residual: the bf16 table's, or MLX's dequantized ones.
fn embed(x: Enc, ids: B, n: usize) void {
    embedTo(x, ids, b(x.s.resid), n);
}

fn embedTo(x: Enc, ids: B, dst: B, n: usize) void {
    const E = x.m.weights.embed;
    const h = x.m.config.hidden;
    const t3: [3]usize = .{ 256, 1, 1 };
    if (E.affine) |a| {
        const args = EArgs{ .rows = @intCast(n), .width = @intCast(h), .bits = a.bits, .group = @intCast(a.group) };
        return x.glue(.embed_affine, args, &.{ ids, bo(a.w, a.w_off), bo(a.scales, a.s_off), bo(a.biases, a.b_off), A, dst }, .{ h, n, 1 }, t3, false);
    }
    x.glue(.embed, Args{ .rows = @intCast(n), .width = @intCast(h) }, &.{ ids, bo(E.buf, E.off), A, dst }, .{ h, n, 1 }, t3, false);
}

/// Layer `i` on every segment's rows (s.x their input norm); its last add norms the residual by `next`.
fn layer(x: Enc, segments: anytype, l: wts.Layer, i: usize, n: usize, comptime head_norm: bool, next: ?wts.Tensor, resid: B) !void {
    const s = x.s;
    const c = &x.m.config;
    const h = c.hidden;
    const nr: u32 = @intCast(n);
    const normed = Args{ .rows = nr, .width = @intCast(h), .eps = c.eps };
    const qkvw = c.qkvWidth();
    if (l.attn.q.int4 != null and n <= st.batch_rows) {
        x.q4Rows(&.{ l.attn.q, l.attn.k, l.attn.v }, s.x, s.q, 0, n, qkvw);
    } else {
        x.dense(l.attn.q, s.x, s.q, 0, n, qkvw);
        x.dense(l.attn.k, s.x, s.q, c.queryWidth() * 2, n, qkvw);
        x.dense(l.attn.v, s.x, s.q, (c.queryWidth() + c.kvWidth()) * 2, n, qkvw);
    }
    if (l.attn.q_bias) |qb| {
        const pa = PArgs{ .rows = nr, .heads = @intCast(c.heads), .kv_heads = @intCast(c.kv_heads), .pos = 0, .stride = @intCast(qkvw) };
        x.glue(.add_qkv_bias, pa, &.{ b(s.q), t(qb), t(l.attn.k_bias.?), t(l.attn.v_bias.?), A }, .{ qkvw, n, 1 }, .{ 256, 1, 1 }, false);
    }
    if (head_norm) {
        const HArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, stride: u32, eps: f32 };
        x.e.setPipeline(x.m.head_norm.?);
        x.e.setBuffer(s.q, 0, 0);
        x.e.setBuffer(l.attn.q_norm.?.buffer, l.attn.q_norm.?.offset, 1);
        x.e.setBuffer(l.attn.k_norm.?.buffer, l.attn.k_norm.?.offset, 2);
        x.e.setValue(HArgs{ .rows = nr, .heads = @intCast(c.heads), .kv_heads = @intCast(c.kv_heads), .stride = @intCast(qkvw), .eps = c.eps }, 3);
        x.e.dispatchGroups(mtl.Size.of(c.heads + c.kv_heads, n, 1), mtl.Size.of(128, 1, 1));
    }
    var base: usize = 0;
    for (segments) |seg| {
        try attention(x, seg.cache, i, base, seg.rows);
        base += seg.rows;
    }
    x.dense(l.attn.o, s.att, s.y, 0, n, h);
    x.glue(.add_norm, normed, &.{ resid, b(s.y), t(l.post_norm), A, b(s.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
    if (l.mlp.gate.int4 != null and n <= st.batch_rows) {
        x.q4Rows(&.{ l.mlp.gate, l.mlp.up }, s.x, s.gu, 0, n, 2 * c.intermediate);
    } else {
        x.dense(l.mlp.gate, s.x, s.gu, 0, n, 2 * c.intermediate);
        x.dense(l.mlp.up, s.x, s.gu, c.intermediate * 2, n, 2 * c.intermediate);
    }
    x.glue(.silu_gu, Args{ .rows = nr, .width = @intCast(c.intermediate) }, &.{ b(s.gu), A, b(s.act) }, .{ c.intermediate, n, 1 }, .{ 256, 1, 1 }, false);
    x.dense(l.mlp.down, s.act, s.y, 0, n, h);
    if (next) |w| {
        x.glue(.add_norm, normed, &.{ resid, b(s.y), t(w), A, b(s.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
    } else x.glue(.add, Args{ .rows = nr, .width = @intCast(h) }, &.{ resid, b(s.y), A }, .{ h, n, 1 }, .{ 256, 1, 1 }, false);
}

/// One stream's scratch rows base..: q and k rotated, k and v into its cache at their positions, attention to s.att.
fn attention(x: Enc, cache: anytype, i: usize, base: usize, n: usize) !void {
    const s = x.s;
    const c = &x.m.config;
    const start = cache.len;
    const qrow: usize = c.queryWidth() * 2; // a row's qn and att bytes
    const qn = bo(s.qn, base * qrow);
    const o = bo(s.att, base * qrow);
    const nr: u32 = @intCast(n);
    const pa = PArgs{ .rows = nr, .heads = @intCast(c.heads), .kv_heads = @intCast(c.kv_heads), .pos = @intCast(start), .stride = @intCast(c.qkvWidth()) };
    const keys = bo(cache.kv, cache.keys(i));
    const values = bo(cache.kv, cache.values(i));
    x.glue(.prep, pa, &.{ bo(s.q, base * c.qkvWidth() * 2), b(x.m.inv), A, qn, keys, values }, .{ c.heads + c.kv_heads, n, 1 }, .{ 32, 1, 1 }, true);
    const e = x.e;
    if (n > st.window_rows) { // a prompt chunk: 32 rows of a head a tile, over every key the rows see
        e.setPipeline(x.m.prompt_attn.?);
        for ([_]B{ qn, keys, values, o }, 0..) |r, slot| e.setBuffer(r.buf, r.off, slot);
        e.setValue([2]i32{ @intCast(n), @intCast(start) }, 4);
        e.dispatchGroups(mtl.Size.of((n + 31) / 32, c.heads, 1), mtl.Size.of(cfg.head_dim / 64 * 32, 1, 1));
        return;
    }
    // decode rows: a key head's query heads a threadgroup over fixed key blocks at absolute places, then the merge
    const chunk = st.chunk(cache.capacity);
    const blocks = (start + n - 1) / chunk + 1;
    if (blocks > st.max_blocks) return error.LlamaTooManyBlocks;
    const va = VArgs{ .rows = nr, .pos = @intCast(start), .heads = @intCast(c.heads), .groups = @intCast(c.kv_heads), .blocks = @intCast(blocks), .chunk = @intCast(chunk), .first = 0, .scale = c.scale() };
    e.setPipeline(x.m.pipe(.decode_vec));
    for ([_]B{ qn, keys, values }, 0..) |r, slot| e.setBuffer(r.buf, r.off, slot);
    e.setValue(va, 3);
    for ([_]mtl.Buffer{ s.pm, s.pl, s.po }, 4..) |r, slot| e.setBuffer(r, 0, slot);
    e.dispatchGroups(mtl.Size.of(c.kv_heads, n, blocks), mtl.Size.of(32, c.group(), 1));
    e.setPipeline(x.m.pipe(.merge_vec));
    for ([_]mtl.Buffer{ s.pm, s.pl, s.po }, 0..) |r, slot| e.setBuffer(r, 0, slot);
    e.setValue(va, 3);
    e.setBuffer(o.buf, o.off, 4);
    e.dispatchGroups(mtl.Size.of(c.heads, n, 1), mtl.Size.of(1024, 1, 1));
}
