//! Fused Qwen4 dispatches over `utq.v1` weights for a few rows, bit-identical to the separate ones.

const std = @import("std");
const ops = @import("metal_utq_ops.zig");

/// Rows a fused hyper-connection boundary takes; more rows run the separate kernels.
pub const boundary_rows = 8;

/// The slot that projects through `w` into `y`, or null for a matrix the UTQ kernels do not read.
fn slot(g: anytype, w: anytype, y: anytype, stride: usize, act: anytype) !?@TypeOf(g.utq.?).Fused.Slot {
    const u = &g.utq.?;
    const Slot = @TypeOf(u.*).Fused.Slot;
    if (!ops.takes(g, w)) return null;
    const n: usize = @intCast(w.params.n);
    const to: @TypeOf(u.*).Ref = y;
    if (!w.isUtq()) return Slot{ .kind = .bf16, .w = .{ .buf = w.weight }, .s = .{ .buf = w.weight }, .n = n, .y = to, .y_stride = stride, .act = act };
    if (w.utq_int8_gs64) return Slot{ .kind = .int8_gs64, .w = .{ .buf = w.weight }, .s = .{ .buf = w.scales }, .n = n, .y = to, .y_stride = stride, .act = act };
    const m = try u.matrix(w.utq_name orelse return error.MissingUtqTensor, n, @intCast(w.params.k));
    return Slot{ .kind = .trellis, .w = m.words, .s = m.scales, .signs = m.signs, .code = m.code, .n = n, .y = to, .y_stride = stride, .act = act };
}

/// Projects every matrix of a packed input in one dispatch, after one shared rotation past the narrow shape.
pub fn projectPacked(g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
    const u = if (g.utq) |*v| v else return false;
    const W = @TypeOf(u.*);
    if (matrices.len < 2 or matrices.len > W.launch.fused.max_slots or x.rows > u.max_rows) return false;
    var slots: [W.launch.fused.max_slots]W.Fused.Slot = undefined;
    var col: usize = 0;
    var rotated: ?W.Dense.Matrix = null;
    for (matrices, slots[0..matrices.len]) |m, *s| {
        s.* = (try slot(g, m, W.Ref{ .buf = out.buffer, .off = out.offset + col * 2 }, out.width, .none)) orelse return false;
        if (s.kind == .trellis) rotated = try u.matrix(m.utq_name.?, @intCast(m.params.n), @intCast(m.params.k));
        col += s.n;
    }
    const all = slots[0..matrices.len];
    if (col != out.width or !W.Fused.fits(all)) return false;
    const shape = W.launch.dense.Shape.pick(x.rows, W.Fused.groups(all));
    if (shape == .wide or (rotated != null and x.width > W.launch.dense.narrow_k_max)) return false;
    const from: W.Ref = .{ .buf = x.buffer, .off = x.offset };
    const enc = try g.encoder();
    var rot: ?W.Ref = null;
    if (shape == .quick) if (rotated) |m| {
        rot = .{ .buf = u.scratch };
        try u.dense.rotate(enc, m, from, rot.?, x.rows);
    };
    try u.fused.encodeMulti(enc, all, from, u.lut(), x.width, x.rows, 1, shape, rot);
    return true;
}

fn args(g: anytype, eps: f32) @TypeOf(g.utq.?).launch.fused.HcArgs {
    return .{ .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .low = @intCast(g.c.lowrank), .round_mid = @intFromBool(g.rounding == .hf), .branch = 0, .eps = eps };
}

fn boundary(g: anytype, rows: usize) bool {
    if (g.utq == null or g.trace != null or rows == 0 or rows > boundary_rows) return false;
    args(g, 0).check() catch return false;
    return true;
}

/// Writes a branch back and norms the next boundary's input into the session's own rows.
pub fn hcWritebackNorm(g: anytype, h: anytype, branch: anytype, injection: anytype, next_norm: anytype, eps: f32) !bool {
    if (!boundary(g, h.rows) or !next_norm.prepared) return false;
    const u = &g.utq.?;
    const Ref = @TypeOf(u.*).Ref;
    const from = [2]Ref{ .{ .buf = branch.buffer, .off = branch.offset }, .{ .buf = injection.buffer, .off = injection.offset } };
    try u.fused.encodeEnter(try g.encoder(), args(g, eps), .{ .buf = h.buffer, .off = h.offset }, from, .{ .buf = next_norm.buffer }, .{ .buf = u.normed }, h.rows);
    return true;
}

pub fn hcFusedPreNormed(g: anytype, hc: anytype, rows: usize, low: anytype, mixed: anytype, inject_out: anytype) !bool {
    if (!boundary(g, rows)) return false;
    return project(g, hc, .{ .buf = g.utq.?.normed }, rows, low, mixed, inject_out);
}

pub fn hcFused(g: anytype, hc: anytype, h: anytype, normed: anytype, low: anytype, mixed: anytype, inject_out: anytype, eps: f32) !bool {
    if (!boundary(g, h.rows) or !hc.norm.prepared or !readable(hc)) return false;
    const u = &g.utq.?;
    const at: @TypeOf(u.*).Ref = .{ .buf = normed.buffer, .off = normed.offset };
    try u.fused.encodeEnter(try g.encoder(), args(g, eps), .{ .buf = h.buffer, .off = h.offset }, null, .{ .buf = hc.norm.buffer }, at, h.rows);
    return project(g, hc, at, h.rows, low, mixed, inject_out);
}

fn readable(hc: anytype) bool {
    return hc.down.utq_int8_gs64 and hc.up.utq_int8_gs64 and if (hc.inject) |m| m.utq_int8_gs64 else true;
}

fn project(g: anytype, hc: anytype, normed: @TypeOf(g.utq.?).Ref, rows: usize, low: anytype, mixed: anytype, inject_out: anytype) !bool {
    if (!readable(hc)) return false;
    const u = &g.utq.?;
    const W = @TypeOf(u.*);
    var slots: [2]W.Fused.Slot = undefined;
    slots[0] = (try slot(g, hc.down, W.Ref{ .buf = low.buffer, .off = low.offset }, low.width, .silu)) orelse return false;
    if (inject_out) |out| {
        const w = hc.inject orelse return error.Qwen4InjectionMissing;
        slots[1] = (try slot(g, w, W.Ref{ .buf = out.buffer, .off = out.offset }, out.width, .inject)) orelse return false;
    }
    const enc = try g.encoder();
    const all = slots[0..if (inject_out != null) 2 else 1];
    try u.fused.encodeMulti(enc, all, normed, u.lut(), g.c.hidden * g.c.streams, rows, g.c.streams, .narrow, null);
    try u.fused.encodeUpMix(enc, args(g, 0), .{ .buf = hc.up.weight }, .{ .buf = hc.up.scales }, .{ .buf = low.buffer, .off = low.offset }, normed, .{ .buf = mixed.buffer, .off = mixed.offset }, rows);
    return true;
}

/// One routed layer: router and shared gate together, the shared expert's gate and up together, then the pairs.
pub fn routed(g: anytype, layer: usize, router: anytype, shared_router: anytype, d: anytype, x: anytype, logits: anytype, shared_gate: anytype, shared_act: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) !bool {
    const u = if (g.utq) |*v| v else return false;
    const W = @TypeOf(u.*);
    if (g.trace != null or x.rows == 0 or x.rows > W.few_rows or layer >= u.layers.len) return false;
    const own = u.shared[layer] orelse return false;
    const ref = struct {
        fn of(t: anytype) W.Ref {
            return .{ .buf = t.buffer, .off = t.offset };
        }
    }.of;
    var slots: [2]W.Fused.Slot = undefined;
    slots[0] = (try slot(g, router, ref(logits), logits.width, .none)) orelse return false;
    slots[1] = (try slot(g, shared_router, ref(shared_gate), 1, .none)) orelse return false;
    if (slots[0].kind == .trellis or slots[1].kind == .trellis) return false;
    const shape = W.launch.dense.Shape.pick(x.rows, W.Fused.groups(&slots));
    if (shape == .wide) return false;
    const c = g.c;
    const cmds = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
    const enc = try g.encoder();
    cmds.beginOverlap();
    errdefer _ = cmds.endOverlap();
    try u.fused.encodeMulti(enc, &slots, ref(x), u.lut(), x.width, x.rows, 1, shape, null);
    // One expert per row: any pick clamps to it.
    const one: W.launch.moe.Shape = .{ .experts = 1, .top_k = 1, .hidden = c.hidden, .inter = c.intermediate };
    try u.moe.gateUpRows(enc, own, one, .{ .x = ref(x), .picks = ref(picks), .acts = ref(shared_act), .out = ref(shared), .lut = u.lut() }, x.rows);
    _ = cmds.endOverlap();
    // `forward` ends this span after routing; a rotated projection stays ordered.
    if (W.launch.dense.Shape.pick(x.rows, c.hidden / 32) == .narrow) cmds.beginOverlap();
    try g.project(d.down, shared_act, shared);
    const own_rows = struct {
        fn at(buffer: anytype, offset: usize, rows: usize, width: usize) @TypeOf(x) {
            return .{ .buffer = buffer, .offset = offset, .rows = rows, .width = width, .kind = .bf16, .allocation_bytes = rows * width * 2 };
        }
    }.at;
    const acts = own_rows(u.few, 0, x.rows, c.top_k * c.intermediate);
    const out = own_rows(u.few, W.few_rows * c.top_k * c.intermediate * 2, x.rows, c.top_k * c.hidden);
    try ops.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, out, y);
    return true;
}
