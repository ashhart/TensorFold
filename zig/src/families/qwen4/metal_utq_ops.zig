//! Qwen4 graph operations over `utq.v1` weights on Metal: projections, packed inputs, and routed experts.

const std = @import("std");
const metal_experts = @import("metal_experts.zig");
const checked = metal_experts.checked;

fn at(comptime Ref: type, t: anytype) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}

/// Whether the UTQ kernels run `w`: trellis and `int8_gs64` tensors, and BF16 ones over whole column blocks.
pub fn takes(g: anytype, w: anytype) bool {
    if (g.utq == null or (@hasField(@TypeOf(w), "mtp_bf16") and w.mtp_bf16)) return false;
    return w.isUtq() or (w.exl3_halves == 0 and w.params.format == .bf16 and @mod(w.params.k, 8) == 0);
}

/// Projects `x` into `[rows, stride]` BF16 rows at `y`.
fn into(g: anytype, w: anytype, x: anytype, y: anytype, stride: usize) !void {
    const u = if (g.utq) |*v| v else return error.Qwen4UtqMissing;
    const W = @TypeOf(u.*);
    const n: usize = @intCast(w.params.n);
    const k: usize = @intCast(w.params.k);
    if (x.kind != .bf16 or x.width != k) return error.Qwen4ProjectionShape;
    var from: usize = 0;
    while (from < x.rows) : (from += u.max_rows) {
        const rows = @min(u.max_rows, x.rows - from);
        const xr = at(W.Ref, try x.subRows(from, rows));
        const yr: W.Ref = .{ .buf = y.buf, .off = y.off + from * stride * 2 };
        const enc = try g.encoder();
        if (!w.isUtq() or w.utq_int8_gs64) {
            const kind: W.launch.dense.AuxKind = if (w.isUtq()) .int8_gs64 else .bf16;
            const scales = if (w.isUtq()) w.scales else w.weight;
            u.dense.encodeAux(enc, kind, .{ .buf = w.weight }, .{ .buf = scales }, xr, yr, try W.launch.dense.makeAuxArgs(kind, n, k, rows, stride));
        } else {
            const m = try u.matrix(w.utq_name orelse return error.MissingUtqTensor, n, k);
            const cache = if (u.sharing) &u.rotation else null;
            try u.dense.encodeShared(enc, m, u.lut(), xr, yr, rows, stride, .{ .buf = u.scratch }, cache);
        }
    }
}

pub fn project(g: anytype, w: anytype, x: anytype, y: anytype) !void {
    const Ref = @TypeOf(g.utq.?).Ref;
    return into(g, w, x, at(Ref, y), y.width);
}

/// Projects each matrix of a packed input straight into its column range.
pub fn projectPacked(g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
    if (g.utq == null or out.kind != .bf16) return false;
    var width: usize = 0;
    for (matrices) |m| {
        if (!takes(g, m)) return false;
        width += @intCast(m.params.n);
    }
    if (width != out.width) return error.Qwen4ProjectionShape;
    if (try @import("metal_utq_fused.zig").projectPacked(g, matrices, x, out)) return true;
    const u = &g.utq.?;
    const Ref = @TypeOf(u.*).Ref;
    u.shareInput(true);
    defer u.shareInput(false);
    var first: usize = 0;
    while (first < x.rows) : (first += u.max_rows) {
        const part = try x.subRows(first, @min(u.max_rows, x.rows - first));
        var col: usize = 0;
        for (matrices) |m| {
            const offset = out.offset + (first * out.width + col) * 2;
            try into(g, m, part, Ref{ .buf = out.buffer, .off = offset }, out.width);
            col += @intCast(m.params.n);
        }
    }
    return true;
}

/// Routes `x`, runs every routed pair, and mixes them with the gated shared expert.
pub fn forward(g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
    const u = if (g.utq) |*v| v else return error.Qwen4UtqMissing;
    const c = g.c;
    const rows = x.rows;
    if (layer >= u.layers.len or rows == 0 or rows > u.max_rows) return error.Qwen4RouterShape;
    _ = try checked(x, rows, c.hidden, .bf16);
    _ = try checked(acts, rows, c.top_k * c.intermediate, .bf16);
    const route: metal_experts.Route = .{
        .width = @intCast(c.experts),
        .top = @intCast(c.top_k),
        .rows = @intCast(rows),
        .logits = try checked(logits, rows, c.experts, .bf16),
        .picks = try checked(picks, rows, c.top_k, .i32),
        .weights = try checked(weights, rows, c.top_k, .bf16),
    };
    const mix: metal_experts.Mix = .{
        .width = @intCast(c.hidden),
        .rows = @intCast(rows),
        .experts = try checked(expert_out, rows, c.top_k * c.hidden, .bf16),
        .weights = route.weights,
        .shared = try checked(shared, rows, c.hidden, .bf16),
        .gate = try checked(shared_gate, rows, 1, .bf16),
        .out = try checked(y, rows, c.hidden, .bf16),
    };
    const d = metal_experts.dispatch;
    const enc = try g.encoder();
    enc.setPipeline(u.route);
    inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
    enc.setBytes(std.mem.asBytes(&route), 3);
    const rg = d.routeGrid(rows);
    const rt = d.routeThreads();
    enc.dispatchThreads(.{ .width = rg.width, .height = rg.height, .depth = rg.depth }, .{ .width = rt.width, .height = rt.height, .depth = rt.depth });
    if (!(g.backend.commands orelse return error.Qwen4CommandSessionMissing).endOverlap()) enc.barrier();
    try encodeExperts(u, enc, layer, x, picks, acts, expert_out);
    const last = try g.encoder();
    last.setPipeline(u.mix);
    inline for (.{ expert_out, weights, shared, shared_gate, y }, 0..) |t, i| last.setBuffer(t.buffer, t.offset, i);
    last.setBytes(std.mem.asBytes(&mix), 5);
    last.dispatchThreads(.{ .width = c.hidden, .height = rows, .depth = 1 }, .{ .width = d.mixThreads().width, .height = 1, .depth = 1 });
    last.barrier();
}

/// HC-Cascade has already selected its second-hop experts and supplies no shared branch.
pub fn routedOnly(g: anytype, layer: usize, x: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
    const u = &g.utq.?;
    const c = g.c;
    const rows = x.rows;
    if (layer >= u.layers.len or rows == 0 or rows > u.max_rows) return error.Qwen4RouterShape;
    _ = try checked(x, rows, c.hidden, .bf16);
    _ = try checked(picks, rows, c.top_k, .i32);
    _ = try checked(weights, rows, c.top_k, .bf16);
    _ = try checked(acts, rows, c.top_k * c.intermediate, .bf16);
    _ = try checked(expert_out, rows, c.top_k * c.hidden, .bf16);
    _ = try checked(y, rows, c.hidden, .bf16);
    try encodeExperts(u, try g.encoder(), layer, x, picks, acts, expert_out);
    try @import("metal_gpu_hc_cascade.zig").encodeRoutedMix(g, rows, c.hidden, c.top_k, expert_out, weights, y, false);
}

fn encodeExperts(u: anytype, enc: anytype, layer: usize, x: anytype, picks: anytype, acts: anytype, expert_out: anytype) !void {
    const Ref = @TypeOf(u.*).Ref;
    try u.moe.encode(enc, u.layers[layer], u.shape, .{
        .x = at(Ref, x),
        .picks = at(Ref, picks),
        .acts = at(Ref, acts),
        .out = at(Ref, expert_out),
        .lut = u.lut(),
        .scratch = u.overwriteScratch(),
    }, x.rows);
}
