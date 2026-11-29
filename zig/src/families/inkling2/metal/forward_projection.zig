//! Dense and fused visit-input projection dispatch for Mini's forward encoder.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const state = @import("state.zig");
const dense_file = @import("dense.zig");
const model_file = @import("model.zig");
const explain = @import("explain.zig");
const attention_dense = @import("forward_attention_dense.zig");
const Model = model_file.Model;

pub const Ref = state.Ref;
pub const DenseArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
pub const DenseStep = struct { variant: usize, rows: usize };

/// Ceiling-power-of-two matvec variant for `left` rows, reading weights once per <=32 rows.
pub fn denseStep(left: usize) DenseStep {
    std.debug.assert(left > 0);
    const take = @min(left, 32);
    return .{ .variant = dense_file.VisitDense.variant(@intCast(take)), .rows = take };
}

pub fn encodeDense(comptime Encoder: type, m: anytype, e: Encoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const k = weight.shape[weight.rank - 1];
    const n = weight.shape[weight.rank - 2];
    var base: usize = 0;
    while (base < rows) {
        const step = denseStep(rows - base);
        e.setPipeline(if (dense_file.multiIndex(step.variant, m.matvec_outputs)) |multi| m.dense_multi[multi] else m.dense[step.variant]);
        e.setBuffer(input.buf, input.off + base * k * 2, 0);
        e.setBuffer(weight.buffer, weight.offset, 1);
        e.setValue(DenseArgs{ .rows = @intCast(step.rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(n) }, 2);
        e.setBuffer(out.buf, out.off + base * n * 2, 3);
        e.dispatchGroups(mtl.Size.of(dense_file.groups(n, step.rows, m.matvec_outputs), 1, 1), mtl.Size.of(256, 1, 1));
        base += step.rows;
    }
}

/// Every projection uses the shared BF16 matvec's FP32 reduction and one BF16 store.
pub fn dense(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    encodeDense(mtl.ComputeEncoder, m, e, weight, input, out, rows);
}

/// A visit's projection: dense, simdgroup matrices without tensor units, or register-tiled bf16 on tensor-unit GPUs.
pub fn encodeProjection(comptime Encoder: type, m: anytype, e: Encoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const n: u32 = @intCast(weight.shape[weight.rank - 2]);
    const call = dense_file.Call{ .rows = @intCast(rows), .n = n, .k = @intCast(weight.shape[weight.rank - 1]), .ldy = n };
    switch (explain.reportProject(@intCast(rows), n, @intCast(weight.shape[weight.rank - 1]), n, m.dense_mma != null, m.dense_tiled != null)) {
        .dense_mma => return dense_file.Mma.encodeLaunch(Encoder, m.dense_mma.?.pipe, e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, call),
        .dense_tiled => return dense_file.Tiled.encodeLaunch(Encoder, m.dense_tiled.?.pipe, e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, call),
        .dense => encodeDense(Encoder, m, e, weight, input, out, rows),
    }
}

pub const VisitProjection = struct { weight: ck.Tensor, input: Ref, out: Ref };

/// Six descriptors in Q/K/V/relative/sink/gate order; K/V inputs may alias Q, the other three must do so.
pub fn encodeVisitProjections(comptime Encoder: type, m: anytype, e: Encoder, p: [6]VisitProjection, rows: usize) void {
    if (m.fewer_launches and rows > 0 and rows <= 32) {
        var inputs: [3]dense_file.Ref = undefined;
        var weights: [6]dense_file.Ref = undefined;
        var outputs: [6]dense_file.Ref = undefined;
        var a: dense_file.VisitArgs = undefined;
        const k: u32 = @intCast(p[0].weight.shape[p[0].weight.rank - 1]);
        for (p, 0..) |d, i| {
            std.debug.assert(d.weight.shape[d.weight.rank - 1] == k);
            if (i < 3) inputs[i] = .{ .buf = d.input.buf, .off = d.input.off } else std.debug.assert(d.input.buf.id == p[0].input.buf.id and d.input.off == p[0].input.off);
            const n: u32 = @intCast(d.weight.shape[d.weight.rank - 2]);
            a.a[i] = .{ .rows = @intCast(rows), .n = n, .k = k, .ldy = n };
            weights[i] = .{ .buf = d.weight.buffer, .off = d.weight.offset };
            outputs[i] = .{ .buf = d.out.buf, .off = d.out.off };
        }
        dense_file.VisitDense.encodeLaunch(Encoder, m.visit_dense.pipes[dense_file.VisitDense.variant(@intCast(rows))], e, inputs, weights, outputs, a);
        return;
    }
    for (p) |d| encodeProjection(Encoder, m, e, d.weight, d.input, d.out, rows);
}

/// Keep main's dense6 route; fuse only the remaining matrix-route calls at one to 32 rows.
pub fn encodeMissingVisitProjections(comptime Encoder: type, m: anytype, e: Encoder, p: [6]VisitProjection, rows: usize) bool {
    if (!m.fewer_launches or rows == 0 or rows > 32) return false;
    var n_dims: [6]u32 = undefined;
    for (p, 0..) |d, i| n_dims[i] = @intCast(d.weight.shape[d.weight.rank - 2]);
    const k: u32 = @intCast(p[0].weight.shape[p[0].weight.rank - 1]);
    if (attention_dense.route(m.dense_mma != null, m.dense_tiled != null, rows, n_dims, k) == .dense6) return false;
    encodeVisitProjections(Encoder, m, e, p, rows);
    return true;
}
