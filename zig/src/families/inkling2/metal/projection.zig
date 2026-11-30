//! Projection dispatch, including opt-in one-token Q/K/V/relative/sink/gate fusion.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const dense_mma = @import("dense.zig");
const plan = @import("../decode_projection_plan.zig");
const Ref = @import("state.zig").Ref;

pub const DenseArgs = plan.DenseArgs;
pub const DenseStep = struct { variant: usize, rows: usize };

/// Ceiling-power-of-two matvec variant for `left` rows, reading weights once per <=32 rows.
pub fn denseStep(left: usize) DenseStep {
    std.debug.assert(left > 0);
    const take = @min(left, 32);
    const variant: usize = if (take <= 1) 0 else if (take <= 2) 1 else if (take <= 4) 2 else if (take <= 8) 3 else if (take <= 16) 4 else 5;
    return .{ .variant = variant, .rows = take };
}

/// Dispatch helper parameterized on encoder so host tests record exact launch counts and arguments.
pub fn encodeDense(comptime Encoder: type, m: anytype, e: Encoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const k = weight.shape[weight.rank - 1];
    const n = weight.shape[weight.rank - 2];
    var base: usize = 0;
    while (base < rows) {
        const step = denseStep(rows - base);
        e.setPipeline(m.dense[step.variant]);
        e.setBuffer(input.buf, input.off + base * k * 2, 0);
        e.setBuffer(weight.buffer, weight.offset, 1);
        e.setValue(DenseArgs{ .rows = @intCast(step.rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(n) }, 2);
        e.setBuffer(out.buf, out.off + base * n * 2, 3);
        e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
        base += step.rows;
    }
}

/// Every projection uses the shared BF16 matvec's FP32 reduction and one BF16 store.
pub fn dense(m: anytype, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    encodeDense(mtl.ComputeEncoder, m, e, weight, input, out, rows);
}

/// A visit's projection: `dense`, simdgroup matrices without tensor units, or register-tiled bf16 on tensor-unit GPUs.
pub fn project(m: anytype, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const n: u32 = @intCast(weight.shape[weight.rank - 2]);
    const call = dense_mma.Call{ .rows = @intCast(rows), .n = n, .k = @intCast(weight.shape[weight.rank - 1]), .ldy = n };
    if (m.dense_mma) |mma| {
        if (dense_mma.Mma.serves(call)) return mma.launch(e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, call);
    } else if (m.dense_tiled) |tiled| {
        if (dense_mma.Tiled.serves(call)) return tiled.launch(e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, call);
    }
    dense(m, e, weight, input, out, rows);
}

fn outputLen(weight: ck.Tensor) u32 {
    return @intCast(weight.shape[weight.rank - 2]);
}

fn inputLen(weight: ck.Tensor) u32 {
    return @intCast(weight.shape[weight.rank - 1]);
}

/// The opt-in launch rebinds the same three inputs, six weights and six outputs; host tests can record this ABI.
pub fn encodeFused(comptime Encoder: type, m: anytype, e: Encoder, w: anytype, s: anytype, knorm: Ref, vnorm: Ref) void {
    const args = plan.makeArgs(
        .{ outputLen(w.wq), outputLen(w.wk), outputLen(w.wv), outputLen(w.wr), outputLen(w.sink), outputLen(w.gate) },
        .{ inputLen(w.wq), inputLen(w.wk), inputLen(w.wv), inputLen(w.wr), inputLen(w.sink), inputLen(w.gate) },
    );
    e.setPipeline(m.decode_projections.?);
    inline for (.{ Ref{ .buf = s.q_norm, .off = 0 }, knorm, vnorm }, 0..) |input, i| e.setBuffer(input.buf, input.off, i);
    inline for (.{ w.wq, w.wk, w.wv, w.wr, w.sink, w.gate }, 0..) |weight, i| e.setBuffer(weight.buffer, weight.offset, i + 3);
    inline for (.{ s.q_raw, s.k_raw, s.v_raw, s.rel_raw, s.sink, s.gate }, 0..) |out, i| e.setBuffer(out, 0, i + 9);
    e.setValue(args, 15);
    e.dispatchGroups(mtl.Size.of(args.group_starts[6], 1, 1), mtl.Size.of(256, 1, 1));
}

/// Only one-row decode takes the fused launch; prompt and default tokens retain the six separate kernels.
pub fn preAttention(m: anytype, e: mtl.ComputeEncoder, w: anytype, s: anytype, knorm: Ref, vnorm: Ref, rows: usize) void {
    if (m.decode_projections != null and rows == 1) return encodeFused(mtl.ComputeEncoder, m, e, w, s, knorm, vnorm);
    project(m, e, w.wq, .{ .buf = s.q_norm, .off = 0 }, .{ .buf = s.q_raw, .off = 0 }, rows);
    project(m, e, w.wk, knorm, .{ .buf = s.k_raw, .off = 0 }, rows);
    project(m, e, w.wv, vnorm, .{ .buf = s.v_raw, .off = 0 }, rows);
    project(m, e, w.wr, .{ .buf = s.q_norm, .off = 0 }, .{ .buf = s.rel_raw, .off = 0 }, rows);
    project(m, e, w.sink, .{ .buf = s.q_norm, .off = 0 }, .{ .buf = s.sink, .off = 0 }, rows);
    project(m, e, w.gate, .{ .buf = s.q_norm, .off = 0 }, .{ .buf = s.gate, .off = 0 }, rows);
}
