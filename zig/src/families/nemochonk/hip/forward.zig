//! NemoChonk's forward on HIP: embedding, each block's FFN branch (mixers not yet: a zero update), readout, head.
const std = @import("std");
const hip = @import("hip");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const embed = @import("embed.zig");
const ffn = @import("ffn.zig");

const nc = hip.launches.nemochonk;
const ops = hip.ops;
const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Weights = weights.Weights;
const streams = weights.streams;

/// `tokens`' embedding rows decoded on the host into `rows` [tokens, d] fp32.
pub fn embedRows(w: *const Weights, tokens: []const u32, d: usize, rows: []f32) !void {
    const e = w.embedding;
    const row = try std.heap.page_allocator.alloc(i16, e.words);
    defer std.heap.page_allocator.free(row);
    for (tokens, 0..) |t, i| {
        @memcpy(std.mem.sliceAsBytes(row), e.trellis[@as(usize, t) * e.words * 2 ..][0 .. e.words * 2]);
        try embed.decodeRow(row, e.signs, e.k, rows[i * d ..][0..d]);
    }
}

/// The streams [rows, 3, d] fp32 from embedding rows [rows, d] fp32 on the device: each stream a copy.
pub fn begin(o: Ops, s: u64, x: u64, rows: usize, d: usize) ops.Error!void {
    try nc.wideWrite(o.l, s, x, 0, @splat(0), @splat(1), rows, d, o.stream);
}

fn act(o: Ops) ops.Kind {
    return if (o.bf16) .bf16 else .f16;
}

/// norm(reader(streams)) in the activation kind, as each branch's input.
fn branchInput(o: Ops, alpha: [streams]f32, norm: u64, s: u64, rows: usize, d: usize, eps: f32) ops.Error!Tensor {
    const read: Tensor = .{ .ptr = try o.arena.take(rows * d * 2), .kind = act(o) };
    try nc.wideRead(o.l, s, alpha, read.ptr, @backingInt(read.kind), rows, d, o.stream);
    const x: Tensor = .{ .ptr = try o.arena.take(rows * d * 2), .kind = act(o) };
    try o.rms(read, norm, x, rows, d, eps);
    return x;
}

/// One block on the streams in place; `route` receives a MoE block's picks.
pub fn block(o: Ops, l: weights.Layer, sh: ffn.Shape, s: u64, rows: usize, route: ?*ffn.Route) ops.Error!void {
    const d = sh.d;
    // the routed branch reads the streams before the mixer writes them
    const x_sc = switch (l.ffn) {
        .moe => |m| try ffn.shortcut(o, m, sh, s, rows),
        else => null,
    };
    const x_mix = try branchInput(o, l.attention.alpha, l.attention_norm, s, rows, d, sh.eps);
    // no mixer yet: a zero update, so the writer keeps gamma's decay alone
    try nc.wideWrite(o.l, s, x_mix.ptr, @backingInt(x_mix.kind), l.attention.gamma, @splat(0), rows, d, o.stream);
    if (l.ffn == .none) return;
    const x_ffn = try branchInput(o, l.ffn_connection.alpha, l.ffn_norm, s, rows, d, sh.eps);
    const u = switch (l.ffn) {
        .dense => |f| try ffn.dense(o, f.w1, f.w2, x_ffn, rows, sh.clamp),
        .moe => |m| try ffn.moe(o, m, sh, x_sc.?, x_ffn, rows, route),
        .none => unreachable,
    };
    try nc.wideWrite(o.l, s, u.ptr, @backingInt(u.kind), l.ffn_connection.gamma, l.ffn_connection.w, rows, d, o.stream);
}

/// Logits [rows, vocab] fp32: the head on norm(readout(streams)).
pub fn logits(o: Ops, w: *const Weights, sh: ffn.Shape, s: u64, rows: usize) ops.Error!Tensor {
    const x = try branchInput(o, w.readout, w.norm, s, rows, sh.d, sh.eps);
    return o.project(x, w.head, rows, true);
}

/// Every loaded block, then the logits.
pub fn run(o: Ops, w: *const Weights, c: *const config.Config, s: u64, rows: usize) ops.Error!Tensor {
    const sh = ffn.Shape.of(c);
    for (w.layers) |l| try block(o, l, sh, s, rows, null);
    return logits(o, w, sh, s, rows);
}
