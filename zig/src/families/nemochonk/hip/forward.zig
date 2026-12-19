//! NemoChonk's forward on HIP: embedding, each block's mixer and FFN branch on the wide residual, readout, head.
const std = @import("std");
const hip = @import("hip");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const point = @import("probe.zig").mark;
const embed = @import("embed.zig");
const ffn = @import("ffn.zig");
const mixer = @import("mixer.zig");
const state = @import("state.zig");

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

fn act(o: Ops) ops.Kind {
    return if (o.bf16) .bf16 else .f16;
}

/// The streams' kind: the activations' (the checkpoint's residual_in_fp32 is false).
pub fn streamKind(o: Ops) c_int {
    return @backingInt(act(o));
}

/// Bytes the streams [rows, 3, d] take.
pub fn streamBytes(rows: usize, d: usize) usize {
    return rows * streams * d * 2;
}

/// The streams [rows, 3, d] from embedding rows [rows, d] fp32 on the device: each stream a copy.
pub fn begin(o: Ops, s: u64, x: u64, rows: usize, d: usize) ops.Error!void {
    try nc.wideWrite(o.l, s, streamKind(o), x, 0, @splat(0), @splat(1), rows, d, o.stream);
}

/// norm(reader(streams)) in the activation kind, as each branch's input.
fn branchInput(o: Ops, alpha: [streams]f32, norm: u64, s: u64, rows: usize, d: usize, eps: f32) ops.Error!Tensor {
    const x: Tensor = .{ .ptr = try o.arena.take(rows * d * 2), .kind = act(o) };
    try nc.readNorm(o.l, s, streamKind(o), alpha, norm, x.ptr, @backingInt(x.kind), rows, d, eps, o.stream);
    return x;
}

/// One block on the streams in place at the state's position; `route` takes a MoE block's picks, `stage` host experts.
pub fn block(o: Ops, l: weights.Layer, c: *const config.Config, s: u64, st: *const state.State, rows: usize, route: ?*ffn.Route, stage: ?hip.memory.DeviceBuffer) !void {
    const sh = ffn.Shape.of(c);
    const d = sh.d;
    const sk = streamKind(o);
    point("other");
    // the routed branch reads the streams before the mixer writes them
    const x_sc = switch (l.ffn) {
        .moe => |m| try ffn.shortcut(o, m, sh, s, sk, rows),
        else => null,
    };
    point("moe.shortcut");
    const x_mix = try branchInput(o, l.attention.alpha, l.attention_norm, s, rows, d, sh.eps);
    point("read+norm");
    const u_mix = switch (l.mixer) {
        .gdp => |g| try mixer.gdp(o, g, c, st.gdp[l.slot], st.flip, x_mix, rows),
        .dsa => |a| try mixer.dsa(o, a, c, st.dsa[l.slot], st.kv, st.pos, x_mix, rows),
    };
    try nc.wideWrite(o.l, s, sk, u_mix.ptr, @backingInt(u_mix.kind), l.attention.gamma, l.attention.w, rows, d, o.stream);
    point("write");
    if (l.ffn == .none) return;
    const x_ffn = try branchInput(o, l.ffn_connection.alpha, l.ffn_norm, s, rows, d, sh.eps);
    point("read+norm");
    const u = switch (l.ffn) {
        .dense => |f| blk: {
            const y = try ffn.dense(o, f.w1, f.w2, x_ffn, rows, sh.clamp);
            point("dense");
            break :blk y;
        },
        .moe => |m| try ffn.moe(o, m, sh, x_sc.?, x_ffn, rows, route, stage),
        .none => unreachable,
    };
    try nc.wideWrite(o.l, s, sk, u.ptr, @backingInt(u.kind), l.ffn_connection.gamma, l.ffn_connection.w, rows, d, o.stream);
    point("write");
}

/// Logits [rows, vocab] fp32: the head on norm(readout(streams)).
pub fn logits(o: Ops, w: *const Weights, c: *const config.Config, s: u64, rows: usize) ops.Error!Tensor {
    const x = try branchInput(o, w.readout, w.norm, s, rows, c.hidden, c.norm_eps);
    return o.project(x, w.head, rows, true);
}

/// Every block on `rows` new tokens' streams, the state advanced by them; the logits of the last `want` rows.
pub fn run(o: Ops, w: *const Weights, c: *const config.Config, s: u64, st: *state.State, rows: usize, want: usize) !Tensor {
    if (st.pos + rows > st.capacity or want == 0 or want > rows) return error.NemochonkStateFull;
    for (w.layers) |l| {
        // a block's scratch is dead once its updates are in the streams
        const mark = o.arena.mark();
        try block(o, l, c, s, st, rows, null, w.staging);
        o.arena.release(mark);
    }
    st.pos += rows;
    st.flip ^= 1;
    return logits(o, w, c, s + streamBytes(rows - want, c.hidden), want);
}
