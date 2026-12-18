//! Engram prompt pass encoding and host-layer lookup helpers for DeepSeek-V4.1 Metal.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const ctx_ = @import("ctx.zig");
const forward = @import("forward.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const pb = @import("prompt_bufs.zig");
const pl = @import("prompt_layer.zig");

const Config = host.config.Config;
const Ref = ctx_.Ref;
const eng = pipelines.engram;
const cv = ctx_.cv;
const plus = ctx_.plus;

/// forward.zig's step (bf16 rows in, from act_quant), wkv on the prompt MMA, into chunk rows [r0, r0 + rows).
pub fn encode(b: *const pb.Bufs, x: *const pl.Px, e: mtl.ComputeEncoder, l: *const weights.Layer, li: usize, streams: Ref, r0: u32, rows: u32) !void {
    const w = l.engram orelse return error.EngramWeightsMissing;
    const ep = &x.p.engram;
    const call = forward.engramCall(x.c, rows);
    // an EXL3 pack's wkv is a trellis group, its dense sibling bf16, the release's an FP8 projection
    const x3: ?weights.X3Matrix = if (l.x3) |*m| m.m.engram_wkv else null;
    const bf16: ?weights.DenseHalf = if (l.x3 != null) w.wkv_bf16 else null;
    if (l.x3 != null and x3 == null and bf16 == null) return error.EngramWeightsMissing;
    if (x3 != null and bf16 != null) return error.BadEngramShape;
    if ((x3 != null or bf16 != null) and (w.wkv.n != 0 or w.wkv.k != 0)) return error.BadEngramShape;
    const kn = if (x3) |v| [2]usize{ v.k, v.n } else if (bf16) |v| [2]usize{ v.k, v.n } else [2]usize{ w.wkv.k, w.wkv.n };
    if (kn[0] != call.cols * eng.head or kn[1] != call.n) return error.BadEngramShape;
    const st = plus(streams, @as(usize, r0) * 8 * x.c.hidden);
    try eng.encodeAq(ep, e, cv(eng.Ref, plus(b.rows[li], @as(usize, r0) * kn[0] * 2)), cv(eng.Ref, b.emb), call);
    e.barrier();
    const mma = pipelines.fp8_mma;
    if (x3) |v| {
        try x.x3Proj(e, v, b.emb, b.ekv, rows, false);
    } else if (bf16) |v| {
        try x.mv(e, b.emb, v.w, b.ekv, rows, v.k, v.n, false);
    } else try mma.encode(&x.p.mma, e, cv(mma.Ref, b.emb), cv(mma.Ref, w.wkv.w), cv(mma.Ref, w.wkv.s), cv(mma.Ref, b.ekv), .{ .k = w.wkv.k, .n = w.wkv.n, .rows = rows, .out = .bf16 });
    e.barrier();
    try eng.encodeGate(ep, e, cv(eng.Ref, st), cv(eng.Ref, b.ekv), cv(eng.Ref, w.q), cv(eng.Ref, w.k), cv(eng.Ref, plus(b.mask, r0)), cv(eng.Ref, b.gate), call);
    e.barrier();
    try eng.encodeAdd(ep, e, cv(eng.Ref, st), cv(eng.Ref, b.ekv), cv(eng.Ref, b.gate), cv(eng.Ref, st), call);
    e.barrier();
}

/// The Engram layer the encoder meets first (its reads start before the first commit).
pub fn firstEngram(c: *const Config) usize {
    return std.mem.indexOfMin(u32, c.engram_layers.items());
}

/// The host's index of the config's Engram layer index `li`.
pub fn hostIndex(l: forward.Lookup, c: *const Config, li: usize) ?usize {
    return std.mem.indexOfScalar(u32, l.host.layer_ids, c.engram_layers.items()[li]);
}
