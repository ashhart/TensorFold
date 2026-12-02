//! The DSA gate's forward again on fresh state (ernie5_5/forward.zig): whole, in chunks and by row, against its pass.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const rig_ = @import("contract_rig.zig");

/// The gate's inputs the forward reads: h, positions, each row's keys before its window, the inverse frequencies.
pub const Inputs = struct { h: u64, posv: u64, icnt: u64, inv: u64, rows: usize };

/// Rows `cuts` at a time from position 0, each call on fresh state: bf16 outputs that differ from `want`.
fn run(rig: *rig_.Rig, k: ernie.forward.Kernels, x: ernie.forward.DsaKernels, c: *const ernie.config.Config, w: *const ernie.weights.Dsa, in: Inputs, cuts: []const usize, want: []const u8) !usize {
    const t = in.rows;
    const m = c.mla;
    const ix = c.index;
    const hidden: usize = c.hidden;
    const heads: usize = m.heads;
    const row: usize = @as(usize, m.kv_lora) + m.rope;
    const list = ernie.index_cuda.window.topk + ernie.index_cuda.window.window;
    const n_part = (list + 511) / 512 * t * heads;
    var b: ernie.forward.DsaBufs = .{
        .cache = try rig.output(t * row * 2),
        .ixk = try rig.output(t * ix.dim * 2),
        .pos = in.posv,
        .icnt = in.icnt,
        .inv = in.inv,
        .qr = try rig.scratch(t * m.q_lora * 2),
        .qrn = try rig.scratch(t * m.q_lora * 2),
        .kv = try rig.scratch(t * row * 2),
        .kvc = try rig.scratch(t * m.kv_lora * 2),
        .kvn = try rig.scratch(t * m.kv_lora * 2),
        .q = try rig.scratch(t * heads * (@as(usize, m.nope) + m.rope) * 2),
        .qa = try rig.scratch(t * heads * row * 2),
        .ixk_raw = try rig.scratch(t * ix.dim * 2),
        .qi_raw = try rig.scratch(t * @as(usize, ix.heads) * ix.dim * 2),
        .qi = try rig.scratch(t * @as(usize, ix.heads) * ix.dim * 2),
        .wts = try rig.scratch(t * @as(usize, ix.heads) * 4),
        .scores = try rig.scratch(t * t * 4),
        .picks = try rig.scratch(t * ernie.index_cuda.window.topk * 4),
        .picked = try rig.scratch(t * 4),
        .tok = try rig.scratch(t * list * 4),
        .cnt = try rig.scratch(t * 4),
        .ol = try rig.scratch(t * heads * m.kv_lora * 2),
        .o = try rig.scratch(t * heads * m.value * 2),
        .ov = try rig.scratch(t * heads * m.value * 2),
        .g = try rig.scratch(t * heads * m.value * 2),
        .y = try rig.scratch(t * heads * m.value * 2),
        .halves = try rig.scratch(2 * t * hidden * 4),
        .parts = .{ .po = try rig.scratch(n_part * m.kv_lora * 4), .pm = try rig.scratch(n_part * 4), .pl = try rig.scratch(n_part * 4) },
    };
    const out = try rig.output(t * hidden * 2);
    var p0: usize = 0;
    for (cuts) |n| {
        b.pos = in.posv + p0 * 4;
        b.icnt = in.icnt + p0 * 4;
        try ernie.forward.dsaAttention(k, x, rig.s, c, w, t, b, in.h + p0 * hidden * 2, out + p0 * hidden * 2, p0, n);
        p0 += n;
    }
    std.debug.assert(p0 == t);
    const got = std.mem.bytesAsSlice(u16, try rig.bytes(out, t * hidden * 2));
    var differ: usize = 0;
    for (got, std.mem.bytesAsSlice(u16, want)) |g, v| differ += @intFromBool(g != v);
    return differ;
}

/// The forward whole, in chunks across the window's edge and the indexer's first choosing row, and row by row.
pub fn compare(rig: *rig_.Rig, a: std.mem.Allocator, k: ernie.forward.Kernels, x: ernie.forward.DsaKernels, w: *const ernie.weights.Dsa, in: Inputs, want: []const u8) ![3]usize {
    var p: ernie.config.Problem = .{};
    const c = try ernie.config.parse(a, ernie.load.config_edit.release_json, &p);
    const ones = try a.alloc(usize, in.rows);
    @memset(ones, 1);
    const choosing = ernie.index_cuda.window.topk + ernie.index_cuda.window.window; // 2,176: first row the top-k cuts
    const chunks = [_]usize{ 1, 127, 1, choosing - 129, in.rows - choosing };
    return .{
        try run(rig, k, x, &c, w, in, &.{in.rows}, want),
        try run(rig, k, x, &c, w, in, &chunks, want),
        try run(rig, k, x, &c, w, in, ones, want),
    };
}
