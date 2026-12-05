//! The HCA gate's forward again on fresh state (ernie5_5/forward.zig): whole, in chunks and by row, against its pass.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const rig_ = @import("contract_rig.zig");

const hh = ernie.hca_cuda.hca;

/// The gate's device inputs the forward reads: h and YaRN's frequencies; its list width and chunks.
pub const Inputs = struct { h: u64, freq: u64, rows: usize, w: usize, nch: usize };

/// Rows `cuts` at a time from position 0, each call on fresh state with rings as wide as its widest call: bf16
/// outputs that differ from `want`.
fn run(rig: *rig_.Rig, a: std.mem.Allocator, k: ernie.forward.Kernels, c: *const ernie.config.Config, w: *const ernie.weights.Hca, in: Inputs, posv: u64, cuts: []const usize, want: []const u8) !usize {
    const t = in.rows;
    const hd: usize = c.hca.head_dim;
    const heads: usize = c.hca.heads;
    const g_wide: usize = @as(usize, c.hca.o_groups) * c.hca.o_lora;
    const hidden: usize = c.hidden;
    const store: ernie.state.Store = .{ .positions = @intCast(t), .chunk = @intCast(std.mem.max(usize, cuts)) };
    const n_part = in.nch * t * heads;
    // the lists on the store's rings (the gate's own when nothing wraps)
    const tok = try a.alloc(i32, t * in.w);
    const cnt = try a.alloc(i32, t);
    try store.lists(0, t, in.w, tok, cnt);
    var b: ernie.forward.HcaBufs = .{
        .store = try rig.output(store.rows() * hd * 2),
        .st = try rig.output(store.stRing() * 2 * hd * 4),
        .st_wrap = try rig.scratch(store.chunk * 2 * hd * 4),
        .pos = posv,
        .block_pos = posv,
        .tok = try rig.input(std.mem.sliceAsBytes(tok)),
        .cnt = try rig.input(std.mem.sliceAsBytes(cnt)),
        .freq = in.freq,
        .qr = try rig.scratch(t * c.hca.q_lora * 2),
        .kv = try rig.scratch(t * hd * 2),
        .qrn = try rig.scratch(t * c.hca.q_lora * 2),
        .kvn = try rig.scratch(t * hd * 2),
        .q = try rig.scratch(t * heads * hd * 2),
        .qn = try rig.scratch(t * heads * hd * 2),
        .o = try rig.scratch(t * heads * hd * 2),
        .ov = try rig.scratch(t * heads * hd * 2),
        .oi = try rig.scratch(t * heads * hd * 2),
        .zt = try rig.scratch(t * c.hca.o_lora * 2),
        .z = try rig.scratch(t * g_wide * 2),
        .g = try rig.scratch(t * g_wide * 2),
        .y = try rig.scratch(t * g_wide * 2),
        .halves = try rig.scratch(2 * t * hidden * 4),
        .parts = .{ .po = try rig.scratch(n_part * hd * 4), .pm = try rig.scratch(n_part * 4), .pl = try rig.scratch(n_part * 4) },
    };
    const out = try rig.output(t * hidden * 2);
    const base = b;
    var p0: usize = 0;
    for (cuts) |n| {
        // the call's rows: positions p0 .., their lists, and the first block they finish
        b.pos = posv + p0 * 4;
        b.block_pos = posv + ernie.state.blocks(p0, n).first * hh.ratio * 4;
        b.tok = base.tok + p0 * in.w * 4;
        b.cnt = base.cnt + p0 * 4;
        try ernie.forward.hcaAttention(k, rig.s, c, w, store, b, in.h + p0 * hidden * 2, out + p0 * hidden * 2, p0, n, .{ .w = in.w, .nch = in.nch });
        p0 += n;
    }
    std.debug.assert(p0 == t);
    const got = std.mem.bytesAsSlice(u16, try rig.bytes(out, t * hidden * 2));
    var differ: usize = 0;
    for (got, std.mem.bytesAsSlice(u16, want)) |x, y| differ += @intFromBool(x != y);
    return differ;
}

/// The forward whole, in chunks across both block ends, row by row (rings of 128) and 60 rows at a time (rings of 187
/// and 256 rows, its last call wrapping the compressor's): each bf16 output against the pass's `want`.
pub fn compare(rig: *rig_.Rig, a: std.mem.Allocator, k: ernie.forward.Kernels, w: *const ernie.weights.Hca, in: Inputs, want: []const u8) ![4]usize {
    var p: ernie.config.Problem = .{};
    const c = try ernie.config.parse(a, ernie.load.config_edit.release_json, &p);
    const posv_host = try a.alloc(i32, in.rows);
    for (posv_host, 0..) |*v, i| v.* = @intCast(i);
    const posv = try rig.input(std.mem.sliceAsBytes(posv_host));
    const ones = try a.alloc(usize, in.rows);
    @memset(ones, 1);
    const chunks = [_]usize{ 1, 127, 1, in.rows - 129 }; // rows 1 .. 127 end block 0, row 128 alone, the rest past 255
    if (in.rows != 260) return error.HcaRows; // the sixties below: 0 .. 239, then 240 .. 259 across the ring's end
    const sixties = [_]usize{ 60, 60, 60, 60, 20 };
    return .{
        try run(rig, a, k, &c, w, in, posv, &.{in.rows}, want),
        try run(rig, a, k, &c, w, in, posv, &chunks, want),
        try run(rig, a, k, &c, w, in, posv, ones, want),
        try run(rig, a, k, &c, w, in, posv, &sixties, want),
    };
}
