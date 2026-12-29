//! Shared CUDA launch wrappers for the Liquid families (LFM2.5-24B-A2B and LFM3).
const std = @import("std");
const cuda = @import("cuda");

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

/// Positions a KV page holds (nemotron_attention.cu's PAGE and prefill_attention_rows.cuh's 512).
pub const page = 512;
/// Streams one shared-window attention launch takes (nemotron_attention.cu's MAXSEG).
pub const max_segs = 8;
/// Query rows one prefill attention block handles.
pub const pattn_rows = 32;

/// nemotron_attention.cu's AttnSegs: each stream's caches, position, page table and first row.
pub const AttnSegs = extern struct {
    kc: [max_segs]u64,
    vc: [max_segs]u64,
    meta: [max_segs]u64,
    pt: [max_segs]u64,
    ps: i64,
    row0: [max_segs]c_int,
    n: c_int,
};

/// Per-family geometry needed by shared Liquid CUDA launch wrappers.
pub const Shape = struct {
    hidden: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    pattn_smem: u32,
};

fn int(x: usize) c_int {
    return @intCast(x);
}

/// Attention softmax scale: head_dim^-0.5.
pub fn scale(comptime head_dim: usize) f32 {
    return 1.0 / @sqrt(@as(f32, head_dim));
}

pub fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void {
    const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
    try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem }, s, a);
}

/// Short conv over bcx [rows, 3 hidden]: each row's slot and offset; a slot's state rows every `ss`.
pub fn convRows(
    comptime shape: Shape,
    f: Function,
    s: Stream,
    bcx: u64,
    w: u64,
    state: u64,
    ss: usize,
    slot: u64,
    off: u64,
    y: u64,
    snap: ?u64,
    snap0: usize,
    rows: usize,
) !void {
    var a: Args = .{};
    for ([_]u64{ bcx, w, state, slot, off, y, snap orelse 0 }) |v| a.add(v);
    a.add(int(snap0));
    a.add(int(shape.hidden));
    a.add(@as(i64, @intCast(ss)));
    try go(f, s, .{ rows, shape.hidden / 256, 1 }, 256, 0, &a);
}

/// Each stream k's conv states (every conv layer) set to its snapshot row rows[k] (int32; < 0: kept).
pub fn commitRows(
    comptime shape: Shape,
    f: Function,
    s: Stream,
    state: u64,
    snap: u64,
    slots: u64,
    rows: u64,
    streams: usize,
    layers: usize,
    state_stride: usize,
    snap_stride: usize,
    ss: usize,
) !void {
    if (streams == 0) return;
    var a: Args = .{};
    for ([_]u64{ state, snap, slots, rows }) |v| a.add(v);
    a.add(int(shape.hidden));
    a.add(@as(i64, @intCast(state_stride)));
    a.add(@as(i64, @intCast(snap_stride)));
    a.add(@as(i64, @intCast(ss)));
    try go(f, s, .{ layers, streams, 1 }, 256, 0, &a);
}

/// out [rows, f_dim] = bf16(bf16(silu(gate)) * up) from rows gate | up [rows, 2 f_dim] (lfm2.cu).
pub fn siluMul(f: Function, s: Stream, g: u64, out: u64, rows: usize, f_dim: usize) !void {
    var a: Args = .{};
    a.add(g);
    a.add(out);
    a.add(int(f_dim));
    try go(f, s, .{ rows, (f_dim + 255) / 256, 1 }, 256, 0, &a);
}

/// Rows k, v (kv [rows, 2 kv width]) into each stream's pages at its position on.
pub fn kvWrite(comptime shape: Shape, f: Function, s: Stream, sg: AttnSegs, kv: u64, rows: usize) !void {
    var a: Args = .{};
    a.add(sg);
    a.add(kv);
    a.add(int(2 * shape.kv_heads * shape.head_dim));
    a.add(@as(c_int, 0));
    a.add(int(shape.kv_heads * shape.head_dim));
    try go(f, s, .{ rows, 1, 1 }, 256, 0, &a);
}

/// Decode rows: q [rows, heads, head_dim] over each stream's pages in 512-key chunks, merged in order.
pub fn attend(
    comptime shape: Shape,
    chunk_fn: Function,
    merge_fn: Function,
    s: Stream,
    sg: AttnSegs,
    q: u64,
    po: u64,
    pm: u64,
    pl: u64,
    out: u64,
    xs: u64,
    rows: usize,
    nch: usize,
    z: usize,
) !void {
    const h = shape.query_heads;
    const hk = shape.kv_heads;
    const g = h / hk;
    var a: Args = .{};
    a.add(sg);
    a.add(q);
    for ([_]u64{ po, pm, pl }) |v| a.add(v);
    for ([_]usize{ h * shape.head_dim, h, hk, g, page, nch }) |v| a.add(int(v));
    a.add(scale(shape.head_dim));
    try go(chunk_fn, s, .{ rows, hk, z }, 256, 0, &a);
    var b: Args = .{};
    b.add(sg);
    for ([_]u64{ po, pm, pl, out, xs }) |v| b.add(v);
    for ([_]usize{ h, hk, g, page, nch }) |v| b.add(int(v));
    try go(merge_fn, s, .{ rows, hk, 1 }, 256, 0, &b);
}

/// A prompt chunk's rows at positions p0.. against its stream's pages (filled through them).
pub fn prompt(
    comptime shape: Shape,
    pattn_fn: Function,
    s: Stream,
    q: u64,
    kc: u64,
    vc: u64,
    out: u64,
    p0: usize,
    rows: usize,
    pt: u64,
    ps: usize,
) !void {
    const g = shape.query_heads / shape.kv_heads;
    var a: Args = .{};
    for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
    for ([_]usize{ p0, rows, shape.query_heads, shape.kv_heads, g }) |v| a.add(int(v));
    a.add(scale(shape.head_dim));
    a.add(pt);
    a.add(@as(i64, @intCast(ps)));
    try go(pattn_fn, s, .{ (rows + pattn_rows - 1) / pattn_rows, shape.kv_heads * (g / 4), 1 }, 256, shape.pattn_smem, &a);
}

test "liquid cuda_kernels: shared AttnSegs ABI and attention scale" {
    try std.testing.expectEqual(@as(usize, 512), page);
    try std.testing.expectEqual(@as(usize, 8), max_segs);
    try std.testing.expectEqual(@as(usize, 304), @sizeOf(AttnSegs));
    try std.testing.expectEqual(@as(f32, 0.125), scale(64));
    try std.testing.expectEqual(@as(f32, 1.0 / @sqrt(@as(f32, 128))), scale(128));
}
