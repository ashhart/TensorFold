//! The dense DFlash2 head's readback: every stacked row's top-k and selector projection, in one launch and one wait.
const std = @import("std");
const cuda = @import("cuda");
const df = @import("dflash");
const ops = @import("dflash2_ops.zig");

const op = df.operators;
const Topk = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };

/// A lattice for each of `out`'s streams from its equal share of the rows, the share's first `skip` rows left out.
pub fn read(o: *ops.Ops, h: op.Head, projected: op.View, c: df.config.Config, skip: usize, out: []op.Lattice) !void {
    const logits = try o.dense(h.logits);
    const hidden = try o.dense(projected);
    const rows = logits.rows;
    const share = rows / @max(1, out.len);
    const k: usize = c.topk;
    if (h.token_ids != null or hidden.width != c.rank or hidden.rows != rows or k > 16 or rows > ops.block_rows or rows == 0 or share * out.len != rows or share <= skip) return error.DraftOperatorShape;
    var args: cuda.Args = .{};
    args.add(logits.ptr);
    args.add(Topk{ .rows = @intCast(rows), .vocab = @intCast(logits.width), .k = c.topk, .stride = @intCast(logits.stride) });
    args.add(o.small.ptr + ops.at_vals);
    args.add(o.small.ptr + ops.at_top);
    try o.launch(o.topk_fn, @intCast(rows), 1, 256, &args);
    const unary = try o.a.alloc(f32, rows * k);
    defer o.a.free(unary);
    const ids = try o.a.alloc(u32, rows * k);
    defer o.a.free(ids);
    const raw = try o.a.alloc(u16, rows * c.rank);
    defer o.a.free(raw);
    try o.t.s.synchronize();
    try o.small.download(ops.at_vals, std.mem.sliceAsBytes(unary));
    try o.small.download(ops.at_top, std.mem.sliceAsBytes(ids));
    const rows_buf: cuda.DeviceBuffer = .{ .d = o.t.d, .ptr = hidden.ptr, .len = raw.len * 2, .borrowed = true };
    try rows_buf.download(0, std.mem.sliceAsBytes(raw));
    var made: usize = 0;
    errdefer for (out[0..made]) |*l| l.deinit();
    for (out, 0..) |*l, i| {
        const at = i * share + skip;
        const n = share - skip;
        l.* = try one(o.a, c, ids[at * k ..][0 .. n * k], unary[at * k ..][0 .. n * k], raw[at * c.rank ..][0 .. n * c.rank]);
        made += 1;
        try l.check(c);
    }
    for (o.caches) |*x| x.staged = null; // the frame is read back and every lattice holds: a staged range is kept
}

fn one(a: std.mem.Allocator, c: df.config.Config, ids: []const u32, scores: []const f32, raw: []const u16) !op.Lattice {
    const candidates = try a.dupe(u32, ids);
    errdefer a.free(candidates);
    const unary = try a.dupe(f32, scores);
    errdefer a.free(unary);
    const projected = try a.alloc(f32, raw.len);
    for (projected, raw) |*f, r| f.* = @bitCast(@as(u32, r) << 16);
    return .{ .gpa = a, .depth = @intCast(ids.len / c.topk), .topk = c.topk, .rank = c.rank, .candidates = candidates, .unary = unary, .projected = projected };
}
