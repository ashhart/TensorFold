//! Word-for-word regression tests for held and global `tf_fn_idx_select`.
const std = @import("std");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;

/// Exact host oracle: top `top` blocks (higher score first, ties to lower block id) in block order, then tail tokens.
fn selectRef(scores: []const f32, nb: usize, end: usize, top: usize, ratio: usize, out: *std.ArrayList(i32)) !void {
    const order = try gpa.alloc(usize, nb);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, scores, struct {
        fn lt(s: []const f32, a: usize, b: usize) bool {
            return s[a] > s[b] or (s[a] == s[b] and a < b);
        }
    }.lt);
    const keep = try gpa.alloc(bool, nb);
    defer gpa.free(keep);
    @memset(keep, false);
    for (order[0..top]) |b| keep[b] = true;
    for (0..nb) |b| if (keep[b]) for (0..ratio) |j| try out.append(gpa, @intCast(b * ratio + j));
    for (nb * ratio..end) |k| try out.append(gpa, @intCast(k));
}

fn checkSelectBlocks(t: *Rig, comptime blocks: usize, seed: u64) !void {
    var rng: rig.Rng = .{ .state = seed };
    const ratio: usize = 4;
    const top: usize = 512;
    const ends = [_]i32{
        @intCast(blocks * ratio + 3),
        @intCast((blocks - 7) * ratio + 1),
        @intCast(top * ratio + 2), // dense row (complete == top)
        @intCast(33_000 * ratio + 2), // above old 32,768-block held-key limit
        @intCast(2051 * ratio + 3), // three keys per thread, partial stripe
    };
    const rows = ends.len;
    var complete: [rows]i32 = undefined;
    for (&complete, ends) |*c, e| c.* = @divFloor(e, @as(i32, ratio));
    const hscores = try gpa.alloc(f32, rows * blocks);
    defer gpa.free(hscores);
    for (0..rows) |r| for (0..blocks) |b| {
        // Plant ties around the top-512 cutoff (score 0.75) alongside continuous scores and negative values.
        hscores[r * blocks + b] = if (b % 100 == 17) 0.75 else rng.unit();
    };
    // Keep the last complete block and the first 511 of the tied blocks, in block order.
    const tied = hscores[(rows - 1) * blocks ..];
    @memset(tied, 0);
    tied[2050] = 1;
    var d_scores = try t.upload(hscores);
    defer d_scores.free();
    var d_comp = try t.upload(&complete);
    defer d_comp.free();
    var d_ends = try t.upload(&ends);
    defer d_ends.free();
    const key_stride = top * ratio + ratio;
    var d_keys = try t.alloc(rows * key_stride * 4);
    defer d_keys.free();
    try d_keys.fill8(0xff);
    var d_count = try t.alloc(rows * 4);
    defer d_count.free();
    var d_sparse = try t.alloc(rows * 4);
    defer d_sparse.free();
    try t.on.fn_idx_select(
        ptr(?[*]const f32, d_scores),
        @intCast(blocks),
        ptr(?[*]const i32, d_comp),
        ptr(?[*]const i32, d_ends),
        ptr(?[*]i32, d_keys),
        @intCast(key_stride),
        ptr(?[*]i32, d_count),
        ptr(?[*]i32, d_sparse),
        rows,
        top,
        ratio,
        t.stream.handle,
    );
    try t.stream.synchronize();
    const gk = try rig.download(i32, d_keys);
    defer gpa.free(gk);
    const gc = try rig.download(i32, d_count);
    defer gpa.free(gc);
    const gsp = try rig.download(i32, d_sparse);
    defer gpa.free(gsp);
    for (0..rows) |r| {
        const nb: usize = @intCast(complete[r]);
        if (nb <= top) {
            try std.testing.expectEqual(@as(i32, 0), gsp[r]);
            try std.testing.expectEqual(ends[r], gc[r]);
            for (gk[r * key_stride ..][0..key_stride]) |key| try std.testing.expectEqual(@as(i32, -1), key);
            continue;
        }
        var want: std.ArrayList(i32) = .empty;
        defer want.deinit(gpa);
        try selectRef(hscores[r * blocks ..][0..nb], nb, @intCast(ends[r]), top, ratio, &want);
        try std.testing.expectEqual(@as(i32, 1), gsp[r]);
        try std.testing.expectEqual(@as(i32, @intCast(want.items.len)), gc[r]);
        try std.testing.expectEqualSlices(i32, want.items, gk[r * key_stride ..][0..want.items.len]);
        for (gk[r * key_stride ..][want.items.len..key_stride]) |key| try std.testing.expectEqual(@as(i32, -1), key);
    }
}

test "flashnext: tf_fn_idx_select matches reference word-for-word at 65536 (64-key) and 70000 (global fallback) blocks" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    try checkSelectBlocks(t, 65_536, 0x6401);
    try checkSelectBlocks(t, 70_000, 0x6402);
}
