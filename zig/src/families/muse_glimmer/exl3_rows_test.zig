//! Host tests of #12100: every NAX EXL3 launch of a 1..8-stream verify pass keeps a row's solo SK=8 order.
const std = @import("std");
const t = std.testing;
const mg = @import("muse_glimmer");
const rows_mod = mg.exl3_rows;
const launch = mg.exl3_nax_launch;

const streams_cases = [_]u32{ 1, 2, 4, 5, 6, 8 };
const window_cases = [_]u32{ 1, 2, 3, 8, 15, 16 };
/// Muse Glimmer 1.5: hidden 6656, vocab 202048 padded to 128 for the EXL3 LM head; 96 MiB EXL3 scratch.
const hidden: u32 = 6656;
const strides = [_]u32{ 202048, 202112 };
const scratch_len: usize = 96 << 20;

/// Every launch of a `rows`-row pass with launch cap `cap` is an SK=8 kernel and the launches tile all rows.
fn expectSk8(rows: u32, cap: u32) !void {
    var done: u32 = 0;
    var launches: u32 = 0;
    while (done < rows) : (launches += 1) {
        const n = rows_mod.take(rows, done, cap);
        try t.expect(launch.sk8(launch.kernel(n, .seq_128x64)));
        done += n;
    }
    try t.expectEqual(rows, done);
    try t.expectEqual((rows + rows_mod.piece_rows - 1) / rows_mod.piece_rows, launches);
}

test "the Muse launch cap is the widest SK=8 NAX launch: 64 rows keep the order, 65 rows do not" {
    try t.expectEqual(launch.sk8_rows, rows_mod.piece_rows);
    try t.expect(launch.sk8(launch.kernel(rows_mod.piece_rows, .seq_128x64)));
    try t.expect(!launch.sk8(launch.kernel(rows_mod.piece_rows + 1, .seq_128x64)));
}

test "verify passes of 1, 2, 4, 5, 6 and 8 streams launch every NAX row in its solo SK=8 order" {
    for (streams_cases) |s| for (window_cases) |w| {
        const rows = s * w;
        const exact_pass = rows_mod.exact(s == 1, rows);
        try t.expect(exact_pass or rows == 1);
        // A solo window (<= 16 rows) is one SK=8 launch; the shared pass must match it for every row.
        try t.expect(launch.sk8(launch.kernel(w, .seq_128x64)));
        try expectSk8(rows, rows_mod.piece(rows, exact_pass));
    };
}

test "5+ streams of 16-row windows are 65+ rows, where one launch would leave the SK=8 order (#12100)" {
    for (streams_cases) |s| {
        const rows = s * 16;
        try t.expectEqual(s <= 4, launch.sk8(launch.kernel(rows, .seq_128x64)));
        try t.expect(rows_mod.piece(rows, true) <= rows_mod.piece_rows);
    }
}

test "the LM head of a 1..8-stream verify pass stays fused in SK=8 launches" {
    for (strides) |stride| for (streams_cases) |s| for (window_cases) |w| {
        const lrows = s * w;
        const exact_pass = rows_mod.exact(s == 1, lrows);
        const cap = rows_mod.lmhPiece(hidden, stride, scratch_len, lrows, exact_pass) orelse return error.TestUnfusedHead;
        try t.expectEqual(rows_mod.piece(lrows, exact_pass), cap);
        try expectSk8(lrows, cap);
        try t.expect(rows_mod.lmhBytes(hidden, stride, lrows, cap) <= scratch_len);
    };
}

test "prompt prefill (one slot, at most one logits row) keeps one launch and its fused LM head" {
    for ([_]u32{ 0, 1 }) |logits_rows| try t.expect(!rows_mod.exact(true, logits_rows));
    for ([_]u32{ 1, 64, 65, 128, 2048 }) |rows| try t.expectEqual(rows, rows_mod.piece(rows, false));
    for (strides) |stride| {
        try t.expectEqual(@as(?u32, 1), rows_mod.lmhPiece(hidden, stride, scratch_len, 1, false));
        try t.expectEqual(@as(?u32, null), rows_mod.lmhPiece(hidden, stride, scratch_len, 0, false));
        // Without the cap 123+ rows do not fit; the cap is what keeps 8 streams fused.
        try t.expectEqual(@as(?u32, null), rows_mod.lmhPiece(hidden, stride, scratch_len, 128, false));
    }
}

test "baseChunkRows rounds to 128 once 128 rows fit and never returns 0" {
    try t.expectEqual(@as(u32, 1), rows_mod.baseChunkRows(10, 100));
    try t.expectEqual(@as(u32, 127), rows_mod.baseChunkRows(127 * 8, 8));
    try t.expectEqual(@as(u32, 256), rows_mod.baseChunkRows(300 * 8, 8));
}

fn count(hay: []const u8, needle: []const u8) usize {
    return std.mem.count(u8, hay, needle);
}

test "every Muse NAX EXL3 launch of a pass goes through the launch cap" {
    const fuse = @embedFile("exl3_fuse.zig");
    // q/k/v/gate (one loop), o, gate, up, down: no direct full-pass launch is left.
    try t.expectEqual(@as(usize, 5), count(fuse, "matmulRows(np, e, "));
    try t.expectEqual(@as(usize, 1), count(fuse, "encodeMatmulPrefill("));
    try t.expectEqual(@as(usize, 1), count(fuse, "exl3_rows.take(rows, done, cap)"));
    const cap_line = "const cap = exl3_rows.piece(rows, exl3_rows.exact(sc.single_slot, opt.logits_rows));";
    try t.expectEqual(@as(usize, 1), count(fuse, cap_line));
    const tail = @embedFile("exl3_tail.zig");
    try t.expectEqual(@as(usize, 1), count(tail, "encodeMatmulPrefill(e, lmh_em.mat, nr.kind, nr.buf, nr.offset, rv, lmh_sums, n,"));
    try t.expectEqual(@as(usize, 1), count(tail, "exl3_rows.take(lrows, done, cap)"));
    try t.expectEqual(@as(usize, 1), count(tail, "encodeLinearRows("));
    const fwd = @embedFile("forward.zig");
    try t.expectEqual(@as(usize, 1), count(fwd, cap_line));
    try t.expectEqual(@as(usize, 2), count(fwd, "encodeGroupRows("));
    // The one uncapped group is skipFinalLayerPostKv's K/V-only launch: single slot, no logits rows, never exact.
    try t.expectEqual(@as(usize, 1), count(fwd, "encodeGroup(") + count(fwd, ".encodeExl3("));
    try t.expectEqual(@as(usize, 1), count(fwd, "ex.encodeGroup(k, e, sc.ref(\"x\").at(@as(usize, done) * H * 2), &kv_only,"));
    try t.expectEqual(@as(usize, 3), count(fwd, "}, cap);"));
}
