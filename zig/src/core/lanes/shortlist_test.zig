//! Host contract tests for exact drafter head shortlist rescoring: bit parity, tie-breaks, faults, and OOM.
const std = @import("std");
const sl = @import("shortlist.zig");
const t = std.testing;

fn bf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    return @intCast((u +% (0x7FFF + lsb)) >> 16);
}

fn fullLogitBf16(hidden_row: []const u16, head_rows: []const u16, id: usize, hidden: usize) f64 {
    var sum: f64 = 0;
    for (0..hidden) |i| {
        const xv: f32 = @bitCast(@as(u32, hidden_row[i]) << 16);
        const wv: f32 = @bitCast(@as(u32, head_rows[id * hidden + i]) << 16);
        sum += @as(f64, xv) * @as(f64, wv);
    }
    return sum;
}

test "shortlist: config validation, byte savings, and deterministic top-k tie-breaking" {
    const cfg: sl.Config = .{ .k = 64, .vocab = 248320, .hidden = 2048 };
    try cfg.validate();
    const short_bytes = try cfg.shortlistBytes(2);
    const full_bytes = try cfg.fullHeadBytes(2);
    try t.expectEqual(@as(u64, 64 * 2048 * 2), short_bytes);
    try t.expectEqual(@as(u64, 248320 * 2048 * 2), full_bytes);
    try t.expect(full_bytes / short_bytes == 3880);

    try t.expectError(error.ShortlistInvalidK, (sl.Config{ .k = 0, .vocab = 10, .hidden = 4 }).validate());
    try t.expectError(error.ShortlistInvalidK, (sl.Config{ .k = 11, .vocab = 10, .hidden = 4 }).validate());
    try t.expectError(error.ShortlistInvalidShape, (sl.Config{ .k = 2, .vocab = 10, .hidden = 0 }).validate());

    // Exact tie-breaking picks lower token IDs first and rejects non-finite scores.
    const approx = [_]f32{ 1.0, 2.5, 2.5, -1.0, 2.5, 0.5 };
    var ids: [3]u32 = undefined;
    const got = try sl.selectTopK(&approx, &ids);
    try t.expectEqualSlices(u32, &.{ 1, 2, 4 }, got);

    const bad = [_]f32{ 1.0, std.math.nan(f32), 2.0 };
    try t.expectError(error.ShortlistNonFiniteScore, sl.selectTopK(&bad, ids[0..2]));
}

test "shortlist: BF16 and F32 rescoring matches full-head logits bit-for-bit and catches planted fault" {
    const a = t.allocator;
    const cfg: sl.Config = .{ .k = 8, .vocab = 64, .hidden = 32 };
    var prng = std.Random.DefaultPrng.init(362701);
    const rnd = prng.random();

    const h_bf = try a.alloc(u16, cfg.hidden);
    defer a.free(h_bf);
    const h_f32 = try a.alloc(f32, cfg.hidden);
    defer a.free(h_f32);
    for (h_bf, h_f32) |*b, *f| {
        const v = (rnd.float(f32) - 0.5) * 2.0;
        b.* = bf16Bits(v);
        f.* = @bitCast(@as(u32, b.*) << 16);
    }

    const head_bf = try a.alloc(u16, cfg.vocab * cfg.hidden);
    defer a.free(head_bf);
    const head_f32 = try a.alloc(f32, cfg.vocab * cfg.hidden);
    defer a.free(head_f32);
    for (head_bf, head_f32) |*b, *f| {
        const v = (rnd.float(f32) - 0.5) * 1.5;
        b.* = bf16Bits(v);
        f.* = @bitCast(@as(u32, b.*) << 16);
    }

    // Build full-head exact logits and slightly perturbed approximate drafter scores.
    var exact_all: [64]f64 = undefined;
    var approx: [64]f32 = undefined;
    var true_best_id: u32 = 0;
    for (0..cfg.vocab) |id| {
        exact_all[id] = fullLogitBf16(h_bf, head_bf, id, cfg.hidden);
        if (id > 0 and exact_all[id] > exact_all[true_best_id]) true_best_id = @intCast(id);
        approx[id] = @as(f32, @floatCast(exact_all[id])) + (rnd.float(f32) - 0.5) * 0.25;
    }

    var cand_ids: [8]u32 = undefined;
    const picked = try sl.selectTopK(&approx, &cand_ids);
    var out_bf: [8]f64 = undefined;
    var out_f32: [8]f64 = undefined;
    const best_bf = try sl.rescoreBf16(cfg, h_bf, head_bf, picked, &out_bf);
    const best_f32 = try sl.rescoreF32(cfg, h_f32, head_f32, picked, &out_f32);

    try t.expectEqual(best_bf.id, best_f32.id);
    try t.expectEqual(@as(u64, @bitCast(best_bf.logit)), @as(u64, @bitCast(best_f32.logit)));
    try t.expectEqual(true_best_id, best_bf.id);
    for (picked, out_bf, out_f32) |cid, lb, lf| {
        try t.expectEqual(@as(u64, @bitCast(exact_all[cid])), @as(u64, @bitCast(lb)));
        try t.expectEqual(@as(u64, @bitCast(exact_all[cid])), @as(u64, @bitCast(lf)));
    }

    // Duplicate or out-of-range candidates are refused cleanly.
    const dup = [_]u32{ 3, 3 };
    var small_out: [2]f64 = undefined;
    try t.expectError(error.ShortlistDuplicateCandidate, sl.rescoreBf16(cfg, h_bf, head_bf, &dup, &small_out));
    const oob = [_]u32{64};
    try t.expectError(error.ShortlistCandidateOutOfRange, sl.rescoreBf16(cfg, h_bf, head_bf, &oob, small_out[0..1]));

    // Planted control: mutating one channel on the winning head row alters the rescored logit.
    const row_start = @as(usize, best_bf.id) * cfg.hidden;
    const orig = head_bf[row_start];
    head_bf[row_start] = bf16Bits(@as(f32, @bitCast(@as(u32, orig) << 16)) + 3.0);
    defer head_bf[row_start] = orig;
    var fault_out: [8]f64 = undefined;
    const fault_best = try sl.rescoreBf16(cfg, h_bf, head_bf, picked, &fault_out);
    try t.expect(@as(u64, @bitCast(fault_best.logit)) != @as(u64, @bitCast(best_bf.logit)));
}

test "shortlist: selectAndRescoreBf16 frees cleanly across all OOM points" {
    const a = t.allocator;
    const cfg: sl.Config = .{ .k = 4, .vocab = 8, .hidden = 4 };
    const approx = [_]f32{ 0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6 };
    const h = [_]u16{ bf16Bits(1.0), bf16Bits(-0.5), bf16Bits(0.25), bf16Bits(2.0) };
    var head: [32]u16 = undefined;
    for (&head, 0..) |*v, i| v.* = bf16Bits(@as(f32, @floatFromInt(i % 7)) * 0.25);

    var fail_idx: usize = 0;
    while (fail_idx < 4) : (fail_idx += 1) {
        var fail = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx, .resize_fail_index = 0 });
        if (sl.selectAndRescoreBf16(fail.allocator(), cfg, &approx, &h, &head)) |res_val| {
            var res = res_val;
            defer res.deinit(fail.allocator());
            try t.expectEqual(@as(usize, 4), res.ids.len);
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
            try t.expectEqual(fail.allocated_bytes, fail.freed_bytes);
        }
    }
}
