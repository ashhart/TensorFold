//! Host bit-exact parity tests for QSA 4-launch radix select and MoE route_topk/compact/combine fast kernels.
const std = @import("std");
const cf = @import("xpu_ctrl_fast.zig");

const t = std.testing;
const qsa_top: usize = 512;
const qsa_idw: usize = 2052;
const qsa_parts: usize = cf.qsa_parts;
const qsa_bins: usize = cf.qsa_bins;

fn orderKey(v: f32) u32 {
    const bits: u32 = @bitCast(v);
    return if ((bits & 0x8000_0000) != 0) ~bits else (bits | 0x8000_0000);
}

fn coarseBin(key: u32) u32 {
    return if ((key & 0x8000_0000) != 0) ((key >> 20) & 0x7ff) else 0;
}

const SelOut = struct { nkr: i32, spr: i32 };

fn refSelect(a: std.mem.Allocator, scores: []const f32, pos0: usize, r: usize, ids: []i32) !SelOut {
    @memset(ids, -1);
    const end = pos0 + r + 1;
    const complete = end / 4;
    if (complete <= qsa_top) return .{ .nkr = @intCast(end), .spr = 0 };
    const sorted = try a.alloc(u32, complete);
    defer a.free(sorted);
    for (0..complete) |b| sorted[b] = orderKey(scores[b]);
    std.mem.sortUnstable(u32, sorted, {}, std.sort.desc(u32));
    const cut = sorted[qsa_top - 1];
    var out_at: usize = 0;
    for ([_]bool{ false, true }) |eq_pass| {
        for (0..complete) |b| {
            if (out_at == qsa_top * 4) break;
            const k = orderKey(scores[b]);
            if (if (eq_pass) k != cut else k <= cut) continue;
            for (0..4) |j| ids[out_at + j] = @intCast(4 * b + j);
            out_at += 4;
        }
    }
    for (0..(end - 4 * complete)) |j| ids[qsa_top * 4 + j] = @intCast(4 * complete + j);
    return .{ .nkr = @intCast(qsa_top * 4 + (end - 4 * complete)), .spr = 1 };
}

fn fastSelect(a: std.mem.Allocator, scores: []const f32, pos0: usize, r: usize, ids: []i32) !SelOut {
    @memset(ids, -1);
    const end = pos0 + r + 1;
    const complete = end / 4;
    if (complete <= qsa_top) return .{ .nkr = @intCast(end), .spr = 0 };
    var gh: [qsa_bins]i32 = @splat(0);
    const clen = (complete + qsa_parts - 1) / qsa_parts;
    for (0..qsa_parts) |p| {
        const lo = @min(complete, p * clen);
        const hi = @min(complete, lo + clen);
        for (lo..hi) |b| gh[coarseBin(orderKey(scores[b]))] += 1;
    }
    var win: u32 = 0;
    var above: i32 = 0;
    var bi: usize = qsa_bins;
    while (bi > 0) {
        bi -= 1;
        if (above < qsa_top and above + gh[bi] >= qsa_top) {
            win = @intCast(bi);
            break;
        }
        above += gh[bi];
    }
    var cand = std.ArrayList(u32).empty;
    defer cand.deinit(a);
    var gt1: [qsa_parts]i32 = @splat(0);
    var cpre: [qsa_parts + 1]usize = @splat(0);
    for (0..qsa_parts) |p| {
        const lo = @min(complete, p * clen);
        const hi = @min(complete, lo + clen);
        for (lo..hi) |b| {
            const k = orderKey(scores[b]);
            const h = coarseBin(k);
            if (h > win) gt1[p] += 1 else if (h == win) try cand.append(a, k);
        }
        cpre[p + 1] = cand.items.len;
    }
    var cut: u32 = if (win != 0) ((0x800 | win) << 20) else 0;
    var need: i32 = @as(i32, qsa_top) - above;
    const passes: usize = if (win != 0) 3 else 4;
    for (0..passes) |pass| {
        const sh: u5 = if (win != 0) (if (pass == 0) 12 else if (pass == 1) 4 else 0) else @intCast(24 - 8 * pass);
        const wd: u5 = if (win != 0 and pass == 2) 4 else 8;
        const dmask: u32 = (@as(u32, 1) << wd) - 1;
        const top_bit: u6 = @as(u6, sh) + @as(u6, wd);
        var hist: [256]i32 = @splat(0);
        for (cand.items) |k| {
            if (top_bit >= 32 or (k >> @intCast(top_bit)) == (cut >> @intCast(top_bit))) {
                hist[(k >> sh) & dmask] += 1;
            }
        }
        var d: usize = @as(usize, 1) << wd;
        var ab: i32 = 0;
        while (d > 0) {
            d -= 1;
            if (ab < need and ab + hist[d] >= need) {
                cut |= @as(u32, @intCast(d)) << sh;
                need -= ab;
                break;
            }
            ab += hist[d];
        }
    }
    var gt_off: [qsa_parts]usize = undefined;
    var eq_off: [qsa_parts]usize = undefined;
    var gt_sum: usize = 0;
    var eq_sum: usize = 0;
    for (0..qsa_parts) |p| {
        gt_off[p] = gt_sum;
        eq_off[p] = eq_sum;
        var gtc: usize = @intCast(gt1[p]);
        var eqc: usize = 0;
        for (cand.items[cpre[p]..cpre[p + 1]]) |k| {
            if (k > cut) gtc += 1 else if (k == cut) eqc += 1;
        }
        gt_sum += gtc;
        eq_sum += eqc;
    }
    const rem: usize = qsa_top - gt_sum;
    for (0..qsa_parts) |p| {
        const lo = @min(complete, p * clen);
        const hi = @min(complete, lo + clen);
        var ga = gt_off[p];
        var ea = eq_off[p];
        for (lo..hi) |b| {
            const k = orderKey(scores[b]);
            if (k > cut) {
                for (0..4) |j| ids[ga * 4 + j] = @intCast(4 * b + j);
                ga += 1;
            } else if (k == cut) {
                if (ea < rem) {
                    for (0..4) |j| ids[(gt_sum + ea) * 4 + j] = @intCast(4 * b + j);
                }
                ea += 1;
            }
        }
    }
    for (0..(end - 4 * complete)) |j| ids[qsa_top * 4 + j] = @intCast(4 * complete + j);
    return .{ .nkr = @intCast(qsa_top * 4 + (end - 4 * complete)), .spr = 1 };
}

test "QSA 4-launch radix select matches stock bit-for-bit including ties, negatives and NaN/Inf" {
    var prng = std.Random.DefaultPrng.init(0xcafe_babe);
    const rng = prng.random();
    const lens = [_]usize{ 2048, 2055, 4097, 8211 };
    for (lens) |pos0| {
        const nb = (pos0 + 4) / 4;
        const scores = try t.allocator.alloc(f32, nb);
        defer t.allocator.free(scores);
        for (scores, 0..) |*x, i| {
            x.* = if (i % 7 == 0) -0.25 else @as(f32, @floatFromInt(rng.intRangeAtMost(i16, -20, 20))) * 0.25;
        }
        if (nb >= 6) {
            scores[0] = -std.math.inf(f32);
            scores[1] = std.math.inf(f32);
            scores[2] = @bitCast(@as(u32, 0x7fc0_0001));
            scores[3] = @bitCast(@as(u32, 0xffc0_0001));
            scores[4] = -0.0;
            scores[5] = 0.0;
        }
        var ref_ids: [qsa_idw]i32 = undefined;
        var fast_ids: [qsa_idw]i32 = undefined;
        const r_ref = try refSelect(t.allocator, scores, pos0, 0, &ref_ids);
        const r_fast = try fastSelect(t.allocator, scores, pos0, 0, &fast_ids);
        try t.expectEqual(r_ref, r_fast);
        try t.expectEqualSlices(i32, &ref_ids, &fast_ids);
    }
}

test "MoE route_topk and 1..16-row compact bit-exact tie and slot ordering" {
    var prng = std.Random.DefaultPrng.init(0x1337_9001);
    const rng = prng.random();
    const experts: usize = 256;
    const topk: usize = 8;
    const slots: usize = 9;
    var logits: [experts + 1]f32 = undefined;
    for (0..experts) |i| logits[i] = @as(f32, @floatFromInt(rng.intRangeAtMost(i16, -4, 4)));
    logits[experts] = 0.75;
    var ref_pick: [topk]usize = undefined;
    var fast_pick: [topk]usize = undefined;
    var used: [experts]bool = @splat(false);
    for (0..topk) |k| {
        var bv: f32 = -std.math.inf(f32);
        var bi: usize = std.math.maxInt(usize);
        for (0..experts) |i| {
            if (!used[i] and (logits[i] > bv or (logits[i] == bv and i < bi))) {
                bv = logits[i];
                bi = i;
            }
        }
        used[bi] = true;
        ref_pick[k] = bi;
    }
    var lane_vals: [16][experts / 16]f32 = undefined;
    for (0..16) |l| for (0..experts / 16) |j| {
        lane_vals[l][j] = logits[j * 16 + l];
    };
    for (0..topk) |k| {
        var win_v: f32 = -std.math.inf(f32);
        var win_i: usize = std.math.maxInt(usize);
        for (0..16) |l| {
            var bv: f32 = -std.math.inf(f32);
            var bi: usize = std.math.maxInt(usize);
            for (0..experts / 16) |j| {
                const idx = j * 16 + l;
                if (lane_vals[l][j] > bv or (lane_vals[l][j] == bv and idx < bi)) {
                    bv = lane_vals[l][j];
                    bi = idx;
                }
            }
            if (bv > win_v or (bv == win_v and bi < win_i)) {
                win_v = bv;
                win_i = bi;
            }
        }
        lane_vals[win_i % 16][win_i / 16] = -std.math.inf(f32);
        fast_pick[k] = win_i;
    }
    try t.expectEqualSlices(usize, &ref_pick, &fast_pick);
    // Verify 1..16-row popcount compaction preserves exact ascending slot order per row.
    const rows: usize = 12;
    var picks: [rows * slots]i32 = undefined;
    for (0..rows) |r| {
        for (0..topk) |s| picks[r * slots + s] = @intCast((r * 7 + s * 13) % experts);
        picks[r * slots + topk] = @intCast(experts);
    }
    var emask: [experts]u32 = @splat(0);
    var rmask: [16]u32 = @splat(0);
    for (0..rows) |r| for (0..topk) |s| {
        const e: usize = @intCast(picks[r * slots + s]);
        emask[e] |= @as(u32, 1) << @intCast(r);
        rmask[r] |= @as(u32, 1) << @intCast(s);
    };
    var estart: [experts]usize = @splat(0);
    var total: usize = 0;
    for (0..experts) |e| {
        estart[e] = total;
        total += @popCount(emask[e]);
    }
    var active: [rows * topk]i32 = undefined;
    var row_list: [rows * slots]i32 = @splat(-1);
    for (0..rows) |r| for (0..topk) |s| {
        const e: usize = @intCast(picks[r * slots + s]);
        const pair = estart[e] + @popCount(emask[e] & ((@as(u32, 1) << @intCast(r)) - 1));
        active[pair] = @intCast((r << 14) | (s << 10) | e);
        row_list[r * slots + @popCount(rmask[r] & ((@as(u32, 1) << @intCast(s)) - 1))] = @intCast(pair);
    };
    for (0..rows) |r| {
        for (0..topk) |s| {
            const pair: usize = @intCast(row_list[r * slots + s]);
            try t.expectEqual(@as(usize, s), @as(usize, @intCast((active[pair] >> 10) & 0xf)));
            try t.expectEqual(picks[r * slots + s], active[pair] & 0x3ff);
        }
        try t.expectEqual(@as(i32, -1), row_list[r * slots + topk]);
    }
}

const H = @FieldType(cf.Kernels, "route_topk");

const FakeDev = struct {
    k: struct { route_topk: H, moe_compact: H, moe_combine: H, qsa_select: H },
    kf_ctrl: ?cf.Kernels = null,
    seen: [4]H = @splat(null),
    n: usize = 0,
    pub fn launch(self: *FakeDev, k: H, _: @import("ze").GroupCount, _: anytype) !void {
        self.seen[self.n] = k;
        self.n += 1;
    }
};

fn handle(v: usize) H {
    return @ptrFromInt(v);
}

const stock: @FieldType(FakeDev, "k") = .{ .route_topk = handle(0x100), .moe_compact = handle(0x200), .moe_combine = handle(0x300), .qsa_select = handle(0x400) };
const fast: cf.Kernels = .{ .route_topk = handle(0x1100), .moe_compact = handle(0x1200), .moe_combine = handle(0x1300), .qsa_hist = handle(0x1400), .qsa_collect = handle(0x1500), .qsa_refine = handle(0x1600), .qsa_emit = handle(0x1700) };

test "flashnext xpu ctrl fast: off unless XPU_CTRL_FAST=1, and off launches main's kernels" {
    const o: @import("xpu_engine.zig").Options = .{};
    try std.testing.expect(!o.ctrl_fast);
    const unloaded = std.meta.fieldInfo(@import("xpu_store.zig").Dev, .kf_ctrl).attrs.defaultValue(?cf.Kernels).?;
    try std.testing.expect(unloaded == null);
    var d: FakeDev = .{ .k = stock };
    for ([_]usize{ 1, 16, 17, 64 }) |rows| {
        const m = cf.moeKernels(&d, rows);
        try std.testing.expectEqual(stock.route_topk, m.route_topk);
        try std.testing.expectEqual(stock.moe_compact, m.moe_compact);
        try std.testing.expectEqual(stock.moe_combine, m.moe_combine);
    }
    var dummy: [4]u32 = @splat(0);
    const p: *anyopaque = &dummy;
    try cf.qsaSelect(&d, null, p, 4096, 16, p, p, p, 2048);
    try std.testing.expectEqual(@as(usize, 1), d.n);
    try std.testing.expectEqual(stock.qsa_select, d.seen[0]);
}

test "flashnext xpu ctrl fast: on, the radix select runs past 512 blocks and compact stays stock past 16 rows" {
    var d: FakeDev = .{ .k = stock, .kf_ctrl = fast };
    try std.testing.expectEqual(fast.moe_compact, cf.moeKernels(&d, 16).moe_compact);
    try std.testing.expectEqual(stock.moe_compact, cf.moeKernels(&d, 17).moe_compact);
    try std.testing.expectEqual(fast.route_topk, cf.moeKernels(&d, 17).route_topk);
    var dummy: [4]u32 = @splat(0);
    const p: *anyopaque = &dummy;
    const q: cf.QsaScratch = .{ .hist = p, .cand = p, .cnt = p, .win = p, .meta = p, .offs = p };
    try cf.qsaSelect(&d, q, p, 4096, 16, p, p, p, 2048);
    try std.testing.expectEqual(@as(usize, 4), d.n);
    try std.testing.expectEqual(fast.qsa_emit, d.seen[3]);
    d.n = 0;
    try cf.qsaSelect(&d, q, p, 100, 16, p, p, p, 2048);
    try std.testing.expectEqual(stock.qsa_select, d.seen[0]);
    d.n = 0;
    try cf.qsaSelect(&d, null, p, 4096, 16, p, p, p, 2048);
    try std.testing.expectEqual(stock.qsa_select, d.seen[0]);
}
