//! Host bit-exact parity tests for single-launch SLM QSA top-512 select and MoE control fast kernels.
const std = @import("std");
const cf = @import("xpu_ctrl_fast.zig");

const t = std.testing;
const qsa_top: usize = 512;
const qsa_idw: usize = 2052;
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

fn slmTopk512Select(a: std.mem.Allocator, scores: []const f32, pos0: usize, r: usize, ids: []i32) !SelOut {
    @memset(ids, -1);
    const end = pos0 + r + 1;
    const comp = end / 4;
    if (comp <= qsa_top) return .{ .nkr = @intCast(end), .spr = 0 };
    var hist: [qsa_bins]u32 = @splat(0);
    for (0..comp) |g| hist[coarseBin(orderKey(scores[g]))] += 1;
    var win_bin: u32 = 0;
    var prefix: u32 = 0;
    var rem_need: u32 = 512;
    var n_hi_tot: u32 = 0;
    var acc: u32 = 0;
    var bi: usize = qsa_bins;
    while (bi > 0) {
        bi -= 1;
        if (acc < 512 and acc + hist[bi] >= 512) {
            win_bin = @intCast(bi);
            prefix = if (win_bin > 0) ((0x800 | win_bin) << 20) else 0;
            rem_need = if (win_bin > 0) (512 - acc) else 512;
            n_hi_tot = acc + hist[bi];
            break;
        }
        acc += hist[bi];
    }
    const pass_n: usize = if (win_bin > 0) 2 else 3;
    var cur_prefix = prefix;
    var need = rem_need;
    if (n_hi_tot <= 2048) {
        var cand_k = std.ArrayList(u32).empty;
        defer cand_k.deinit(a);
        var cand_g = std.ArrayList(usize).empty;
        defer cand_g.deinit(a);
        for (0..comp) |g| {
            const k = orderKey(scores[g]);
            if (k >= prefix) {
                try cand_k.append(a, k);
                try cand_g.append(a, g);
            }
        }
        for (0..pass_n) |pass| {
            const wide11 = (pass_n == 3 and pass < 2);
            const shift: u5 = if (pass_n == 2) (if (pass == 0) 10 else 0) else (if (pass == 0) 21 else if (pass == 1) 10 else 0);
            const pmask: u32 = if (pass_n == 2) (if (pass == 0) 0xFFF0_0000 else 0xFFFF_FC00) else (if (pass == 0) 0 else if (pass == 1) 0xFFE0_0000 else 0xFFFF_FC00);
            const bmask: u32 = if (wide11) 0x7FF else 0x3FF;
            const nbins: usize = if (wide11) 2048 else 1024;
            @memset(hist[0..nbins], 0);
            for (cand_k.items) |k| if ((k & pmask) == cur_prefix) {
                hist[(k >> shift) & bmask] += 1;
            };
            var cur: u32 = 0;
            var j = nbins;
            while (j > 0) {
                j -= 1;
                if (cur < need and cur + hist[j] >= need) {
                    cur_prefix |= @as(u32, @intCast(j)) << shift;
                    need -= cur;
                    break;
                }
                cur += hist[j];
            }
        }
        var gt = std.ArrayList(usize).empty;
        defer gt.deinit(a);
        var eq = std.ArrayList(usize).empty;
        defer eq.deinit(a);
        for (cand_k.items, cand_g.items) |k, g| {
            if (k > cur_prefix) try gt.append(a, g) else if (k == cur_prefix) try eq.append(a, g);
        }
        std.mem.sortUnstable(usize, gt.items, {}, std.sort.asc(usize));
        std.mem.sortUnstable(usize, eq.items, {}, std.sort.asc(usize));
        var out_at: usize = 0;
        for (gt.items) |g| {
            for (0..4) |j| ids[out_at * 4 + j] = @intCast(4 * g + j);
            out_at += 1;
        }
        for (eq.items[0 .. qsa_top - out_at]) |g| {
            for (0..4) |j| ids[out_at * 4 + j] = @intCast(4 * g + j);
            out_at += 1;
        }
    } else {
        for (0..pass_n) |pass| {
            const wide11 = (pass_n == 3 and pass < 2);
            const shift: u5 = if (pass_n == 2) (if (pass == 0) 10 else 0) else (if (pass == 0) 21 else if (pass == 1) 10 else 0);
            const pmask: u32 = if (pass_n == 2) (if (pass == 0) 0xFFF0_0000 else 0xFFFF_FC00) else (if (pass == 0) 0 else if (pass == 1) 0xFFE0_0000 else 0xFFFF_FC00);
            const bmask: u32 = if (wide11) 0x7FF else 0x3FF;
            const nbins: usize = if (wide11) 2048 else 1024;
            @memset(hist[0..nbins], 0);
            for (0..comp) |g| {
                const k = orderKey(scores[g]);
                if ((k & pmask) == cur_prefix) hist[(k >> shift) & bmask] += 1;
            }
            var cur: u32 = 0;
            var j = nbins;
            while (j > 0) {
                j -= 1;
                if (cur < need and cur + hist[j] >= need) {
                    cur_prefix |= @as(u32, @intCast(j)) << shift;
                    need -= cur;
                    break;
                }
                cur += hist[j];
            }
        }
        var total_gt: usize = 0;
        for (0..comp) |g| if (orderKey(scores[g]) > cur_prefix) {
            total_gt += 1;
        };
        const need_eq = qsa_top - total_gt;
        var gt_at: usize = 0;
        var eq_at: usize = 0;
        for (0..comp) |g| {
            const k = orderKey(scores[g]);
            if (k > cur_prefix) {
                for (0..4) |j| ids[gt_at * 4 + j] = @intCast(4 * g + j);
                gt_at += 1;
            } else if (k == cur_prefix and eq_at < need_eq) {
                for (0..4) |j| ids[(total_gt + eq_at) * 4 + j] = @intCast(4 * g + j);
                eq_at += 1;
            }
        }
    }
    for (0..(end - 4 * comp)) |j| ids[qsa_top * 4 + j] = @intCast(4 * comp + j);
    return .{ .nkr = @intCast(qsa_top * 4 + (end - 4 * comp)), .spr = 1 };
}

test "QSA single-launch SLM top-512 select matches stock bit-for-bit across fast, fallback, zero, tie and NaN cases" {
    var prng = std.Random.DefaultPrng.init(0xcafe_babe);
    const rng = prng.random();
    const lens = [_]usize{ 2048, 2055, 4097, 8211, 16384 };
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
        const r_fast = try slmTopk512Select(t.allocator, scores, pos0, 0, &fast_ids);
        try t.expectEqual(r_ref, r_fast);
        try t.expectEqualSlices(i32, &ref_ids, &fast_ids);
    }
    // All-zero fallback (>2048 candidates in bin 0) and high-tie fast path (<=2048 in bin 0).
    for ([_]usize{ 6000, 12000 }) |pos0| {
        const nb = (pos0 + 4) / 4;
        const scores = try t.allocator.alloc(f32, nb);
        defer t.allocator.free(scores);
        @memset(scores, 0.0);
        scores[10] = 2.0;
        scores[nb - 2] = 1.5;
        var ref_ids: [qsa_idw]i32 = undefined;
        var fast_ids: [qsa_idw]i32 = undefined;
        const r_ref = try refSelect(t.allocator, scores, pos0, 0, &ref_ids);
        const r_fast = try slmTopk512Select(t.allocator, scores, pos0, 0, &fast_ids);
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
const fast: cf.Kernels = .{ .route_topk = handle(0x1100), .moe_compact = handle(0x1200), .moe_combine = handle(0x1300), .qsa_topk512 = handle(0x1400) };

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
    try cf.qsaSelect(&d, p, 4096, 16, p, p, p, 2048);
    try std.testing.expectEqual(@as(usize, 1), d.n);
    try std.testing.expectEqual(stock.qsa_select, d.seen[0]);
}

test "flashnext xpu ctrl fast: on, single-launch SLM top-512 runs past 512 blocks and compact stays stock past 16 rows" {
    var d: FakeDev = .{ .k = stock, .kf_ctrl = fast };
    try std.testing.expectEqual(fast.moe_compact, cf.moeKernels(&d, 16).moe_compact);
    try std.testing.expectEqual(stock.moe_compact, cf.moeKernels(&d, 17).moe_compact);
    try std.testing.expectEqual(fast.route_topk, cf.moeKernels(&d, 17).route_topk);
    var dummy: [4]u32 = @splat(0);
    const p: *anyopaque = &dummy;
    try cf.qsaSelect(&d, p, 4096, 16, p, p, p, 2048);
    try std.testing.expectEqual(@as(usize, 1), d.n);
    try std.testing.expectEqual(fast.qsa_topk512, d.seen[0]);
    d.n = 0;
    try cf.qsaSelect(&d, p, 100, 16, p, p, p, 2048);
    try std.testing.expectEqual(stock.qsa_select, d.seen[0]);
}
