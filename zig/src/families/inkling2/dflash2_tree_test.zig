//! Host unit tests for fixed-budget calibrated best-first DFlash2 tree verify (0-ULP parity).
const std = @import("std");
const env = @import("sys").environment;
const mtl_src = @import("inkling2_exl3_metal");
const tree = @import("dflash2_tree.zig");

const t = std.testing;

test "df2 tree: env controls default off and validate bounds" {
    for ([_]?[]const u8{ null, "", " \t", "0" }) |raw| try t.expectEqual(false, try env.value(bool, tree.env_enable, raw, false));
    try t.expectEqual(true, try env.value(bool, tree.env_enable, "1", false));
    try t.expectError(error.InvalidEnvironment, env.value(bool, tree.env_enable, "2", false));

    try t.expectEqual(@as(u32, 8), try env.value(u32, tree.env_budget, null, tree.default_budget));
    try t.expectEqual(@as(u32, 12), try env.value(u32, tree.env_budget, "12", tree.default_budget));
    try t.expectError(error.InvalidEnvironment, env.value(u32, tree.env_budget, "1", tree.default_budget));
    try t.expectError(error.InvalidEnvironment, env.value(u32, tree.env_budget, "17", tree.default_budget));

    try t.expectApproxEqAbs(@as(f64, tree.default_slope), try env.value(f64, tree.env_slope, null, tree.default_slope), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 1.4), try env.value(f64, tree.env_slope, "1.4", tree.default_slope), 1e-9);
    try t.expectError(error.InvalidEnvironment, env.value(f64, tree.env_slope, "0", tree.default_slope));
}

test "df2 tree: metal shaders enforce zero threadgroup memory and fp contract off" {
    try t.expect(std.mem.indexOf(u8, mtl_src.tree_attention, "#pragma METAL fp contract(off)") != null);
    try t.expect(std.mem.indexOf(u8, mtl_src.tree_ops, "#pragma METAL fp contract(off)") != null);
    try t.expect(std.mem.indexOf(u8, mtl_src.tree_attention, "threadgroup ") == null);
    try t.expect(std.mem.indexOf(u8, mtl_src.tree_ops, "threadgroup ") == null);
    for ([_][]const u8{
        "tf_ink2_prep_tree",
        "tf_ink2_static_kv_conv_prep_tree",
        "tf_ink2_attn_tree_gqa",
    }) |name| try t.expect(std.mem.indexOf(u8, mtl_src.tree_attention, name) != null);
    for ([_][]const u8{
        "tf_ink2_stage_conv_static_tree",
        "tf_ink2_stage_conv_mlp_partial_tree",
        "tf_ink2_stage_conv_attn_partial_tree",
        "tf_ink2_conv_dynamic_tree",
        "tf_ink2_commit_tree_histories",
        "tf_ink2_commit_tree_kv",
    }) |name| try t.expect(std.mem.indexOf(u8, mtl_src.tree_ops, name) != null);
    try t.expect(std.mem.indexOf(u8, mtl_src.inkling2_dflash2, "df_edges") != null);
}

test "df2 tree: online logistic calibration responds to hits, misses and reachable parents" {
    var cal = tree.Calib.init(0.85);
    const p_hi = cal.estProb(0.9, 0);
    const p_lo = cal.estProb(0.2, 0);
    try t.expect(p_hi > p_lo);
    try t.expect(cal.estProb(0.6, 0) > cal.estProb(0.6, 4));

    const before_miss = cal.estProb(0.7, 1);
    for (0..8) |_| cal.observe(1, 0.7, false);
    try t.expect(cal.estProb(0.7, 1) < before_miss);

    const before_hit = cal.estProb(0.7, 2);
    for (0..8) |_| cal.observe(2, 0.7, true);
    try t.expect(cal.estProb(0.7, 2) > before_hit);

    // observeRound ignores nodes whose parent row was not kept.
    var c2 = tree.Calib.init(1.0);
    const i2_before = c2.intercepts[2];
    const parents = [_]i32{ -1, 0, -1, 2 };
    const depths = [_]u8{ 0, 1, 0, 1 };
    const qs = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    // Root (row 0) and draft 2 (row 3, parent -1) kept; draft 0 (row 1) missed so draft 1 (row 2) skipped.
    c2.observeRound(&parents, &depths, &qs, 4, &.{ 0, 3 });
    try t.expectEqual(i2_before, c2.intercepts[2]);
    try t.expect(c2.intercepts[1] < tree.Calib.init(1.0).intercepts[1]);
}

fn fillLattice(cands: []u32, probs: []f32, slots: usize, k: usize, ustride: usize, peaked: bool) void {
    @memset(cands, 0);
    @memset(probs, 0);
    for (0..slots) |pos| {
        for (0..k) |ci| cands[pos * ustride + ci] = @intCast(100 + pos * 20 + ci);
        for (0..k) |pi| {
            const base = (pos * k + pi) * k;
            if (peaked) {
                probs[base + 0] = 0.94;
                probs[base + 1] = 0.03;
                probs[base + 2] = 0.02;
                probs[base + 3] = 0.01;
            } else {
                probs[base + 0] = 0.45;
                probs[base + 1] = 0.35;
                probs[base + 2] = 0.15;
                probs[base + 3] = 0.05;
            }
        }
    }
}

test "df2 tree: peaked lattice stays chain-like while uncertain lattice branches to exact budget" {
    const slots: usize = 7;
    const k: usize = 4;
    const ustride: usize = 32;
    var cands: [slots * ustride]u32 = undefined;
    var probs: [slots * k * k]f32 = undefined;
    const cal = tree.Calib.init(0.85);

    fillLattice(&cands, &probs, slots, k, ustride, true);
    const chain = [_]u32{ 100, 120, 140, 160, 180, 200, 220 };
    const conf_hi = [_]f32{ 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94 };
    const t_peak = tree.buildAnchoredTree(&chain, &conf_hi, 0.5, &cands, &probs, &cal, slots, k, ustride, 7, 1000);
    try t.expectEqual(@as(usize, 7), t_peak.len);
    for (0..7) |i| {
        try t.expectEqual(chain[i], t_peak.tokens[i]);
        try t.expectEqual(@as(i32, @intCast(i)) - 1, t_peak.parents[i]);
    }

    // Uncertain lattice with W=8 (7 drafts) and W=12 (11 drafts): branches with siblings under root.
    fillLattice(&cands, &probs, slots, k, ustride, false);
    const conf_lo = [_]f32{ 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45 };
    for ([_]usize{ 5, 7, 11 }) |want| {
        const bt = tree.buildAnchoredTree(&chain, &conf_lo, 0.5, &cands, &probs, &cal, slots, k, ustride, want, 1000);
        try t.expectEqual(want, bt.len);
        var root_children: usize = 0;
        for (0..bt.len) |i| {
            try t.expect(bt.parents[i] < @as(i32, @intCast(i)));
            if (bt.parents[i] == -1) root_children += 1;
        }
        try t.expect(root_children >= 2);
        // Every anchored tree still contains chain[0] directly under root.
        try t.expectEqual(chain[0], bt.tokens[0]);
        try t.expectEqual(@as(i32, -1), bt.parents[0]);
    }
}

test "df2 tree: anchored tree never accepts fewer tokens than floored linear chain" {
    const slots: usize = 7;
    const k: usize = 4;
    const ustride: usize = 32;
    var cands: [slots * ustride]u32 = undefined;
    var probs: [slots * k * k]f32 = undefined;
    const cal = tree.Calib.init(0.85);
    fillLattice(&cands, &probs, slots, k, ustride, false);
    const chain = [_]u32{ 100, 120, 140, 160, 180, 200, 220 };
    const conf = [_]f32{ 0.78, 0.72, 0.68, 0.55, 0.40, 0.30, 0.25 };
    const bt = tree.buildAnchoredTree(&chain, &conf, 0.5, &cands, &probs, &cal, slots, k, ustride, 7, 1000);

    // Compute exact chain floor prefix length matching Controls.prefix(floor=0.5).
    var chain_len: usize = 0;
    var run: f64 = 1.0;
    for (conf) |c| {
        run *= c;
        if (!(run >= 0.5)) break;
        chain_len += 1;
    }

    // Check across all combinations of target picks from top-3 at first 4 positions.
    var rng = std.Random.DefaultPrng.init(0x56_224);
    const rand = rng.random();
    var tree_total: usize = 0;
    var chain_total: usize = 0;
    for (0..256) |_| {
        var truth: [slots]u32 = undefined;
        for (0..slots) |pos| truth[pos] = cands[pos * ustride + rand.uintLessThan(usize, 3)];

        var chain_acc: usize = 0;
        while (chain_acc < chain_len and chain[chain_acc] == truth[chain_acc]) : (chain_acc += 1) {}

        var tree_acc: usize = 0;
        var parent: i32 = -1;
        while (tree_acc < slots) {
            var matched: ?usize = null;
            for (0..bt.len) |i| {
                if (bt.parents[i] == parent and bt.tokens[i] == truth[tree_acc]) {
                    matched = i;
                    break;
                }
            }
            if (matched) |m| {
                parent = @intCast(m);
                tree_acc += 1;
            } else break;
        }
        try t.expect(tree_acc >= chain_acc);
        tree_total += tree_acc;
        chain_total += chain_acc;
    }
    try t.expect(tree_total > chain_total);
}

fn f32Bits(x: f32) u32 {
    return @bitCast(x);
}

pub fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const round = bits + 0x7fff + ((bits >> 16) & 1);
    return @bitCast(round & 0xffff_0000);
}

fn runStaticConvSerial(hist_in: [3]f32, seq: []const f32, w: [4]f32, out_vals: []f32, hist_out: *[3]f32) void {
    var h = hist_in;
    for (seq, 0..) |raw, i| {
        const y = h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + raw * w[3];
        out_vals[i] = bf16Round(y);
        h = .{ h[1], h[2], raw };
    }
    hist_out.* = h;
}

test "df2 tree: ancestor-pointer static/dynamic short conv and commitConvIndices match serial 0-ULP" {
    // 10-row multi-branch tree: root 0 -> (1, 4, 8); 1 -> (2, 5); 2 -> 3; 4 -> (6, 7); 6 -> 9.
    const parents = [_]i32{ -1, 0, 1, 2, 0, 1, 4, 4, 0, 6 };
    const meta = try tree.buildMeta(&parents, 17);
    try t.expectEqual(@as(u32, 3), meta.max_depth);

    const hist = [3]f32{ 0.25, -0.5, 0.75 };
    const w = [4]f32{ 0.125, -0.375, 0.625, 0.875 };
    var raw: [parents.len]f32 = undefined;
    for (&raw, 0..) |*v, i| v.* = bf16Round(@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 4)) * 0.3125);

    // Stage buffer layout: [h0, h1, h2, raw[0..rows-1]].
    var staged: [3 + parents.len]f32 = undefined;
    @memcpy(staged[0..3], &hist);
    @memcpy(staged[3..], &raw);

    // Tree static conv using meta.conv_taps[r] (exact kernel formula).
    var tree_out: [parents.len]f32 = undefined;
    for (0..parents.len) |r| {
        const tp = meta.conv_taps[r];
        const y = staged[tp[0]] * w[0] + staged[tp[1]] * w[1] + staged[tp[2]] * w[2] + staged[tp[3]] * w[3];
        tree_out[r] = bf16Round(y);
    }

    // Verify EVERY root-to-node path against serial conv (0-ULP bit exact) AND history commit!
    for (0..parents.len) |leaf| {
        var path_buf: [tree.max_width]u32 = undefined;
        var plen: usize = 0;
        var cur: i32 = @intCast(leaf);
        while (cur >= 0) {
            path_buf[plen] = @intCast(cur);
            plen += 1;
            cur = parents[@intCast(cur)];
        }
        std.mem.reverse(u32, path_buf[0..plen]);
        const path = path_buf[0..plen];
        try tree.validatePath(&parents, path);

        var seq: [tree.max_width]f32 = undefined;
        for (path, 0..) |r, k| seq[k] = raw[r];
        var serial_out: [tree.max_width]f32 = undefined;
        var serial_hist: [3]f32 = undefined;
        runStaticConvSerial(hist, seq[0..plen], w, serial_out[0..plen], &serial_hist);

        for (path, 0..) |r, k| {
            try t.expectEqual(f32Bits(serial_out[k]), f32Bits(tree_out[r]));
        }

        const idx = try tree.commitConvIndices(path);
        for (0..3) |s| try t.expectEqual(f32Bits(serial_hist[s]), f32Bits(staged[idx[s]]));
    }

    // Reject invalid tree paths.
    try t.expectError(error.InvalidInklingTreePath, tree.validatePath(&parents, &.{}));
    try t.expectError(error.InvalidInklingTreePath, tree.validatePath(&parents, &.{1}));
    try t.expectError(error.InvalidInklingTreePath, tree.validatePath(&parents, &.{ 0, 2 }));
    try t.expectError(error.InvalidInklingTreePath, tree.validatePath(&parents, &.{ 0, 4, 5 }));
}

pub fn scalarAttnRef(q: [4]f32, ks: []const [4]f32, vs: []const [4]f32, lo: usize, hi: usize) [4]f32 {
    var mx: f32 = -std.math.inf(f32);
    var acc = [4]f32{ 0, 0, 0, 0 };
    var l: f32 = 0;
    for (lo..hi) |p| {
        var s: f32 = 0;
        for (0..4) |d| s += q[d] * ks[p][d];
        s *= 0.5;
        const nm = @max(mx, s);
        const alpha = if (l > 0) @exp(mx - nm) else 0;
        const w = @exp(s - nm);
        l = l * alpha + w;
        for (0..4) |d| acc[d] = acc[d] * alpha + w * vs[p][d];
        mx = nm;
    }
    for (0..4) |d| acc[d] /= l;
    return acc;
}

test "df2 tree: GQA tree attention mask, ring wrap and in-place KV compaction match serial 0-ULP" {
    const ring: usize = 16;
    const window: usize = 8;
    const base_pos: usize = 14; // wraps around sliding ring=16!
    const parents = [_]i32{ -1, 0, 1, 0, 3, 4, 1, 5 };
    const meta = try tree.buildMeta(&parents, base_pos);
    const seg = meta.toSeg(0);

    var prefix_k: [base_pos + parents.len][4]f32 = undefined;
    var prefix_v: [base_pos + parents.len][4]f32 = undefined;
    var ring_k: [ring][4]f32 = @splat(.{ 0, 0, 0, 0 });
    var ring_v: [ring][4]f32 = @splat(.{ 0, 0, 0, 0 });
    var glob_k: [32][4]f32 = @splat(.{ 0, 0, 0, 0 });
    var glob_v: [32][4]f32 = @splat(.{ 0, 0, 0, 0 });
    var row_q: [parents.len][4]f32 = undefined;
    var row_k: [parents.len][4]f32 = undefined;
    var row_v: [parents.len][4]f32 = undefined;

    for (0..base_pos) |p| {
        for (0..4) |d| {
            prefix_k[p][d] = bf16Round(@as(f32, @floatFromInt(@as(i32, @intCast((p * 5 + d) % 9)) - 4)) * 0.25);
            prefix_v[p][d] = bf16Round(@as(f32, @floatFromInt(@as(i32, @intCast((p * 3 + d) % 7)) - 3)) * 0.25);
        }
        ring_k[p % ring] = prefix_k[p];
        ring_v[p % ring] = prefix_v[p];
        glob_k[p] = prefix_k[p];
        glob_v[p] = prefix_v[p];
    }
    // Tree prep writes node r into distinct slot (base_pos + r) % layer_ring.
    for (0..parents.len) |r| {
        for (0..4) |d| {
            row_q[r][d] = bf16Round(@as(f32, @floatFromInt(@as(i32, @intCast((r * 7 + d) % 11)) - 5)) * 0.25);
            row_k[r][d] = bf16Round(@as(f32, @floatFromInt(@as(i32, @intCast((r * 5 + d + 1) % 9)) - 4)) * 0.25);
            row_v[r][d] = bf16Round(@as(f32, @floatFromInt(@as(i32, @intCast((r * 3 + d + 2) % 7)) - 3)) * 0.25);
        }
        ring_k[(base_pos + r) % ring] = row_k[r];
        ring_v[(base_pos + r) % ring] = row_v[r];
        glob_k[base_pos + r] = row_k[r];
        glob_v[base_pos + r] = row_v[r];
    }

    // Simulate tf_ink2_attn_tree_gqa prefix + anc_row tail for every node r (both global and sliding!).
    for ([_]struct { win: usize, rsz: usize }{ .{ .win = 0, .rsz = 32 }, .{ .win = window, .rsz = ring } }) |cfg| {
        const kv_k: []const [4]f32 = if (cfg.win == 0) &glob_k else &ring_k;
        const kv_v: []const [4]f32 = if (cfg.win == 0) &glob_v else &ring_v;
        for (0..parents.len) |r| {
            const pos = seg.base_pos + seg.depths[r];
            const lo: usize = if (cfg.win > 0 and pos + 1 > cfg.win) pos + 1 - cfg.win else 0;
            const pref_end: usize = @min(pos + 1, seg.base_pos);
            var mx: f32 = -std.math.inf(f32);
            var acc = [4]f32{ 0, 0, 0, 0 };
            var l: f32 = 0;
            for (lo..pref_end) |p| {
                const slot = p % cfg.rsz;
                var s: f32 = 0;
                for (0..4) |d| s += row_q[r][d] * kv_k[slot][d];
                s *= 0.5;
                const nm = @max(mx, s);
                const alpha = if (l > 0) @exp(mx - nm) else 0;
                const w = @exp(s - nm);
                l = l * alpha + w;
                for (0..4) |d| acc[d] = acc[d] * alpha + w * kv_v[slot][d];
                mx = nm;
            }
            for (@max(lo, seg.base_pos)..pos + 1) |p| {
                const ar: usize = seg.anc_row[r][p - seg.base_pos];
                const slot = (seg.base_pos + ar) % cfg.rsz;
                var s: f32 = 0;
                for (0..4) |d| s += row_q[r][d] * kv_k[slot][d];
                s *= 0.5;
                const nm = @max(mx, s);
                const alpha = if (l > 0) @exp(mx - nm) else 0;
                const w = @exp(s - nm);
                l = l * alpha + w;
                for (0..4) |d| acc[d] = acc[d] * alpha + w * kv_v[slot][d];
                mx = nm;
            }
            for (0..4) |d| acc[d] /= l;

            // Compare 0-ULP against linear serial sequence for r's exact path.
            var lin_k = prefix_k;
            var lin_v = prefix_v;
            for (0..seg.depths[r] + 1) |dep| {
                const ar = seg.anc_row[r][dep];
                lin_k[base_pos + dep] = row_k[ar];
                lin_v[base_pos + dep] = row_v[ar];
            }
            const ref = scalarAttnRef(row_q[r], &lin_k, &lin_v, lo, pos + 1);
            for (0..4) |d| try t.expectEqual(f32Bits(ref[d]), f32Bits(acc[d]));
        }
    }

    // Verify in-place KV compaction along non-contiguous path [0, 3, 4, 5, 7] across ring wrap!
    const kept = [_]u32{ 0, 3, 4, 5, 7 };
    try t.expect(!tree.isLinearPrefix(&kept));
    try tree.validatePath(&parents, &kept);
    for (kept, 0..) |r, k| {
        const src = (base_pos + r) % ring;
        const dst = (base_pos + k) % ring;
        if (src != dst) {
            ring_k[dst] = ring_k[src];
            ring_v[dst] = ring_v[src];
        }
    }
    // Check last `window` logical positions [base_pos + kept.len - window, base_pos + kept.len).
    const new_len = base_pos + kept.len;
    for (new_len - window..new_len) |p| {
        const expected_k = if (p < base_pos) prefix_k[p] else row_k[kept[p - base_pos]];
        const expected_v = if (p < base_pos) prefix_v[p] else row_v[kept[p - base_pos]];
        for (0..4) |d| {
            try t.expectEqual(f32Bits(expected_k[d]), f32Bits(ring_k[p % ring][d]));
            try t.expectEqual(f32Bits(expected_v[d]), f32Bits(ring_v[p % ring][d]));
        }
    }
}

test {
    _ = @import("dflash2_tree_gumbel_test.zig");
}
