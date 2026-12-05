//! Multi-round tree verify and keyed Gumbel-coupled sampling host tests.
const std = @import("std");
const env = @import("sys").environment;
const mtl_src = @import("inkling2_exl3_metal");
const tree = @import("dflash2_tree.zig");
const t = std.testing;
const bf16Round = @import("dflash2_tree_test.zig").bf16Round;
const scalarAttnRef = @import("dflash2_tree_test.zig").scalarAttnRef;

test "df2 tree: multi-round greedy tree verify matches serial decode bit-for-bit" {
    // Stateful toy target: depth-4 static conv + causal KV attention -> deterministic greedy next token.
    const Target = struct {
        const V = 16;
        const ring = 32;
        hist: [3]f32 = .{ 0.1, -0.2, 0.3 },
        k: [ring][4]f32 = @splat(.{ 0, 0, 0, 0 }),
        v: [ring][4]f32 = @splat(.{ 0, 0, 0, 0 }),
        len: usize = 0,

        fn tokVec(tok: u32, pos: usize) [4]f32 {
            var out: [4]f32 = undefined;
            for (0..4) |d| {
                const z = @as(f32, @floatFromInt(@as(i32, @intCast((tok * 7 + pos * 3 + d * 5) % 13)) - 6));
                out[d] = bf16Round(z * 0.125);
            }
            return out;
        }

        fn argmaxFrom(vec: [4]f32, conv_y: f32) u32 {
            var best: u32 = 0;
            var best_s: f32 = -std.math.inf(f32);
            for (0..V) |tok| {
                const tv = tokVec(@intCast(tok), 0);
                const s = vec[0] * tv[0] + vec[1] * tv[1] + vec[2] * tv[2] + vec[3] * tv[3] + conv_y * tv[0];
                if (s > best_s) {
                    best_s = s;
                    best = @intCast(tok);
                }
            }
            return best;
        }

        fn stepSerial(self: *@This(), tok: u32) u32 {
            const pos = self.len;
            const x = tokVec(tok, pos);
            const raw = x[0];
            const conv_y = bf16Round(self.hist[0] * 0.2 + self.hist[1] * -0.3 + self.hist[2] * 0.5 + raw * 0.7);
            self.hist = .{ self.hist[1], self.hist[2], raw };
            self.k[pos % ring] = .{ conv_y, x[1], x[2], x[3] };
            self.v[pos % ring] = .{ x[3], conv_y, x[0], x[1] };
            const att = scalarAttnRef(x, &self.k, &self.v, 0, pos + 1);
            self.len += 1;
            return argmaxFrom(att, conv_y);
        }
    };

    var serial: Target = .{};
    var treed: Target = .{};
    const prompt = [_]u32{ 3, 7, 11, 2 };
    var s_pending: u32 = 0;
    var t_pending: u32 = 0;
    for (prompt) |tok| {
        s_pending = serial.stepSerial(tok);
        t_pending = treed.stepSerial(tok);
    }
    try t.expectEqual(s_pending, t_pending);

    const n_gen = 24;
    var serial_out: [n_gen]u32 = undefined;
    serial_out[0] = s_pending;
    for (1..n_gen) |i| serial_out[i] = serial.stepSerial(serial_out[i - 1]);

    // Verify with branching W=8 trees, walking greedy matches and compacting conv+KV after each round.
    var tree_out: [n_gen]u32 = undefined;
    tree_out[0] = t_pending;
    var emitted: usize = 1;
    var rng = std.Random.DefaultPrng.init(0x224_56);
    const rand = rng.random();
    const parents = [_]i32{ -1, 0, 1, 2, 0, 4, 1, 5 };

    while (emitted < n_gen) {
        var toks: [parents.len]u32 = undefined;
        toks[0] = tree_out[emitted - 1];
        for (1..parents.len) |r| toks[r] = rand.uintLessThan(u32, Target.V);
        // Inject occasional true tokens along branch [0, 4, 5, 7] to exercise non-contiguous compaction!
        if (emitted < n_gen) toks[4] = serial_out[emitted];
        if (emitted + 1 < n_gen) toks[5] = serial_out[emitted + 1];
        if (emitted + 2 < n_gen) toks[7] = serial_out[emitted + 2];

        const base_pos = treed.len;
        const meta = try tree.buildMeta(&parents, @intCast(base_pos));
        var staged: [3 + parents.len]f32 = undefined;
        @memcpy(staged[0..3], &treed.hist);
        var xs: [parents.len][4]f32 = undefined;
        var conv_ys: [parents.len]f32 = undefined;
        for (0..parents.len) |r| {
            xs[r] = Target.tokVec(toks[r], base_pos + meta.depths[r]);
            staged[3 + r] = xs[r][0];
        }
        for (0..parents.len) |r| {
            const tp = meta.conv_taps[r];
            conv_ys[r] = bf16Round(staged[tp[0]] * 0.2 + staged[tp[1]] * -0.3 + staged[tp[2]] * 0.5 + staged[tp[3]] * 0.7);
            treed.k[(base_pos + r) % Target.ring] = .{ conv_ys[r], xs[r][1], xs[r][2], xs[r][3] };
            treed.v[(base_pos + r) % Target.ring] = .{ xs[r][3], conv_ys[r], xs[r][0], xs[r][1] };
        }
        var sampled: [parents.len]u32 = undefined;
        for (0..parents.len) |r| {
            const pos = base_pos + meta.depths[r];
            var lin_k: [Target.ring][4]f32 = treed.k;
            var lin_v: [Target.ring][4]f32 = treed.v;
            for (0..meta.depths[r] + 1) |dep| {
                const ar = meta.anc_row[r][dep];
                lin_k[base_pos + dep] = treed.k[(base_pos + ar) % Target.ring];
                lin_v[base_pos + dep] = treed.v[(base_pos + ar) % Target.ring];
            }
            const att = scalarAttnRef(xs[r], &lin_k, &lin_v, 0, pos + 1);
            sampled[r] = Target.argmaxFrom(att, conv_ys[r]);
        }

        // Greedy tree acceptance walk.
        var path_buf: [parents.len]u32 = undefined;
        var plen: usize = 0;
        var cur: u32 = 0;
        while (true) {
            path_buf[plen] = cur;
            plen += 1;
            const next_tok = sampled[cur];
            if (emitted < n_gen) {
                tree_out[emitted] = next_tok;
                emitted += 1;
            }
            if (emitted >= n_gen) break;
            var child: ?u32 = null;
            for (1..parents.len) |r| {
                if (parents[r] == @as(i32, @intCast(cur)) and toks[r] == next_tok) {
                    child = @intCast(r);
                    break;
                }
            }
            if (child) |ch| cur = ch else break;
        }
        const path = path_buf[0..plen];
        try tree.validatePath(&parents, path);
        const idx = try tree.commitConvIndices(path);
        for (0..3) |s| treed.hist[s] = staged[idx[s]];
        if (!tree.isLinearPrefix(path)) {
            for (path, 0..) |r, k| {
                const src = (base_pos + r) % Target.ring;
                const dst = (base_pos + k) % Target.ring;
                if (src != dst) {
                    treed.k[dst] = treed.k[src];
                    treed.v[dst] = treed.v[src];
                }
            }
        }
        treed.len += plen;
    }

    try t.expectEqualSlices(u32, &serial_out, &tree_out);
}

test "df2 tree: gumbel couple env controls default on with alpha 0.85 and validate bounds" {
    for ([_]?[]const u8{ null, "", " \t", "1" }) |raw| try t.expectEqual(true, try env.value(bool, tree.env_gumbel_couple, raw, tree.default_gumbel_couple));
    try t.expectEqual(false, try env.value(bool, tree.env_gumbel_couple, "0", tree.default_gumbel_couple));
    try t.expectError(error.InvalidEnvironment, env.value(bool, tree.env_gumbel_couple, "2", tree.default_gumbel_couple));

    try t.expectApproxEqAbs(@as(f32, 0.85), try env.value(f32, tree.env_gumbel_alpha, null, tree.default_gumbel_alpha), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 1.0), try env.value(f32, tree.env_gumbel_alpha, "1.0", tree.default_gumbel_alpha), 1e-6);
    for ([_][]const u8{ "0", "-0.5", "2.5", "nan" }) |raw| try t.expectError(error.InvalidEnvironment, env.value(f32, tree.env_gumbel_alpha, raw, tree.default_gumbel_alpha));
}

test "df2 tree: keyed Gumbel PRNG is bit-exact to lanes.gpu_full and shaders expose sampled walk kernels" {
    const lanes = @import("lanes");
    for ([_]u64{ 0, 1, 42, 0x1234_5678_9abc_def0 }) |seed| {
        for ([_]u32{ 1, 17, 513, 4096 }) |pos| {
            const kb_t = tree.keyBase(seed, pos);
            for ([_]u32{ 0, 1, 42, 9999, 200057 }) |tok| {
                try t.expectEqual(lanes.gpu_full.raceUniform(seed, pos, tok), tree.raceUniform(kb_t, tok));
            }
        }
    }
    try t.expect(std.mem.indexOf(u8, mtl_src.inkling2_dflash2, "df_walk_sample") != null);
    try t.expect(std.mem.indexOf(u8, mtl_src.dflash2_fuse, "df_walk_batch_sample") != null);
}

test "df2 tree: coupledRowProbs and buildCoupledTree track exact target Gumbel-Max winner and top_p filter" {
    const slots: usize = 7;
    const k: usize = 4;
    const ustride: usize = 32;
    var cands: [slots * ustride]u32 = @splat(0);
    var probs: [slots * k * k]f32 = @splat(0);
    for (0..slots) |pos| {
        for (0..k) |ci| cands[pos * ustride + ci] = @intCast(500 + pos * 31 + ci * 7);
        for (0..k) |pi| {
            const base = (pos * k + pi) * k;
            probs[base + 0] = 0.50;
            probs[base + 1] = 0.30;
            probs[base + 2] = 0.185;
            probs[base + 3] = 0.015;
        }
    }
    const gctx: tree.GumbelCtx = .{
        .seed = 42,
        .pos0 = 100,
        .inv_t = 1.0,
        .top_p = 0.95,
        .min_log = -std.math.inf(f64),
        .top_k = 0,
        .alpha = 1.0,
    };

    var saw_non_greedy_win = false;
    for (0..slots) |pos| {
        const kb = tree.keyBase(gctx.seed, gctx.pos0 + @as(u32, @intCast(pos)));
        var g_row: [k]f64 = undefined;
        for (0..k) |ci| g_row[ci] = tree.gumbelNoise(kb, cands[pos * ustride + ci]);
        var out_p: [tree.max_k]f32 = undefined;
        tree.coupledRowProbs(gctx, cands[pos * ustride ..][0..k], probs[pos * k * k ..][0..k], &g_row, k, 200000, &out_p);
        try t.expectEqual(@as(f32, 0.0), out_p[3]);

        var best_i: usize = 0;
        var best_s: f64 = -std.math.inf(f64);
        for (0..3) |ci| {
            const s = @log(@as(f64, probs[pos * k * k + ci])) + g_row[ci];
            if (s > best_s) {
                best_s = s;
                best_i = ci;
            }
        }
        if (best_i != 0) saw_non_greedy_win = true;
        for (0..3) |ci| {
            if (ci != best_i) try t.expect(out_p[best_i] >= out_p[ci]);
        }
    }
    try t.expect(saw_non_greedy_win);

    const cal = tree.Calib.init(0.85);
    const built = tree.buildCoupledTree(gctx, &cands, &probs, &cal, slots, k, ustride, 7, 200000);
    try t.expect(built.len >= 1 and built.len <= 7);
    const kb0 = tree.keyBase(gctx.seed, gctx.pos0);
    var win0: usize = 0;
    var best0: f64 = -std.math.inf(f64);
    for (0..3) |ci| {
        const s = @log(@as(f64, probs[ci])) + tree.gumbelNoise(kb0, cands[ci]);
        if (s > best0) {
            best0 = s;
            win0 = ci;
        }
    }
    try t.expectEqual(cands[win0], built.tokens[0]);
    try t.expectEqual(@as(i32, -1), built.parents[0]);
    var row_parents: [8]i32 = undefined;
    row_parents[0] = -1;
    for (0..built.len) |i| {
        row_parents[i + 1] = if (built.parents[i] < 0) 0 else built.parents[i] + 1;
    }
    _ = try tree.buildMeta(row_parents[0 .. built.len + 1], 100);
}
