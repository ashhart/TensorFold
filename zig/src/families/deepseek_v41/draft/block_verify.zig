//! Lossless Block Verification for speculative decoding (Sun et al., ICLR 2025, arXiv:2403.10444). Opt-in via TF_D...

const std = @import("std");

pub const max_q_cands = 16;
pub const max_block_rows = 32;

/// Proposal distribution q_i over at most `max_q_cands` live draft candidates (sum of probs == 1).
pub const DraftRow = struct {
    n: u8 = 0,
    ids: [max_q_cands]u32 = undefined,
    probs: [max_q_cands]f64 = undefined,

    pub fn probOf(self: *const DraftRow, tok: u32) f64 {
        for (self.ids[0..self.n], self.probs[0..self.n]) |id, pr| {
            if (id == tok) return pr;
        }
        return 0.0;
    }
};

/// A slot's proposal distributions for the current draft chain (MTP drafts + optional point-mass copy tail).
pub const DraftBlock = struct {
    rows: [max_block_rows]DraftRow = undefined,
    len: usize = 0,
};

/// Exact target probability distribution p_i over its head support `ids`, plus exact `tail_prob` outside `ids`. Fo...
pub const TargetRow = struct {
    ids: []const u32,
    probs: []const f64,
    tail_prob: f64 = 0.0,

    pub fn probOf(self: TargetRow, tok: u32) f64 {
        for (self.ids, self.probs) |id, pr| {
            if (id == tok) return pr;
        }
        return 0.0;
    }

    pub fn hasAll(self: TargetRow, q: *const DraftRow) bool {
        for (q.ids[0..q.n], q.probs[0..q.n]) |id, pr| {
            if (pr <= 0.0) continue;
            var found = false;
            for (self.ids) |pid| {
                if (pid == id) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }
};

/// Result of `verifyWithTail`: if `tail_row` is non-null, the exact bonus/residual draw at `tail_row` landed in `p...
pub const VerifyResult = struct {
    accepted: usize,
    tail_row: ?usize = null,
    tail_u: f64 = 0.0,
};

/// Deterministic uniform in [0, 1) via SplitMix64 keyed by (seed, pos, tag).
pub fn uniform01(seed: u64, pos: u64, tag: u64) f64 {
    var z: u64 = seed ^ (pos *% 0x9E3779B97F4A7C15) ^ (tag *% 0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return @as(f64, @floatFromInt(z >> 11)) * (1.0 / 9007199254740992.0);
}

/// Sample a token from a normalized distribution (ids, probs) using uniform u in [0, 1).
pub fn sampleDist(ids: []const u32, probs: []const f64, u: f64) u32 {
    std.debug.assert(ids.len > 0 and ids.len == probs.len);
    var cum: f64 = 0.0;
    for (ids, probs) |id, pr| {
        cum += pr;
        if (u < cum) return id;
    }
    return ids[ids.len - 1];
}

const DrawResult = union(enum) {
    token: u32,
    tail: f64,
};

fn sampleDistWithTail(p: TargetRow, u: f64) DrawResult {
    std.debug.assert(p.ids.len > 0 and p.ids.len == p.probs.len);
    var cum: f64 = 0.0;
    for (p.ids, p.probs) |id, pr| {
        cum += pr;
        if (u < cum) return .{ .token = id };
    }
    if (p.tail_prob > 0.0) {
        const rem = @max(0.0, u - cum);
        return .{ .tail = @min(1.0 - 1e-15, rem / p.tail_prob) };
    }
    return .{ .token = p.ids[p.ids.len - 1] };
}

/// Build a point-mass DraftRow (q(tok) = 1.0) for deterministic copy-tail tokens.
pub fn buildPointRow(tok: u32) DraftRow {
    var row: DraftRow = .{ .n = 1 };
    row.ids[0] = tok;
    row.probs[0] = 1.0;
    return row;
}

/// Build a filtered softmax DraftRow from DSpark candidate logits `z` and sample a draft token from it.
pub fn buildDraftRow(
    row_ids: []const i32,
    z: []const f32,
    temperature: f64,
    top_k: u32,
    top_p: f64,
    min_p: f64,
    seed: u64,
    pos: u64,
    out_row: *DraftRow,
) ?u32 {
    const Entry = struct { id: u32, val: f64 };
    var entries: [max_q_cands]Entry = undefined;
    var count: usize = 0;
    const t = @max(temperature, 1e-6);
    for (row_ids, z) |id, v| {
        if (id < 0 or !std.math.isFinite(v)) continue;
        if (count >= max_q_cands) break;
        entries[count] = .{ .id = @intCast(id), .val = @as(f64, v) / t };
        count += 1;
    }
    if (count == 0) {
        out_row.n = 0;
        return null;
    }
    std.mem.sort(Entry, entries[0..count], {}, struct {
        fn less(_: void, a: Entry, b: Entry) bool {
            return a.val > b.val or (a.val == b.val and a.id < b.id);
        }
    }.less);

    // For unfiltered target sampling (top_k=0, top_p>=1, min_p<=0), prune noisy tail candidates from the proposal...
    const unfiltered = top_k == 0 and (top_p <= 0.0 or top_p >= 1.0) and min_p <= 0.0;
    const eff_top_k: u32 = if (unfiltered) 6 else top_k;
    const eff_min_p: f64 = if (unfiltered) 0.02 else min_p;

    var k = count;
    if (eff_top_k > 0 and eff_top_k < k) k = eff_top_k;

    const max_v = entries[0].val;
    var raw: [max_q_cands]f64 = undefined;
    var sum_all: f64 = 0.0;
    for (0..k) |i| {
        raw[i] = @exp(entries[i].val - max_v);
        sum_all += raw[i];
    }
    var keep = k;
    if (top_p > 0.0 and top_p < 1.0 and sum_all > 0.0) {
        var cum: f64 = 0.0;
        var below: usize = 0;
        for (0..k) |i| {
            cum += raw[i] / sum_all;
            if (cum < top_p) below += 1;
        }
        keep = @min(k, below + 1);
    }
    const floor = if (eff_min_p > 0.0) max_v + @log(eff_min_p) else -std.math.inf(f64);
    var out_n: usize = 0;
    var norm: f64 = 0.0;
    for (0..keep) |i| {
        if (eff_min_p > 0.0 and entries[i].val < floor) continue;
        out_row.ids[out_n] = entries[i].id;
        out_row.probs[out_n] = raw[i];
        norm += raw[i];
        out_n += 1;
    }
    if (out_n == 0) {
        out_row.ids[0] = entries[0].id;
        out_row.probs[0] = 1.0;
        out_row.n = 1;
        return entries[0].id;
    }
    for (0..out_n) |i| out_row.probs[i] /= norm;
    out_row.n = @intCast(out_n);
    return sampleDist(out_row.ids[0..out_n], out_row.probs[0..out_n], uniform01(seed, pos, 0xD5A1));
}

/// Sample from residual distribution res(y) = max(0, scale * p(y) - q(y)) / Z, accounting for exact tail mass `sca...
fn sampleResidualWithTail(p: TargetRow, q: *const DraftRow, scale: f64, u: f64) DrawResult {
    var z_head: f64 = 0.0;
    for (p.ids, p.probs) |id, pr| {
        const diff = scale * pr - q.probOf(id);
        if (diff > 0.0) z_head += diff;
    }
    const z_tail = if (p.tail_prob > 0.0 and scale > 0.0) scale * p.tail_prob else 0.0;
    const z = z_head + z_tail;
    if (z <= 0.0) return sampleDistWithTail(p, u);
    const target = u * z;
    if (target < z_head) {
        var cum: f64 = 0.0;
        var last_id = p.ids[0];
        for (p.ids, p.probs) |id, pr| {
            const diff = scale * pr - q.probOf(id);
            if (diff > 0.0) {
                last_id = id;
                cum += diff;
                if (target < cum) return .{ .token = id };
            }
        }
        return .{ .token = last_id };
    }
    if (z_tail > 0.0) {
        const rem = @max(0.0, target - z_head);
        return .{ .tail = @min(1.0 - 1e-15, rem / z_tail) };
    }
    return sampleDistWithTail(p, u);
}

/// Exact Block Verification (Sun et al., ICLR 2025) supporting exact tail mass `TargetRow.tail_prob`: - `drafts` h...
pub fn verifyWithTail(
    drafts: []const u32,
    q_rows: []const DraftRow,
    p_rows: []const TargetRow,
    seed: u64,
    pos0: u64,
    chosen_out: []u32,
) VerifyResult {
    const g = drafts.len;
    std.debug.assert(g >= 1 and g <= max_block_rows);
    std.debug.assert(q_rows.len >= g and p_rows.len >= g + 1 and chosen_out.len >= g + 1);

    // 1. Forward prefix caps: c[0] = 1, c[i+1] = min(1, c[i] * p_i(x_i) / q_i(x_i))
    var c: [max_block_rows + 1]f64 = undefined;
    c[0] = 1.0;
    for (0..g) |i| {
        const qx = q_rows[i].probOf(drafts[i]);
        const px = p_rows[i].probOf(drafts[i]);
        if (qx <= 0.0 or px <= 0.0) {
            c[i + 1] = 0.0;
        } else {
            c[i + 1] = @min(1.0, c[i] * (px / qx));
        }
    }

    // 2. Backward exact stopping probabilities w[0..g+1] (sum == 1)
    var w: [max_block_rows + 1]f64 = undefined;
    w[g] = c[g];
    var rem: f64 = 1.0 - w[g];
    var i: usize = g;
    while (i > 0) {
        i -= 1;
        if (i == 0) {
            w[0] = @max(0.0, rem);
        } else {
            var z_i: f64 = if (p_rows[i].tail_prob > 0.0 and c[i] > 0.0) c[i] * p_rows[i].tail_prob else 0.0;
            for (p_rows[i].ids, p_rows[i].probs) |id, pr| {
                const diff = c[i] * pr - q_rows[i].probOf(id);
                if (diff > 0.0) z_i += diff;
            }
            // Exact identity: D_i = sum max(0, q_i - c_i * p_i) = 1 - c_i + Z_i >= Z_i
            const d_i = (1.0 - c[i]) + z_i;
            const wi = if (d_i > 0.0) rem * @min(1.0, z_i / d_i) else 0.0;
            w[i] = wi;
            rem = @max(0.0, rem - wi);
        }
    }

    // 3. Draw stopping length tau in 0..g according to w[0..g+1]
    const u_tau = uniform01(seed, pos0, 0xB10C);
    var tau: usize = g;
    var cum: f64 = 0.0;
    for (0..g + 1) |k| {
        cum += w[k];
        if (u_tau < cum) {
            tau = k;
            break;
        }
    }

    // 4. Populate chosen_out[0..g+1] preserving exact target distribution p
    for (0..tau) |k| chosen_out[k] = drafts[k];
    if (tau == g) {
        switch (sampleDistWithTail(p_rows[g], uniform01(seed, pos0 + g, 0xB045))) {
            .token => |tok| {
                chosen_out[g] = tok;
                return .{ .accepted = g };
            },
            .tail => |tu| {
                chosen_out[g] = p_rows[g].ids[0];
                return .{ .accepted = g, .tail_row = g, .tail_u = tu };
            },
        }
    }

    // Rejected at tau < g: draw correction token from residual res_tau / Z_tau
    switch (sampleResidualWithTail(p_rows[tau], &q_rows[tau], c[tau], uniform01(seed, pos0 + tau, 0xC077))) {
        .token => |corr| chosen_out[tau] = corr,
        .tail => |tu| {
            // Tail token is guaranteed not in p_rows[tau].ids, hence != drafts[tau] (which is in p_rows[tau].ids).
            for (tau..g + 1) |k| chosen_out[k] = p_rows[k].ids[0];
            return .{ .accepted = tau, .tail_row = tau, .tail_u = tu };
        },
    }

    // If correction token happens to match drafts[tau] (possible when c_tau * p_tau(x_tau) > q_tau(x_tau)), draw f...
    var cur = tau;
    while (cur < g and chosen_out[cur] == drafts[cur]) {
        cur += 1;
        switch (sampleDistWithTail(p_rows[cur], uniform01(seed, pos0 + cur, 0xF7E5))) {
            .token => |tok| chosen_out[cur] = tok,
            .tail => |tu| {
                for (cur..g + 1) |k| chosen_out[k] = p_rows[k].ids[0];
                return .{ .accepted = cur, .tail_row = cur, .tail_u = tu };
            },
        }
    }
    for (cur + 1..g + 1) |k| chosen_out[k] = p_rows[k].ids[0];
    return .{ .accepted = cur };
}

/// Backward-compatible wrapper when `tail_prob == 0.0` on all rows.
pub fn verify(
    drafts: []const u32,
    q_rows: []const DraftRow,
    p_rows: []const TargetRow,
    seed: u64,
    pos0: u64,
    chosen_out: []u32,
) usize {
    return verifyWithTail(drafts, q_rows, p_rows, seed, pos0, chosen_out).accepted;
}

/// Build q_block and sampled draft tokens for MTP drafts, plus point-mass rows for any copy tail.
pub fn fillDraftBlock(comptime Markov: type, m: Markov, cd: []const i32, bs: []const f32, c: usize, anchor: u32, temp: f64, top_k: u32, top_p: f64, min_p: f64, seed: u64, pos0: u64, mtp_n: u32, z_buf: []f32, held: *[32]u32, out_block: *DraftBlock, markovZFn: anytype) void {
    var prev = anchor;
    var built: usize = 0;
    for (0..mtp_n) |k| {
        markovZFn(m, cd[k * c ..][0..c], bs[k * c ..][0..c], prev, z_buf);
        const tok = buildDraftRow(cd[k * c ..][0..c], z_buf, temp, top_k, top_p, min_p, seed, pos0 + k, &out_block.rows[k]) orelse break;
        held[k] = tok;
        prev = tok;
        built += 1;
    }
    if (built == mtp_n) out_block.len = mtp_n;
}

/// Append point-mass DraftRows for copy-tail tokens beyond mtp_n.
pub fn extendPointRows(held: *const [32]u32, mtp_n: u32, n: u32, out_block: *DraftBlock) void {
    if (out_block.len != mtp_n or n <= mtp_n) return;
    const limit = @min(@as(usize, n), max_block_rows);
    for (mtp_n..limit) |k| out_block.rows[k] = buildPointRow(held[k]);
    out_block.len = limit;
}

test "block_verify: exact distribution equality to 1e-14 on gamma=3 non-stationary distributions" {
    const V = 3;
    const ids = [_]u32{ 10, 20, 30 };
    const p0 = [_]f64{ 0.50, 0.30, 0.20 };
    const q0 = [_]f64{ 0.35, 0.45, 0.20 };
    const p1 = [_][V]f64{ .{ 0.20, 0.50, 0.30 }, .{ 0.60, 0.25, 0.15 }, .{ 0.10, 0.30, 0.60 } };
    const q1 = [_][V]f64{ .{ 0.40, 0.30, 0.30 }, .{ 0.30, 0.50, 0.20 }, .{ 0.30, 0.40, 0.30 } };
    const p2 = [_][V][V]f64{
        .{ .{ 0.4, 0.4, 0.2 }, .{ 0.7, 0.2, 0.1 }, .{ 0.2, 0.3, 0.5 } },
        .{ .{ 0.3, 0.3, 0.4 }, .{ 0.1, 0.6, 0.3 }, .{ 0.5, 0.2, 0.3 } },
        .{ .{ 0.2, 0.5, 0.3 }, .{ 0.4, 0.1, 0.5 }, .{ 0.6, 0.3, 0.1 } },
    };
    const q2 = [_][V][V]f64{
        .{ .{ 0.2, 0.5, 0.3 }, .{ 0.4, 0.4, 0.2 }, .{ 0.3, 0.3, 0.4 } },
        .{ .{ 0.5, 0.2, 0.3 }, .{ 0.3, 0.4, 0.3 }, .{ 0.2, 0.5, 0.3 } },
        .{ .{ 0.3, 0.3, 0.4 }, .{ 0.2, 0.4, 0.4 }, .{ 0.4, 0.4, 0.2 } },
    };

    var got = std.mem.zeroes([V][V][V]f64);
    for (0..V) |x0| for (0..V) |x1| for (0..V) |x2| {
        const px = q0[x0] * q1[x0][x1] * q2[x0][x1][x2];
        var c: [4]f64 = undefined;
        c[0] = 1.0;
        c[1] = @min(1.0, c[0] * p0[x0] / q0[x0]);
        c[2] = @min(1.0, c[1] * p1[x0][x1] / q1[x0][x1]);
        c[3] = @min(1.0, c[2] * p2[x0][x1][x2] / q2[x0][x1][x2]);
        const w3 = c[3];
        var rem = 1.0 - w3;
        var res2: [V]f64 = undefined;
        var z2: f64 = 0;
        for (0..V) |y| {
            res2[y] = @max(0.0, c[2] * p2[x0][x1][y] - q2[x0][x1][y]);
            z2 += res2[y];
        }
        const d2 = (1.0 - c[2]) + z2;
        const w2 = if (d2 > 0) rem * @min(1.0, z2 / d2) else 0;
        rem -= w2;
        var res1: [V]f64 = undefined;
        var z1: f64 = 0;
        for (0..V) |y| {
            res1[y] = @max(0.0, c[1] * p1[x0][y] - q1[x0][y]);
            z1 += res1[y];
        }
        const d1 = (1.0 - c[1]) + z1;
        const w1 = if (d1 > 0) rem * @min(1.0, z1 / d1) else 0;
        const w0 = rem - w1;
        var res0: [V]f64 = undefined;
        var z0: f64 = 0;
        for (0..V) |y| {
            res0[y] = @max(0.0, p0[y] - q0[y]);
            z0 += res0[y];
        }
        got[x0][x1][x2] += px * w3;
        if (z2 > 0) for (0..V) |y2| {
            got[x0][x1][y2] += px * w2 * (res2[y2] / z2);
        };
        if (z1 > 0) for (0..V) |y1| for (0..V) |y2| {
            got[x0][y1][y2] += px * w1 * (res1[y1] / z1) * p2[x0][y1][y2];
        };
        if (z0 > 0) for (0..V) |y0| for (0..V) |y1| for (0..V) |y2| {
            got[y0][y1][y2] += px * w0 * (res0[y0] / z0) * p1[y0][y1] * p2[y0][y1][y2];
        };
    };

    var max_err: f64 = 0.0;
    for (0..V) |y0| for (0..V) |y1| for (0..V) |y2| {
        const want = p0[y0] * p1[y0][y1] * p2[y0][y1][y2];
        max_err = @max(max_err, @abs(got[y0][y1][y2] - want));
    };
    try std.testing.expect(max_err < 1e-14);

    // Also verify tail_prob handling matches full-support distribution
    const head_ids = [_]u32{ 10, 20 };
    const head_p0 = [_]f64{ 0.50, 0.30 };
    const head_p1 = [_]f64{ 0.20, 0.50 };
    const head_p2 = [_]f64{ 0.40, 0.40 };
    var q_rows = [_]DraftRow{
        .{ .n = 2, .ids = .{ 10, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, .probs = .{ 0.60, 0.40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 } },
        buildPointRow(20),
    };
    const p_rows_tail = [_]TargetRow{
        .{ .ids = &head_ids, .probs = &head_p0, .tail_prob = 0.20 },
        .{ .ids = &head_ids, .probs = &head_p1, .tail_prob = 0.30 },
        .{ .ids = &head_ids, .probs = &head_p2, .tail_prob = 0.20 },
    };
    const p_rows_full = [_]TargetRow{
        .{ .ids = &ids, .probs = &p0, .tail_prob = 0.0 },
        .{ .ids = &ids, .probs = &p1[0], .tail_prob = 0.0 },
        .{ .ids = &ids, .probs = &p2[0][0], .tail_prob = 0.0 },
    };
    for (0..500) |seed| {
        var out_t: [3]u32 = undefined;
        var out_f: [3]u32 = undefined;
        const rt = verifyWithTail(&.{ 10, 20 }, &q_rows, &p_rows_tail, seed, 7, &out_t);
        const rf = verifyWithTail(&.{ 10, 20 }, &q_rows, &p_rows_full, seed, 7, &out_f);
        if (rt.tail_row) |tr| out_t[tr] = 30; // token 30 is the entire tail
        try std.testing.expectEqual(rf.accepted, rt.accepted);
        try std.testing.expectEqual(out_f[rf.accepted], out_t[rt.accepted]);
        for (0..rf.accepted) |k| try std.testing.expectEqual(out_f[k], out_t[k]);
    }
}
