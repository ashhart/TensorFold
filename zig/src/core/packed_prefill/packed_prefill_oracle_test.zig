//! Serial B=1 vs packed B=2..16 bit-exact equivalence oracle (RoPE, causal attention, KV writes, MoE FFN, logits).
const std = @import("std");
const t = std.testing;
const cohort = @import("cohort.zig");
const pack = @import("pack.zig");

const PackedPrefillBatch = pack.PackedPrefillBatch;
const LaneInput = pack.LaneInput;

const D: usize = 16;
const V: usize = 32;
const E: usize = 4;
const sentinel_f32: f32 = -1337.25;

const OracleWeights = struct {
    embed: [V][D]f32,
    wq: [D][D]f32,
    wk: [D][D]f32,
    wv: [D][D]f32,
    wo: [D][D]f32,
    router: [E][D]f32,
    moe_w1: [E][D][D]f32,
    moe_w2: [E][D][D]f32,
    lm_head: [V][D]f32,
    inv_freq: [D / 2]f32,

    fn init(seed: u64) OracleWeights {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        var w: OracleWeights = undefined;
        fillMat(&w.embed, rng, 0.25);
        fillMat(&w.wq, rng, 0.20);
        fillMat(&w.wk, rng, 0.20);
        fillMat(&w.wv, rng, 0.20);
        fillMat(&w.wo, rng, 0.20);
        fillMat(&w.router, rng, 0.30);
        for (&w.moe_w1) |*m| fillMat(m, rng, 0.18);
        for (&w.moe_w2) |*m| fillMat(m, rng, 0.18);
        fillMat(&w.lm_head, rng, 0.22);
        for (&w.inv_freq, 0..) |*f, i| {
            const exp = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(D));
            f.* = @floatCast(std.math.pow(f64, 10000.0, exp));
        }
        return w;
    }

    fn fillMat(mat: anytype, rng: std.Random, scale: f32) void {
        for (mat) |*row| for (row) |*x| {
            x.* = (rng.float(f32) * 2.0 - 1.0) * scale;
        };
    }
};

fn dotD(a: [D]f32, b: [D]f32) f32 {
    var acc: f32 = 0.0;
    for (0..D) |i| acc += a[i] * b[i];
    return acc;
}

fn matVec(comptime Rows: usize, w: *const [Rows][D]f32, x: [D]f32) [Rows]f32 {
    var out: [Rows]f32 = undefined;
    for (0..Rows) |r| out[r] = dotD(w[r], x);
    return out;
}

fn applyRope(vec: [D]f32, pos: u32, inv_freq: [D / 2]f32) [D]f32 {
    var out: [D]f32 = undefined;
    const p: f32 = @floatFromInt(pos);
    for (0..D / 2) |pair| {
        const theta = p * inv_freq[pair];
        const c = @cos(theta);
        const s = @sin(theta);
        const x0 = vec[2 * pair];
        const x1 = vec[2 * pair + 1];
        out[2 * pair] = x0 * c - x1 * s;
        out[2 * pair + 1] = x0 * s + x1 * c;
    }
    return out;
}

fn moeFfn(w: *const OracleWeights, x: [D]f32) [D]f32 {
    const scores = matVec(E, &w.router, x);
    var e0: usize = 0;
    var e1: usize = 1;
    if (scores[1] > scores[0]) {
        e0 = 1;
        e1 = 0;
    }
    for (2..E) |e| {
        if (scores[e] > scores[e0]) {
            e1 = e0;
            e0 = e;
        } else if (scores[e] > scores[e1]) {
            e1 = e;
        }
    }
    const m = @max(scores[e0], scores[e1]);
    const g0 = @exp(scores[e0] - m);
    const g1 = @exp(scores[e1] - m);
    const inv = 1.0 / (g0 + g1);
    const w0 = g0 * inv;
    const w1 = g1 * inv;

    var h0 = matVec(D, &w.moe_w1[e0], x);
    var h1 = matVec(D, &w.moe_w1[e1], x);
    for (0..D) |i| {
        h0[i] = if (h0[i] > 0.0) h0[i] else 0.0;
        h1[i] = if (h1[i] > 0.0) h1[i] else 0.0;
    }
    const y0 = matVec(D, &w.moe_w2[e0], h0);
    const y1 = matVec(D, &w.moe_w2[e1], h1);
    var out: [D]f32 = undefined;
    for (0..D) |i| out[i] = x[i] + w0 * y0[i] + w1 * y1[i];
    return out;
}

const KvArena = struct {
    k: [][D]f32,
    v: [][D]f32,

    fn init(gpa: std.mem.Allocator, slots: usize) !KvArena {
        const k = try gpa.alloc([D]f32, slots);
        errdefer gpa.free(k);
        const v = try gpa.alloc([D]f32, slots);
        @memset(k, @splat(sentinel_f32));
        @memset(v, @splat(sentinel_f32));
        return .{ .k = k, .v = v };
    }

    fn deinit(self: *KvArena, gpa: std.mem.Allocator) void {
        gpa.free(self.k);
        gpa.free(self.v);
    }

    fn clone(self: KvArena, gpa: std.mem.Allocator) !KvArena {
        const k = try gpa.dupe([D]f32, self.k);
        errdefer gpa.free(k);
        const v = try gpa.dupe([D]f32, self.v);
        return .{ .k = k, .v = v };
    }
};

fn attendRange(q: [D]f32, arena: *const KvArena, kv_base: u64, end_pos: u32) [D]f32 {
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    var max_s: f32 = -std.math.inf(f32);
    var p: u32 = 0;
    while (p <= end_pos) : (p += 1) {
        const slot: usize = @intCast(kv_base + p);
        const s = dotD(q, arena.k[slot]) * inv_sqrt_d;
        if (s > max_s) max_s = s;
    }
    var sum_exp: f32 = 0.0;
    var acc: [D]f32 = @splat(0.0);
    p = 0;
    while (p <= end_pos) : (p += 1) {
        const slot: usize = @intCast(kv_base + p);
        const e = @exp(dotD(q, arena.k[slot]) * inv_sqrt_d - max_s);
        sum_exp += e;
        for (0..D) |d| acc[d] += e * arena.v[slot][d];
    }
    const inv = 1.0 / sum_exp;
    for (0..D) |d| acc[d] *= inv;
    return acc;
}

/// Serial B=1 reference prefill for one lane from `pos_offset` over `tokens`, returning final-token logits.
fn runSoloPrefill(
    w: *const OracleWeights,
    arena: *KvArena,
    kv_base: u64,
    pos_offset: u32,
    tokens: []const u32,
    out_logits: *[V]f32,
) void {
    var last_h: [D]f32 = @splat(0.0);
    for (tokens, 0..) |tok, local| {
        const pos: u32 = pos_offset + @as(u32, @intCast(local));
        const x = w.embed[tok % V];
        const q = applyRope(matVec(D, &w.wq, x), pos, w.inv_freq);
        const k = applyRope(matVec(D, &w.wk, x), pos, w.inv_freq);
        const v = matVec(D, &w.wv, x);
        const slot: usize = @intCast(kv_base + pos);
        arena.k[slot] = k;
        arena.v[slot] = v;
        const attn = attendRange(q, arena, kv_base, pos);
        const proj = matVec(D, &w.wo, attn);
        var resid: [D]f32 = undefined;
        for (0..D) |d| resid[d] = x[d] + proj[d];
        last_h = moeFfn(w, resid);
    }
    out_logits.* = matVec(V, &w.lm_head, last_h);
}

fn attendPacked(
    q: [D]f32,
    arena: *const KvArena,
    batch: *const PackedPrefillBatch,
    query_row: u32,
) [D]f32 {
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    var max_s: f32 = -std.math.inf(f32);
    for (batch.lanes, 0..) |lane, l_idx| {
        const key_lane: u16 = @intCast(l_idx);
        const end_p = lane.pos_offset + lane.token_len;
        var p: u32 = 0;
        while (p < end_p) : (p += 1) {
            if (!batch.attendsTo(query_row, key_lane, p)) continue;
            const slot: usize = @intCast(lane.kv_base + p);
            const s = dotD(q, arena.k[slot]) * inv_sqrt_d;
            if (s > max_s) max_s = s;
        }
    }
    var sum_exp: f32 = 0.0;
    var acc: [D]f32 = @splat(0.0);
    for (batch.lanes, 0..) |lane, l_idx| {
        const key_lane: u16 = @intCast(l_idx);
        const end_p = lane.pos_offset + lane.token_len;
        var p: u32 = 0;
        while (p < end_p) : (p += 1) {
            if (!batch.attendsTo(query_row, key_lane, p)) continue;
            const slot: usize = @intCast(lane.kv_base + p);
            const e = @exp(dotD(q, arena.k[slot]) * inv_sqrt_d - max_s);
            sum_exp += e;
            for (0..D) |d| acc[d] += e * arena.v[slot][d];
        }
    }
    const inv = 1.0 / sum_exp;
    for (0..D) |d| acc[d] *= inv;
    return acc;
}

/// Packed B >= 2 prefill executing strictly through `PackedPrefillBatch` arrays, causal mask, and padded rows.
fn runPackedPrefill(
    gpa: std.mem.Allocator,
    w: *const OracleWeights,
    arena: *KvArena,
    batch: *const PackedPrefillBatch,
    layout: pack.LogitLayout,
) ![]f32 {
    const q_rows = try gpa.alloc([D]f32, batch.padded_tokens);
    defer gpa.free(q_rows);
    const x_rows = try gpa.alloc([D]f32, batch.padded_tokens);
    defer gpa.free(x_rows);
    // Pass 1: Q/K/V projection, RoPE at per-row position, and KV write strictly for active rows.
    for (0..batch.padded_tokens) |row_idx| {
        const row: u32 = @intCast(row_idx);
        const lane_id = batch.lane_indices[row];
        if (lane_id == pack.invalid_lane) {
            q_rows[row] = @splat(std.math.nan(f32));
            x_rows[row] = @splat(std.math.nan(f32));
            continue;
        }
        const x = w.embed[batch.tokens[row] % V];
        const pos = batch.positions[row];
        x_rows[row] = x;
        q_rows[row] = applyRope(matVec(D, &w.wq, x), pos, w.inv_freq);
        const k = applyRope(matVec(D, &w.wk, x), pos, w.inv_freq);
        const v = matVec(D, &w.wv, x);
        const slot: usize = @intCast(batch.kv_offsets[row]);
        arena.k[slot] = k;
        arena.v[slot] = v;
    }

    const out_rows: usize = switch (layout) {
        .compact_per_lane => batch.lane_count,
        .full_packed_rows => batch.padded_tokens,
    };
    const logits = try gpa.alloc(f32, out_rows * V);
    @memset(logits, sentinel_f32);

    // Pass 2: strict per-lane causal attention across all lanes gated by attendsTo, MoE FFN, and sample_mask logits.
    for (0..batch.padded_tokens) |row_idx| {
        const row: u32 = @intCast(row_idx);
        const lane_id = batch.lane_indices[row];
        if (lane_id == pack.invalid_lane) {
            try t.expect(!batch.attendsTo(row, 0, 0));
            try t.expect(!batch.attendsToPacked(row, 0));
            continue;
        }
        const lane = batch.lanes[lane_id];
        const q_pos = batch.positions[row];
        try t.expect(batch.attendsTo(row, lane_id, q_pos));
        try t.expect(batch.attendsToPacked(row, row));
        try t.expect(!batch.attendsTo(row, lane_id, q_pos + 1));
        if (batch.active_tokens < batch.padded_tokens) {
            try t.expect(!batch.attendsToPacked(row, batch.active_tokens));
        }
        const peer: u16 = @intCast((lane_id + 1) % batch.lane_count);
        try t.expect(!batch.attendsTo(row, peer, 0));

        const attn = attendPacked(q_rows[row], arena, batch, row);
        const proj = matVec(D, &w.wo, attn);
        var resid: [D]f32 = undefined;
        for (0..D) |d| resid[d] = x_rows[row][d] + proj[d];
        const h = moeFfn(w, resid);
        if (batch.sample_mask[row] == 1) {
            const row_logits = matVec(V, &w.lm_head, h);
            const dst_row: usize = switch (layout) {
                .compact_per_lane => lane.logit_slot,
                .full_packed_rows => row,
            };
            @memcpy(logits[dst_row * V ..][0..V], &row_logits);
        }
    }
    return logits;
}

fn expectBitsEqualF32(a: f32, b: f32) !void {
    try t.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
}

fn expectEquivalenceForBatch(
    w: *const OracleWeights,
    shape: cohort.PackedShape,
    lane_count: usize,
    seed: u64,
    layout: pack.LogitLayout,
) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const guard_slots: u64 = 4;
    const stride: u64 = 160;
    const total_slots: usize = @intCast((lane_count + 1) * stride);

    var base_arena = try KvArena.init(t.allocator, total_slots);
    defer base_arena.deinit(t.allocator);

    var prompt_storage: [cohort.max_batch][128]u32 = undefined;
    var prefix_lens: [cohort.max_batch]u32 = @splat(0);
    var tail_lens: [cohort.max_batch]u32 = @splat(0);
    var kv_bases: [cohort.max_batch]u64 = @splat(0);
    var kv_caps: [cohort.max_batch]u64 = @splat(0);

    var sum_tail: u32 = 0;
    for (0..lane_count) |i| {
        const rem_lanes: u32 = @intCast(lane_count - i - 1);
        const max_here = @min(shape.max_req_tokens, @min(@as(u32, 48), shape.packed_tokens - sum_tail - rem_lanes));
        const tail = rng.intRangeAtMost(u32, 1, @max(@as(u32, 1), max_here));
        const prefix: u32 = if (i % 2 == 0) rng.intRangeAtMost(u32, 1, 24) else 0;
        prefix_lens[i] = prefix;
        tail_lens[i] = tail;
        sum_tail += tail;
        kv_bases[i] = guard_slots + @as(u64, @intCast(i)) * stride;
        kv_caps[i] = stride - guard_slots;
        for (0..prefix + tail) |k| prompt_storage[i][k] = rng.intRangeLessThan(u32, 0, V);
        // Pre-populate warm prefix KV state identically in the shared base arena before splitting serial vs packed.
        if (prefix > 0) {
            var warm_logits: [V]f32 = undefined;
            runSoloPrefill(w, &base_arena, kv_bases[i], 0, prompt_storage[i][0..prefix], &warm_logits);
        }
    }

    var serial_arena = try base_arena.clone(t.allocator);
    defer serial_arena.deinit(t.allocator);
    var packed_arena = try base_arena.clone(t.allocator);
    defer packed_arena.deinit(t.allocator);

    var serial_logits: [cohort.max_batch][V]f32 = undefined;
    var inputs: [cohort.max_batch]LaneInput = undefined;
    for (0..lane_count) |i| {
        const tail = prompt_storage[i][prefix_lens[i]..][0..tail_lens[i]];
        runSoloPrefill(w, &serial_arena, kv_bases[i], prefix_lens[i], tail, &serial_logits[i]);
        inputs[i] = .{
            .request_id = 500 + @as(u64, @intCast(i)),
            .lane_id = @intCast(i),
            .offer_index = @intCast(i),
            .tokens = tail,
            .pos_offset = prefix_lens[i],
            .kv_base = kv_bases[i],
            .kv_capacity = kv_caps[i],
        };
    }

    // Use adversarial pad_token_id to prove padded tail slots can never perturb active lanes.
    var batch = try PackedPrefillBatch.build(t.allocator, shape, inputs[0..lane_count], .{ .pad_to_shape = true, .pad_token_id = 0xDEAD_BEEF });
    defer batch.deinit(t.allocator);
    try batch.validate();

    const packed_logits = try runPackedPrefill(t.allocator, w, &packed_arena, &batch, layout);
    defer t.allocator.free(packed_logits);

    var unpacked: [cohort.max_batch][V]f32 = undefined;
    var lane_outs: [cohort.max_batch]pack.LaneLogitOut = undefined;
    for (0..lane_count) |i| lane_outs[i] = .{ .status = .ok, .logits = &unpacked[i] };
    try batch.scatterFinalLogits(packed_logits, V, layout, lane_outs[0..lane_count]);

    // Verify 0-ULP bit-exact equality on every KV slot (including guard sentinels) and every final-token logit.
    for (0..total_slots) |slot| {
        for (0..D) |d| {
            try expectBitsEqualF32(serial_arena.k[slot][d], packed_arena.k[slot][d]);
            try expectBitsEqualF32(serial_arena.v[slot][d], packed_arena.v[slot][d]);
        }
    }
    for (0..lane_count) |i| {
        for (0..V) |v_idx| try expectBitsEqualF32(serial_logits[i][v_idx], unpacked[i][v_idx]);
        // Confirm guard sentinels before each lane's KV region were never overwritten.
        const guard_slot: usize = @intCast(kv_bases[i] - 1);
        for (0..D) |d| {
            try expectBitsEqualF32(sentinel_f32, packed_arena.k[guard_slot][d]);
            try expectBitsEqualF32(sentinel_f32, packed_arena.v[guard_slot][d]);
        }
    }
}

test "oracle: serial B=1 vs packed B=2,3,4,8,16 bit-exact equivalence across mixed warm-prefix and cold turns" {
    const w = OracleWeights.init(0x7050_f01d_0000_0001);
    const cases = [_]struct { shape_idx: usize, lanes: usize, seed: u64, layout: pack.LogitLayout }{
        .{ .shape_idx = 0, .lanes = 2, .seed = 101, .layout = .compact_per_lane },
        .{ .shape_idx = 1, .lanes = 3, .seed = 202, .layout = .full_packed_rows },
        .{ .shape_idx = 1, .lanes = 4, .seed = 303, .layout = .compact_per_lane },
        .{ .shape_idx = 3, .lanes = 8, .seed = 404, .layout = .full_packed_rows },
        .{ .shape_idx = 6, .lanes = 16, .seed = 505, .layout = .compact_per_lane },
        .{ .shape_idx = 6, .lanes = 16, .seed = 606, .layout = .full_packed_rows },
    };
    for (cases) |c| {
        try expectEquivalenceForBatch(&w, cohort.default_shapes[c.shape_idx], c.lanes, c.seed, c.layout);
    }
}

test "oracle: lane permutation invariance and cross-lane mutation isolation are strictly 0-ULP bit-exact" {
    const w = OracleWeights.init(0x7050_f01d_0000_0002);
    const shape = cohort.default_shapes[1];
    const t0 = [_]u32{ 3, 1, 4, 1, 5, 9 };
    const t1 = [_]u32{ 2, 6, 5, 3 };
    const t2 = [_]u32{ 8, 9, 7, 9, 3, 2, 3, 8 };
    const t1_alt = [_]u32{ 29, 28, 27, 26 };

    const inputs_fwd = [_]LaneInput{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &t0, .pos_offset = 0, .kv_base = 0, .kv_capacity = 32 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t1, .pos_offset = 0, .kv_base = 32, .kv_capacity = 32 },
        .{ .request_id = 3, .lane_id = 2, .offer_index = 2, .tokens = &t2, .pos_offset = 0, .kv_base = 64, .kv_capacity = 32 },
    };
    const inputs_rev = [_]LaneInput{ inputs_fwd[2], inputs_fwd[0], inputs_fwd[1] };
    const inputs_mut = [_]LaneInput{
        inputs_fwd[0],
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &t1_alt, .pos_offset = 0, .kv_base = 32, .kv_capacity = 32 },
        inputs_fwd[2],
    };

    var a_fwd = try KvArena.init(t.allocator, 96);
    defer a_fwd.deinit(t.allocator);
    var a_rev = try KvArena.init(t.allocator, 96);
    defer a_rev.deinit(t.allocator);
    var a_mut = try KvArena.init(t.allocator, 96);
    defer a_mut.deinit(t.allocator);

    var b_fwd = try PackedPrefillBatch.build(t.allocator, shape, &inputs_fwd, .{});
    defer b_fwd.deinit(t.allocator);
    var b_rev = try PackedPrefillBatch.build(t.allocator, shape, &inputs_rev, .{});
    defer b_rev.deinit(t.allocator);
    var b_mut = try PackedPrefillBatch.build(t.allocator, shape, &inputs_mut, .{});
    defer b_mut.deinit(t.allocator);

    const l_fwd = try runPackedPrefill(t.allocator, &w, &a_fwd, &b_fwd, .compact_per_lane);
    defer t.allocator.free(l_fwd);
    const l_rev = try runPackedPrefill(t.allocator, &w, &a_rev, &b_rev, .compact_per_lane);
    defer t.allocator.free(l_rev);
    const l_mut = try runPackedPrefill(t.allocator, &w, &a_mut, &b_mut, .compact_per_lane);
    defer t.allocator.free(l_mut);

    // Reversed order lane 1 holds inputs_fwd[0], lane 2 holds inputs_fwd[1], lane 0 holds inputs_fwd[2].
    for (0..V) |v_idx| {
        try expectBitsEqualF32(l_fwd[0 * V + v_idx], l_rev[1 * V + v_idx]);
        try expectBitsEqualF32(l_fwd[1 * V + v_idx], l_rev[2 * V + v_idx]);
        try expectBitsEqualF32(l_fwd[2 * V + v_idx], l_rev[0 * V + v_idx]);
        // Mutating lane 1 must leave lanes 0 and 2 bit-for-bit untouched.
        try expectBitsEqualF32(l_fwd[0 * V + v_idx], l_mut[0 * V + v_idx]);
        try expectBitsEqualF32(l_fwd[2 * V + v_idx], l_mut[2 * V + v_idx]);
    }
}

test "oracle: per-lane failure and cancellation isolation commits healthy lanes and rolls back failed lanes" {
    const w = OracleWeights.init(0x7050_f01d_0000_0003);
    const shape = cohort.default_shapes[1];
    const t0 = [_]u32{ 1, 2, 3, 4 };
    const t1 = [_]u32{ 5, 6, 7 };
    const t2 = [_]u32{ 8, 9, 10, 11, 12 };
    const t3 = [_]u32{ 13, 14 };
    const inputs = [_]LaneInput{
        .{ .request_id = 10, .lane_id = 0, .offer_index = 0, .tokens = &t0, .pos_offset = 10, .kv_base = 0, .kv_capacity = 64 },
        .{ .request_id = 11, .lane_id = 1, .offer_index = 1, .tokens = &t1, .pos_offset = 20, .kv_base = 64, .kv_capacity = 64 },
        .{ .request_id = 12, .lane_id = 2, .offer_index = 2, .tokens = &t2, .pos_offset = 5, .kv_base = 128, .kv_capacity = 64 },
        .{ .request_id = 13, .lane_id = 3, .offer_index = 3, .tokens = &t3, .pos_offset = 0, .kv_base = 192, .kv_capacity = 64 },
    };
    var batch = try PackedPrefillBatch.build(t.allocator, shape, &inputs, .{});
    defer batch.deinit(t.allocator);

    var arena = try KvArena.init(t.allocator, 256);
    defer arena.deinit(t.allocator);
    // Seed warm prefix slots so attention reads finite keys for lanes 0..2.
    var dummy: [V]f32 = undefined;
    const warm_toks: [20]u32 = @splat(1);
    runSoloPrefill(&w, &arena, 0, 0, warm_toks[0..10], &dummy);
    runSoloPrefill(&w, &arena, 64, 0, warm_toks[0..20], &dummy);
    runSoloPrefill(&w, &arena, 128, 0, warm_toks[0..5], &dummy);

    const packed_logits = try runPackedPrefill(t.allocator, &w, &arena, &batch, .full_packed_rows);
    defer t.allocator.free(packed_logits);

    var out0: [V]f32 = @splat(sentinel_f32);
    var out2: [V]f32 = @splat(sentinel_f32);
    var out3: [V]f32 = @splat(sentinel_f32);
    var lane_outs = [_]pack.LaneLogitOut{
        .{ .status = .ok, .logits = &out0 },
        .{ .status = .failed, .logits = null },
        .{ .status = .cancelled, .logits = &out2 },
        .{ .status = .ok, .logits = &out3 },
    };
    try batch.scatterFinalLogits(packed_logits, V, .full_packed_rows, &lane_outs);

    // Cancelled lane's output buffer must stay untouched; healthy lanes receive exact rows.
    for (out2) |x| try expectBitsEqualF32(sentinel_f32, x);
    for (0..V) |v_idx| {
        try expectBitsEqualF32(packed_logits[batch.lanes[0].sample_row * V + v_idx], out0[v_idx]);
        try expectBitsEqualF32(packed_logits[batch.lanes[3].sample_row * V + v_idx], out3[v_idx]);
    }

    const statuses = [_]pack.LaneStatus{ .ok, .failed, .cancelled, .ok };
    var commits: [4]pack.LaneCommit = undefined;
    try batch.commitConsumedTokens(&statuses, &commits);

    try t.expectEqual(@as(u32, 4), commits[0].consumed_tokens);
    try t.expectEqual(@as(u32, 14), commits[0].new_kv_len);
    try t.expectEqual(@as(u64, 10), commits[0].kv_write_start);
    try t.expectEqual(@as(u64, 14), commits[0].kv_write_end);

    try t.expectEqual(@as(u32, 0), commits[1].consumed_tokens);
    try t.expectEqual(@as(u32, 20), commits[1].new_kv_len);
    try t.expectEqual(commits[1].kv_write_start, commits[1].kv_write_end);

    try t.expectEqual(@as(u32, 0), commits[2].consumed_tokens);
    try t.expectEqual(@as(u32, 5), commits[2].new_kv_len);
    try t.expectEqual(commits[2].kv_write_start, commits[2].kv_write_end);

    try t.expectEqual(@as(u32, 2), commits[3].consumed_tokens);
    try t.expectEqual(@as(u32, 2), commits[3].new_kv_len);
    try t.expectEqual(@as(u64, 192), commits[3].kv_write_start);
    try t.expectEqual(@as(u64, 194), commits[3].kv_write_end);
}
