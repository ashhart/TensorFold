//! Per-step full-vocabulary DSpark Markov candidate selection on GPU (TF_DSV41_DRAFT_FULL_MARKOV=1).

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const cuda = @import("cuda");
const tp = @import("tp");
const dk = @import("dsv41_kernels");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const graphs = @import("graphs.zig");
const dspark = @import("draft/dspark.zig");

/// TF_DSV41_DRAFT_FULL_MARKOV: 1 ranks full-vocabulary Markov-biased candidates per draft step on GPU (default 0).
pub fn enabledFromEnv() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_DRAFT_FULL_MARKOV", false);
}

/// Device buffers and weight bindings for full-vocabulary per-step Markov candidate selection.
pub const FullMarkov = struct {
    scores: cuda.DeviceBuffer,
    prev: cuda.DeviceBuffer,
    step_send: cuda.DeviceBuffer,
    step_dst: cuda.DeviceBuffer,
    w1: u64,
    w2: u64,
    V: usize,
    vocab_total: usize,
    block: usize,
    rank: usize,
    max_slots: usize,

    pub fn deinit(fm: *FullMarkov) void {
        fm.scores.free();
        fm.prev.free();
        fm.step_send.free();
        fm.step_dst.free();
    }

    /// Allocate scratch and bind GPU Markov weights when opted in; all ranks agree before activation.
    pub fn init(d: *const cuda.Driver, comm: tp.collective.Collective, agreement: *graphs.Agreement, r: *run.Runner, k: usize, vocab_lo: u32, max_slots: usize, V: usize, vocab_total: usize, block: usize, rank: usize) !?FullMarkov {
        if (!try enabledFromEnv()) return null;
        const ko = r.kernels.others(r.stream).f;
        const have = ko.ds_fm != null;
        const w1 = r.weights.get("dspark.markov.w1");
        const w2 = r.weights.get("dspark.markov.w2");
        const need = 2 * vocab_total * rank;
        const weights_ok = w1 != null and w2 != null and w1.?.kind == .bf16 and w2.?.kind == .bf16 and w1.?.len >= need and w2.?.len >= need;
        const shape_ok = max_slots >= 1 and max_slots <= 16 and V >= 1 and @as(usize, vocab_lo) + V <= vocab_total and block >= 1 and rank >= 1;
        const world = comm.world();
        var fm: ?FullMarkov = null;
        errdefer if (fm) |*f| f.deinit();
        if (have and weights_ok and shape_ok) {
            alloc: {
                var scores = cuda.DeviceBuffer.alloc(d, max_slots * V * 4) catch break :alloc;
                errdefer scores.free();
                var prev = cuda.DeviceBuffer.alloc(d, @max(max_slots * 4, 256)) catch break :alloc;
                errdefer prev.free();
                var step_send = cuda.DeviceBuffer.alloc(d, @max(max_slots * 2 * k * 4, 256)) catch break :alloc;
                errdefer step_send.free();
                var step_dst = cuda.DeviceBuffer.alloc(d, @max(world * max_slots * 2 * k * 4, 256)) catch break :alloc;
                errdefer step_dst.free();
                fm = .{
                    .scores = scores,
                    .prev = prev,
                    .step_send = step_send,
                    .step_dst = step_dst,
                    .w1 = w1.?.ptr,
                    .w2 = w2.?.ptr,
                    .V = V,
                    .vocab_total = vocab_total,
                    .block = block,
                    .rank = rank,
                    .max_slots = max_slots,
                };
            }
        }
        const ag = agreement.agree();
        if (!try ag.all(ag.ctx, fm != null)) {
            if (fm) |*f| f.deinit();
            std.log.scoped(.dsv41).warn("draft full markov: OFF on all ranks, TF_DSV41_DRAFT_FULL_MARKOV=1 asked for it (this rank: kernels {}, weights {}, shape {})", .{ have, weights_ok, shape_ok });
            return null;
        }
        if (comm.rank() == 0) std.log.scoped(.dsv41).info("draft full markov: on (TF_DSV41_DRAFT_FULL_MARKOV=1): V={d}/{d}, rank={d}, block={d}, max_slots={d}", .{ V, vocab_total, rank, block, max_slots });
        return fm;
    }

    /// Run per-step full-vocab Markov scoring, top-k gather, and bias stripping into `dst` [W][rows][2*k].
    pub fn launch(fm: *const FullMarkov, r: *run.Runner, comm: tp.collective.Collective, ops: dk.ops.Ops, logits_t: calls.Tensor, rows: usize, k: usize, world: usize, vocab_lo: u32, dst: u64) !void {
        const V: usize = @intCast(logits_t.shape[1]);
        if (rows % fm.block != 0) return error.Shape;
        const S = rows / fm.block;
        if (S == 0 or S > fm.max_slots or V > fm.V) return error.Shape;
        const s64 = r.addressOf("w.ds.i64") orelse return error.Unbound;
        const lg_ptr = try r.tensorAddr(logits_t);
        try dk.ds_fm.init(ops, s64, S, fm.block, fm.vocab_total, fm.prev.ptr);
        for (0..fm.block) |j| {
            try dk.ds_fm.score(ops, lg_ptr, fm.w1, fm.w2, fm.prev.ptr, fm.scores.ptr, S, fm.block, j, V, vocab_lo, fm.vocab_total, fm.rank, r.kernels.sms);
            try ops.dsCandidates(fm.scores.ptr, V, S, V, k, vocab_lo, fm.step_send.ptr);
            try comm.allGather(fm.step_send.ptr, fm.step_dst.ptr, S * 2 * k, .f32, r.stream.handle);
            try dk.ds_fm.step(ops, fm.step_dst.ptr, fm.w1, fm.w2, fm.prev.ptr, dst, world, S, fm.block, j, k, fm.vocab_total, fm.rank);
        }
    }

    /// Append baked-in device buffer addresses to `out` for CUDA graph fingerprinting.
    pub fn words(fm: *const FullMarkov, out: []u64) usize {
        const fw = [_]u64{ fm.scores.ptr, fm.prev.ptr, fm.step_send.ptr, fm.step_dst.ptr };
        @memcpy(out[0..fw.len], &fw);
        return fw.len;
    }
};

/// Check full-Markov gathered candidates for one rank: valid rank-local ID bounds, finiteness, and >= 1 live token/row.
pub fn checkRankCandidates(all: []const f32, rank: usize, rows: usize, k: usize, vocab_lo: u32, V: usize, mismatches: *u64) void {
    const lo: i64 = vocab_lo;
    const hi: i64 = lo + @as(i64, @intCast(V));
    for (0..rows) |i| {
        const got = all[(rank * rows + i) * 2 * k ..][0 .. 2 * k];
        var live: usize = 0;
        var bad = false;
        for (0..k) |j| {
            const gid: i32 = @bitCast(got[k + j]);
            const gv = got[j];
            if (gid == -1) continue;
            if (gid < lo or gid >= hi or !std.math.isFinite(gv)) {
                if (!quiet and mismatches.* < 4) std.log.err("draft full markov: invalid candidate (row {d} slot {d}: id {d} val {e}, rank range [{d}, {d}))", .{ i, j, gid, gv, lo, hi });
                bad = true;
                break;
            }
            live += 1;
        }
        if (bad or live == 0) mismatches.* += 1;
    }
}

/// Host reference for full-vocab Markov scoring + step bias stripping over W ranks, S slots, block n, local vocab V.
fn fullMarkovHostRef(gpa: std.mem.Allocator, base: []const f32, markov: dspark.Markov, anchors: []const u32, W: usize, S: usize, n: usize, V: usize, k: usize, gathered_out: []f32) !void {
    const scores = try gpa.alloc(f32, V);
    defer gpa.free(scores);
    const ids = try gpa.alloc(i32, k);
    defer gpa.free(ids);
    const vals = try gpa.alloc(f32, k);
    defer gpa.free(vals);
    const step_all = try gpa.alloc(f32, W * S * 2 * k);
    defer gpa.free(step_all);
    const prev = try gpa.alloc(i32, S);
    defer gpa.free(prev);
    const vocab_total = W * V;
    for (anchors, prev) |a, *p| p.* = if (a < vocab_total) @intCast(a) else -1;
    const rows = S * n;
    for (0..n) |j| {
        for (0..W) |w| {
            const lo: u32 = @intCast(w * V);
            for (0..S) |s| {
                const p = prev[s];
                for (0..V) |v| {
                    const b = base[((w * rows + s * n + j) * V) + v];
                    const dot: f32 = if (p >= 0) markov.bias(@intCast(p), lo + @as(u32, @intCast(v))) else 0.0;
                    scores[v] = b + dot;
                }
                try dspark.candidates(gpa, scores, lo, ids, vals);
                const dst = step_all[(w * S + s) * 2 * k ..][0 .. 2 * k];
                @memcpy(dst[0..k], vals);
                for (ids, dst[k..]) |id, *o| o.* = @bitCast(id);
            }
        }
        for (0..S) |s| {
            const old_prev = prev[s];
            var bv: f32 = -std.math.inf(f32);
            var bi: i32 = -1;
            for (0..W) |w| {
                const row = step_all[(w * S + s) * 2 * k ..][0 .. 2 * k];
                for (0..k) |t| {
                    const sc = row[t];
                    const id: i32 = @bitCast(row[k + t]);
                    if (id >= 0 and (bi < 0 or sc > bv or (sc == bv and id < bi))) {
                        bv = sc;
                        bi = id;
                    }
                }
            }
            for (0..W) |w| {
                const in_row = step_all[(w * S + s) * 2 * k ..][0 .. 2 * k];
                const out_row = gathered_out[(w * rows + s * n + j) * 2 * k ..][0 .. 2 * k];
                for (0..k) |t| {
                    const sc = in_row[t];
                    const id: i32 = @bitCast(in_row[k + t]);
                    const dot: f32 = if (id >= 0 and old_prev >= 0) markov.bias(@intCast(old_prev), @intCast(id)) else 0.0;
                    out_row[t] = sc - dot;
                    out_row[k + t] = @bitCast(id);
                }
            }
            if (bi >= 0 and bi < @as(i32, @intCast(vocab_total))) prev[s] = bi;
        }
    }
}

test "full markov: promotes token outside raw base top-k and preserves downstream chain parity" {
    const t = std.testing;
    const gpa = t.allocator;
    const W: usize = 2;
    const V: usize = 6;
    const vocab = W * V;
    const rank: usize = 4;
    const k: usize = 2;
    const S: usize = 2;
    const n: usize = 2;
    const rows = S * n;
    const w1 = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(w1);
    const w2 = try gpa.alloc(u16, vocab * rank);
    defer gpa.free(w2);
    @memset(w1, 0);
    @memset(w2, 0);
    // Anchor 0 -> token 11 (outside rank 1's raw top-2), then 11 -> token 5 (outside rank 0's raw top-2).
    w1[0 * rank + 0] = dspark.toBf16(4.0);
    w2[11 * rank + 0] = dspark.toBf16(3.0);
    w1[11 * rank + 1] = dspark.toBf16(4.0);
    w2[5 * rank + 1] = dspark.toBf16(3.0);
    // Slot 1: anchor 1 -> strong transition to token 4, then 4 -> token 10.
    w1[1 * rank + 2] = dspark.toBf16(4.0);
    w2[4 * rank + 2] = dspark.toBf16(3.0);
    w1[4 * rank + 3] = dspark.toBf16(4.0);
    w2[10 * rank + 3] = dspark.toBf16(3.0);
    const base = try gpa.alloc(f32, W * rows * V);
    defer gpa.free(base);
    for (0..W) |w| for (0..rows) |r| for (0..V) |v| {
        // Descending base scores per rank: local cols 0, 1 dominate raw top-2 (5.0, 4.0) while col 5 is 0.0.
        base[(w * rows + r) * V + v] = 5.0 - @as(f32, @floatFromInt(v));
    };
    const markov: dspark.Markov = .{ .w1 = w1, .w2 = w2, .rank = rank };
    const gathered = try gpa.alloc(f32, W * rows * 2 * k);
    defer gpa.free(gathered);
    const anchors = [_]u32{ 0, 1 };
    try fullMarkovHostRef(gpa, base, markov, &anchors, W, S, n, V, k, gathered);
    const cand = try gpa.alloc(i32, rows * W * k);
    defer gpa.free(cand);
    const cval = try gpa.alloc(f32, rows * W * k);
    defer gpa.free(cval);
    @import("dspark_rows.zig").ungather(gathered, W, rows, k, cand, cval);
    var drafts: [n]u32 = undefined;
    var conf: [n]f32 = undefined;
    try dspark.chain(gpa, markov, cand[0 .. n * W * k], cval[0 .. n * W * k], W * k, anchors[0], .{ .pos0 = 1 }, null, &drafts, &conf);
    try t.expectEqualSlices(u32, &.{ 11, 5 }, &drafts);
    try dspark.chain(gpa, markov, cand[n * W * k ..][0 .. n * W * k], cval[n * W * k ..][0 .. n * W * k], W * k, anchors[1], .{ .pos0 = 1 }, null, &drafts, &conf);
    try t.expectEqualSlices(u32, &.{ 4, 10 }, &drafts);
}

test "full markov: rank candidate validation accepts valid bounds and rejects out-of-range, non-finite, or empty rows" {
    const t = std.testing;
    var all = [_]f32{ 1.5, 0.5, @bitCast(@as(i32, 10)), @bitCast(@as(i32, 15)) };
    var mismatches: u64 = 0;
    checkRankCandidates(&all, 0, 1, 2, 10, 6, &mismatches);
    try t.expectEqual(@as(u64, 0), mismatches);
    // Out-of-range token id (16 >= vocab_lo + V = 16).
    all[3] = @bitCast(@as(i32, 16));
    checkRankCandidates(&all, 0, 1, 2, 10, 6, &mismatches);
    try t.expectEqual(@as(u64, 1), mismatches);
    // Non-finite score.
    all[3] = @bitCast(@as(i32, 15));
    all[0] = std.math.nan(f32);
    checkRankCandidates(&all, 0, 1, 2, 10, 6, &mismatches);
    try t.expectEqual(@as(u64, 2), mismatches);
    // Empty row (all -1 ids).
    all = .{ -std.math.inf(f32), -std.math.inf(f32), @bitCast(@as(i32, -1)), @bitCast(@as(i32, -1)) };
    checkRankCandidates(&all, 0, 1, 2, 10, 6, &mismatches);
    try t.expectEqual(@as(u64, 3), mismatches);
}

test "full markov: TF_DSV41_DRAFT_FULL_MARKOV defaults off and refuses invalid values" {
    const t = std.testing;
    const env = @import("sys").env;
    const name = "TF_DSV41_DRAFT_FULL_MARKOV";
    _ = env.unsetenv(name);
    defer _ = env.unsetenv(name);
    try t.expect(!try enabledFromEnv());
    _ = env.setenv(name, "1", 1);
    try t.expect(try enabledFromEnv());
    _ = env.setenv(name, " 1 ", 1);
    try t.expect(try enabledFromEnv());
    _ = env.setenv(name, "0", 1);
    try t.expect(!try enabledFromEnv());
    _ = env.setenv(name, "2", 1);
    try t.expectError(error.InvalidEnvironment, enabledFromEnv());
}
