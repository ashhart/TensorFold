//! Batch-invariant verification of a heterogeneous multi-stream round: greedy and lossless rejection sampling.
const std = @import("std");
const ms = @import("multi_stream_spec.zig");

const Stream = ms.Stream;
const Result = ms.Result;
const Outcome = ms.Outcome;
const VerifyError = ms.VerifyError;

/// One round's packed rows, laid out in `streams` order as a batched verify pass returns them.
pub const Batch = struct {
    vocab: u32,
    max_k: u8,
    streams: []const Stream,
    /// Each stream contributes `draft.len + 1` rows of `vocab`: probabilities (sample) or logits (greedy).
    target: []const f32,
    /// Each sampling stream contributes `draft.len` draft-probability rows; greedy streams contribute none.
    draft: []const f32 = &.{},
};

pub const BatchError = error{ EmptyBatch, BatchTooLarge, BadVocab, BadDepth, PackedShape, OutOfMemory };

/// Verifies every stream from its own rows only; the caller frees the returned slice with `gpa`.
pub fn verifyBatch(gpa: std.mem.Allocator, b: Batch) BatchError![]Result {
    if (b.streams.len == 0) return error.EmptyBatch;
    if (b.streams.len > ms.max_batch) return error.BatchTooLarge;
    if (b.vocab == 0 or b.vocab > ms.max_vocab) return error.BadVocab;
    if (b.max_k > ms.max_depth) return error.BadDepth;
    const v: usize = b.vocab;
    var target_rows: usize = 0;
    var draft_rows: usize = 0;
    for (b.streams) |s| {
        target_rows = std.math.add(usize, target_rows, rowsOf(s).target) catch return error.PackedShape;
        draft_rows = std.math.add(usize, draft_rows, rowsOf(s).draft) catch return error.PackedShape;
    }
    const target_len = std.math.mul(usize, target_rows, v) catch return error.PackedShape;
    const draft_len = std.math.mul(usize, draft_rows, v) catch return error.PackedShape;
    if (target_len != b.target.len or draft_len != b.draft.len) return error.PackedShape;
    const out = try gpa.alloc(Result, b.streams.len);
    var t_at: usize = 0;
    var d_at: usize = 0;
    for (b.streams, out) |s, *r| {
        const t_len = rowsOf(s).target * v;
        const d_len = rowsOf(s).draft * v;
        r.* = verifyOne(s, b.vocab, b.max_k, b.target[t_at..][0..t_len], b.draft[d_at..][0..d_len]);
        t_at += t_len;
        d_at += d_len;
    }
    return out;
}

/// Rows a stream occupies in the packed buffers; cancelled streams keep their slots so layout never shifts.
pub fn rowsOf(s: Stream) struct { target: usize, draft: usize } {
    const k = s.draft.len;
    return .{ .target = k +| 1, .draft = if (s.mode == .sample) k else 0 };
}

/// Pure per-stream round; requires `1 <= vocab <= ms.max_vocab` and `max_k <= ms.max_depth`.
pub fn verifyOne(s: Stream, vocab: u32, max_k: u8, target: []const f32, draft: []const f32) Result {
    var o: Outcome = .{};
    if (s.cancelled) {
        o.stop = .cancelled;
        return .{ .ok = o };
    }
    if (s.max_new_tokens == 0) {
        o.stop = .max_tokens;
        return .{ .ok = o };
    }
    check(s, vocab, max_k, target, draft) catch |e| return .{ .refused = e };
    const v: usize = vocab;
    const k = s.draft.len;
    for (s.draft, 0..) |d, i| {
        const p = target[i * v ..][0..v];
        switch (s.mode) {
            .greedy => {
                const best = argmax(p);
                if (best != d) return finish(&o, s, best, .correction, 0);
            },
            .sample => {
                const q = draft[i * v ..][0..v];
                const u = ms.unit(ms.draw(s.seed, s.step_index, s.id, 2 * i));
                if (!(u < acceptRatio(p[d], q[d]))) {
                    const bits = ms.draw(s.seed, s.step_index, s.id, 2 * i + 1);
                    const tok = pick(p, q, ms.unit(bits)) orelse return .{ .refused = error.ZeroSum };
                    return finish(&o, s, tok, .residual, bits);
                }
            },
        }
        o.accepted += 1;
        if (push(&o, s, d)) return .{ .ok = o };
    }
    const last = target[k * v ..][0..v];
    return switch (s.mode) {
        .greedy => finish(&o, s, argmax(last), .bonus, 0),
        .sample => blk: {
            const bits = ms.draw(s.seed, s.step_index, s.id, 2 * k + 1);
            const tok = pick(last, null, ms.unit(bits)) orelse break :blk .{ .refused = error.ZeroSum };
            break :blk finish(&o, s, tok, .bonus, bits);
        },
    };
}

/// `min(1, p / q)` in f64; `q > 0` is checked before any draw.
pub fn acceptRatio(p: f32, q: f32) f64 {
    const pp: f64 = p;
    const qq: f64 = q;
    return if (pp >= qq) 1.0 else pp / qq;
}

/// Lowest id among the largest logits; `-0` and `+0` tie, so the lower id wins.
pub fn argmax(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |x, i| {
        if (x > row[best]) best = i;
    }
    return @intCast(best);
}

/// Samples `max(0, p - q)` (or `p` with no `q`) normalised by its ascending-order f64 sum; null when that is 0.
pub fn pick(p: []const f32, q: ?[]const f32, u: f64) ?u32 {
    const total = weightSum(p, q);
    if (!(total > 0)) return null;
    const goal = u * total;
    var acc: f64 = 0;
    var last: ?u32 = null;
    for (0..p.len) |i| {
        const w = weight(p, q, i);
        if (!(w > 0)) continue;
        acc += w;
        last = @intCast(i);
        if (goal < acc) return last;
    }
    return last;
}

/// The canonical sum: index order 0..vocab, one f64 accumulator, nothing reassociated.
pub fn weightSum(p: []const f32, q: ?[]const f32) f64 {
    var total: f64 = 0;
    for (0..p.len) |i| total += weight(p, q, i);
    return total;
}

fn weight(p: []const f32, q: ?[]const f32, i: usize) f64 {
    const pp: f64 = p[i];
    const qq: f64 = if (q) |row| row[i] else 0;
    return @max(0.0, pp - qq);
}

fn push(o: *Outcome, s: Stream, token: u32) bool {
    o.tokens[o.len] = token;
    o.len += 1;
    if (std.mem.indexOfScalar(u32, s.eos, token) != null) {
        o.stop = .eos;
        return true;
    }
    if (o.len >= s.max_new_tokens) {
        o.stop = .max_tokens;
        return true;
    }
    return false;
}

fn finish(o: *Outcome, s: Stream, token: u32, tail: ms.Tail, bits: u64) Result {
    o.tail = tail;
    o.tail_draw = bits;
    _ = push(o, s, token);
    return .{ .ok = o.* };
}

fn check(s: Stream, vocab: u32, max_k: u8, target: []const f32, draft: []const f32) VerifyError!void {
    const k = s.draft.len;
    if (k > max_k or k > ms.max_depth) return error.DraftTooLong;
    const v: usize = vocab;
    const rows = rowsOf(s);
    if (v == 0 or target.len != rows.target * v or draft.len != rows.draft * v) return error.RowShape;
    for (s.draft) |d| if (d >= vocab) return error.DraftTokenOutOfRange;
    for (target) |x| if (!std.math.isFinite(x)) return error.NonFinite;
    for (draft) |x| if (!std.math.isFinite(x)) return error.NonFinite;
    if (s.mode == .greedy) return;
    for (target) |x| if (x < 0) return error.NegativeProbability;
    for (draft) |x| if (x < 0) return error.NegativeProbability;
    for (s.draft, 0..) |d, i| if (!(draft[i * v + d] > 0)) return error.ImpossibleDraft;
    for (0..rows.target) |i| if (!(weightSum(target[i * v ..][0..v], null) > 0)) return error.ZeroSum;
    for (0..k) |i| if (!(weightSum(draft[i * v ..][0..v], null) > 0)) return error.ZeroSum;
    for (s.draft, 0..) |d, i| {
        const p = target[i * v ..][0..v];
        const q = draft[i * v ..][0..v];
        if (acceptRatio(p[d], q[d]) < 1 and !(weightSum(p, q) > 0)) return error.ZeroSum;
    }
}

test "argmax keeps the lowest id on ties, signed zeros included" {
    try std.testing.expectEqual(@as(u32, 1), argmax(&.{ 0.5, 2, 2, 1 }));
    try std.testing.expectEqual(@as(u32, 0), argmax(&.{ -0.0, 0.0, -1 }));
}
