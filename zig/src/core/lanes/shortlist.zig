//! Exact drafter head shortlist contract: pick top-k candidate IDs, then rescore only those target head rows.
const std = @import("std");

/// Maximum candidate tokens admitted in one shortlist rescore (#3627).
pub const max_shortlist: usize = 512;

/// Validated shortlist dimensions for a model vocabulary and hidden width.
pub const Config = struct {
    k: usize,
    vocab: usize,
    hidden: usize,

    pub fn validate(c: Config) !void {
        if (c.vocab == 0 or c.hidden == 0) return error.ShortlistInvalidShape;
        if (c.k == 0 or c.k > max_shortlist or c.k > c.vocab) return error.ShortlistInvalidK;
    }

    /// Bytes read when rescoring only the `k` shortlisted head rows of width `hidden`.
    pub fn shortlistBytes(c: Config, elem_bytes: usize) !u64 {
        try c.validate();
        const row = std.math.mul(u64, c.hidden, elem_bytes) catch return error.ShortlistOverflow;
        return std.math.mul(u64, c.k, row) catch return error.ShortlistOverflow;
    }

    /// Bytes read by a full-vocabulary head pass of width `hidden`.
    pub fn fullHeadBytes(c: Config, elem_bytes: usize) !u64 {
        try c.validate();
        const row = std.math.mul(u64, c.hidden, elem_bytes) catch return error.ShortlistOverflow;
        return std.math.mul(u64, c.vocab, row) catch return error.ShortlistOverflow;
    }
};

/// Winning candidate from exact head-row rescoring.
pub const Best = struct {
    id: u32,
    logit: f64,
};

fn betterF32(a_score: f32, a_id: u32, b_score: f32, b_id: u32) bool {
    return a_score > b_score or (a_score == b_score and a_id < b_id);
}

fn betterF64(a_score: f64, a_id: u32, b_score: f64, b_id: u32) bool {
    return a_score > b_score or (a_score == b_score and a_id < b_id);
}

/// Select `out_ids.len` unique top candidate token IDs from `approx_scores` (ties to lower token ID).
pub fn selectTopK(approx_scores: []const f32, out_ids: []u32) ![]u32 {
    const k = out_ids.len;
    if (k == 0 or k > max_shortlist or k > approx_scores.len) return error.ShortlistInvalidK;
    for (approx_scores) |s| if (!std.math.isFinite(s)) return error.ShortlistNonFiniteScore;

    var kept_scores: [max_shortlist]f32 = undefined;
    var count: usize = 0;

    for (approx_scores, 0..) |score, idx| {
        const id: u32 = @intCast(idx);
        if (count < k) {
            var pos = count;
            while (pos > 0 and betterF32(score, id, kept_scores[pos - 1], out_ids[pos - 1])) : (pos -= 1) {
                kept_scores[pos] = kept_scores[pos - 1];
                out_ids[pos] = out_ids[pos - 1];
            }
            kept_scores[pos] = score;
            out_ids[pos] = id;
            count += 1;
        } else if (betterF32(score, id, kept_scores[k - 1], out_ids[k - 1])) {
            var pos = k - 1;
            while (pos > 0 and betterF32(score, id, kept_scores[pos - 1], out_ids[pos - 1])) : (pos -= 1) {
                kept_scores[pos] = kept_scores[pos - 1];
                out_ids[pos] = out_ids[pos - 1];
            }
            kept_scores[pos] = score;
            out_ids[pos] = id;
        }
    }
    return out_ids[0..count];
}

fn widen(v: anytype) f32 {
    return if (@TypeOf(v) == u16) @bitCast(@as(u32, v) << 16) else v;
}

fn rescoreAny(
    comptime T: type,
    cfg: Config,
    hidden_row: []const T,
    head_rows: []const T,
    candidates: []const u32,
    out_logits: []f64,
) !Best {
    try cfg.validate();
    if (hidden_row.len != cfg.hidden) return error.ShortlistInvalidShape;
    const expected_head = std.math.mul(usize, cfg.vocab, cfg.hidden) catch return error.ShortlistOverflow;
    if (head_rows.len != expected_head) return error.ShortlistInvalidShape;
    if (candidates.len == 0 or candidates.len > cfg.k or out_logits.len != candidates.len) return error.ShortlistInvalidK;
    for (hidden_row) |v| if (!std.math.isFinite(widen(v))) return error.ShortlistNonFiniteInput;

    // Validate candidate IDs are in-bounds and distinct before reading target rows.
    for (candidates, 0..) |cid, i| {
        if (cid >= cfg.vocab) return error.ShortlistCandidateOutOfRange;
        for (candidates[0..i]) |prev| if (prev == cid) return error.ShortlistDuplicateCandidate;
    }

    var best: Best = undefined;
    for (candidates, 0..) |cid, i| {
        const row = head_rows[@as(usize, cid) * cfg.hidden ..][0..cfg.hidden];
        var sum: f64 = 0;
        for (hidden_row, row) |xv, wv| {
            const wf = widen(wv);
            if (!std.math.isFinite(wf)) return error.ShortlistNonFiniteWeight;
            sum += @as(f64, widen(xv)) * @as(f64, wf);
        }
        out_logits[i] = sum;
        if (i == 0 or betterF64(sum, cid, best.logit, best.id)) {
            best = .{ .id = cid, .logit = sum };
        }
    }
    return best;
}

/// Rescore only `candidates` against f32 target head rows in exact channel order.
pub fn rescoreF32(cfg: Config, hidden_row: []const f32, head_rows: []const f32, candidates: []const u32, out_logits: []f64) !Best {
    return rescoreAny(f32, cfg, hidden_row, head_rows, candidates, out_logits);
}

/// Rescore only `candidates` against BF16 target head rows in exact channel order.
pub fn rescoreBf16(cfg: Config, hidden_row: []const u16, head_rows: []const u16, candidates: []const u32, out_logits: []f64) !Best {
    return rescoreAny(u16, cfg, hidden_row, head_rows, candidates, out_logits);
}

/// Owned shortlist rescore result allocating candidate IDs and exact logits, freeing cleanly on OOM.
pub const OwnedResult = struct {
    ids: []u32,
    logits: []f64,
    best: Best,

    pub fn deinit(r: *OwnedResult, a: std.mem.Allocator) void {
        a.free(r.ids);
        a.free(r.logits);
    }
};

/// Select top-k candidates and rescore them against BF16 head rows using `a`.
pub fn selectAndRescoreBf16(
    a: std.mem.Allocator,
    cfg: Config,
    approx_scores: []const f32,
    hidden_row: []const u16,
    head_rows: []const u16,
) !OwnedResult {
    try cfg.validate();
    if (approx_scores.len != cfg.vocab) return error.ShortlistInvalidShape;
    const ids = try a.alloc(u32, cfg.k);
    errdefer a.free(ids);
    const logits = try a.alloc(f64, cfg.k);
    errdefer a.free(logits);
    const picked = try selectTopK(approx_scores, ids);
    const best = try rescoreBf16(cfg, hidden_row, head_rows, picked, logits);
    return .{ .ids = ids, .logits = logits, .best = best };
}
