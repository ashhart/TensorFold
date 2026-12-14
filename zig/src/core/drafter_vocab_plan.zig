//! Sliced draft LM-head gather/projection planner, exact ID remapping, and full-vocab verification helpers.
const std = @import("std");
const vocab_slice = @import("drafter_vocab_slice.zig");
const Slice = vocab_slice.Slice;

pub const Backend = enum { metal, cuda, host };

pub const HeadPlan = struct {
    backend: Backend,
    full_vocab: u32,
    slice_len: u32,
    padded_rows: u32,
    hidden: u32,
    tile: u32,
    row_bytes: usize,
    weight_bytes: usize,

    pub fn plan(backend: Backend, slice: *const Slice, hidden: u32, row_bytes: usize, tile: u32) !HeadPlan {
        if (hidden == 0 or row_bytes == 0) return error.InvalidHeadShape;
        const padded = try slice.paddedLen(tile);
        const weight_bytes = std.math.mul(usize, padded, row_bytes) catch return error.Overflow;
        return .{
            .backend = backend,
            .full_vocab = slice.full_vocab,
            .slice_len = slice.len(),
            .padded_rows = padded,
            .hidden = hidden,
            .tile = tile,
            .row_bytes = row_bytes,
            .weight_bytes = weight_bytes,
        };
    }

    pub fn reductionRatio(p: HeadPlan) f64 {
        return @as(f64, @floatFromInt(p.full_vocab)) / @as(f64, @floatFromInt(p.padded_rows));
    }
};

pub fn gatherPackedRows(
    full_weights: []const u8,
    full_vocab: u32,
    row_bytes: usize,
    slice: *const Slice,
    out_padded: []u8,
    padded_rows: u32,
) !void {
    if (slice.full_vocab != full_vocab or row_bytes == 0 or padded_rows < slice.len()) return error.InvalidHeadShape;
    const expected_full = std.math.mul(usize, full_vocab, row_bytes) catch return error.Overflow;
    const expected_out = std.math.mul(usize, padded_rows, row_bytes) catch return error.Overflow;
    if (full_weights.len < expected_full or out_padded.len < expected_out) return error.BufferTooSmall;
    for (slice.ids, 0..) |full_id, r| {
        const src = full_weights[@as(usize, full_id) * row_bytes ..][0..row_bytes];
        @memcpy(out_padded[r * row_bytes ..][0..row_bytes], src);
    }
    const used = @as(usize, slice.len()) * row_bytes;
    if (expected_out > used) @memset(out_padded[used..expected_out], 0);
}

pub fn gatherBf16Rows(
    full_weights: []const u16,
    full_vocab: u32,
    hidden: u32,
    slice: *const Slice,
    out_padded: []u16,
    padded_rows: u32,
) !void {
    const row_bytes = std.math.mul(usize, hidden, 2) catch return error.Overflow;
    return gatherPackedRows(
        std.mem.sliceAsBytes(full_weights),
        full_vocab,
        row_bytes,
        slice,
        std.mem.sliceAsBytes(out_padded),
        padded_rows,
    );
}

pub fn bf16ToF32(word: u16) f32 {
    return @bitCast(@as(u32, word) << 16);
}

pub fn f32ToBf16(x: f32) u16 {
    if (std.math.isNan(x)) return 0x7fc0;
    const b: u32 = @bitCast(x);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

pub fn projectBf16F32(hidden_bf16: []const u16, weights_bf16: []const u16, rows: usize, hidden: usize, out_logits: []f32) void {
    @setFloatMode(.strict);
    for (0..rows) |r| {
        const w_row = weights_bf16[r * hidden ..][0..hidden];
        var acc: f32 = 0.0;
        for (0..hidden) |k| acc += bf16ToF32(hidden_bf16[k]) * bf16ToF32(w_row[k]);
        out_logits[r] = acc;
    }
}

pub fn projectBf16(hidden_bf16: []const u16, weights_bf16: []const u16, rows: usize, hidden: usize, out_bf16: []u16) void {
    @setFloatMode(.strict);
    for (0..rows) |r| {
        const w_row = weights_bf16[r * hidden ..][0..hidden];
        var acc: f32 = 0.0;
        for (0..hidden) |k| acc += bf16ToF32(hidden_bf16[k]) * bf16ToF32(w_row[k]);
        out_bf16[r] = f32ToBf16(acc);
    }
}

pub fn remapIds(slice: *const Slice, compact_ids: []const u32, out_full_ids: []u32) !void {
    if (compact_ids.len != out_full_ids.len) return error.InvalidHeadShape;
    for (compact_ids, out_full_ids) |cid, *dst| dst.* = try slice.sliceToFull(cid);
}

pub fn remapIdsInPlace(slice: *const Slice, ids: []u32) !void {
    for (ids) |*slot| slot.* = try slice.sliceToFull(slot.*);
}

pub fn remapArgmaxF32(slice: *const Slice, compact_logits: []const f32) !u32 {
    const n: usize = slice.len();
    if (compact_logits.len < n or n == 0) return error.InvalidHeadShape;
    var best_val: f32 = compact_logits[0];
    var best_full: u32 = slice.ids[0];
    if (std.math.isNan(best_val)) return error.NonFiniteDraftLogit;
    for (1..n) |i| {
        const v = compact_logits[i];
        if (std.math.isNan(v)) return error.NonFiniteDraftLogit;
        const full_id = slice.ids[i];
        if (v > best_val or (v == best_val and full_id < best_full)) {
            best_val = v;
            best_full = full_id;
        }
    }
    return best_full;
}

pub fn remapArgmaxBf16(slice: *const Slice, compact_logits: []const u16) !u32 {
    const n: usize = slice.len();
    if (compact_logits.len < n or n == 0) return error.InvalidHeadShape;
    var best_val: f32 = bf16ToF32(compact_logits[0]);
    var best_full: u32 = slice.ids[0];
    if (std.math.isNan(best_val)) return error.NonFiniteDraftLogit;
    for (1..n) |i| {
        const v = bf16ToF32(compact_logits[i]);
        if (std.math.isNan(v)) return error.NonFiniteDraftLogit;
        const full_id = slice.ids[i];
        if (v > best_val or (v == best_val and full_id < best_full)) {
            best_val = v;
            best_full = full_id;
        }
    }
    return best_full;
}

pub fn remapTopKF32(slice: *const Slice, compact_logits: []const f32, k: usize, out_full_ids: []u32, out_vals: []f32) !usize {
    const n: usize = slice.len();
    if (compact_logits.len < n or out_full_ids.len < k or out_vals.len < k) return error.InvalidHeadShape;
    const take = @min(k, n);
    if (take == 0) return 0;
    for (0..n) |i| if (std.math.isNan(compact_logits[i])) return error.NonFiniteDraftLogit;
    var selected: usize = 0;
    for (0..n) |i| {
        const v = compact_logits[i];
        const full_id = slice.ids[i];
        if (selected == take) {
            const worst_v = out_vals[take - 1];
            const worst_id = out_full_ids[take - 1];
            if (v < worst_v or (v == worst_v and full_id >= worst_id)) continue;
        }
        var pos: usize = if (selected < take) selected else take - 1;
        if (selected < take) selected += 1;
        while (pos > 0) {
            const prev_v = out_vals[pos - 1];
            const prev_id = out_full_ids[pos - 1];
            if (v > prev_v or (v == prev_v and full_id < prev_id)) {
                out_vals[pos] = prev_v;
                out_full_ids[pos] = prev_id;
                pos -= 1;
            } else break;
        }
        out_vals[pos] = v;
        out_full_ids[pos] = full_id;
    }
    return selected;
}

pub const VerifyOutcome = struct {
    accepted: u32,
    committed: u32,
    bonus_token: u32,
    out_of_slice_emitted: bool,
};

pub fn verifyExactSequence(
    full_target_tokens: []const u32,
    draft_full_ids: []const u32,
    slice: *const Slice,
    out_committed: []u32,
) !VerifyOutcome {
    const rows = draft_full_ids.len + 1;
    if (full_target_tokens.len < rows or out_committed.len < rows) return error.InvalidHeadShape;
    for (full_target_tokens[0..rows]) |tok| if (tok >= slice.full_vocab) return error.TokenOutOfRange;
    for (draft_full_ids) |tok| if (tok >= slice.full_vocab) return error.TokenOutOfRange;
    var accepted: u32 = 0;
    var out_of_slice = false;
    for (draft_full_ids, 0..) |d_tok, k| {
        const t_tok = full_target_tokens[k];
        out_committed[k] = t_tok;
        if (!slice.contains(t_tok)) out_of_slice = true;
        if (t_tok == d_tok) {
            accepted = @intCast(k + 1);
        } else {
            break;
        }
    }
    if (accepted == draft_full_ids.len) {
        const bonus = full_target_tokens[accepted];
        out_committed[accepted] = bonus;
        if (!slice.contains(bonus)) out_of_slice = true;
    }
    return .{
        .accepted = accepted,
        .committed = accepted + 1,
        .bonus_token = out_committed[accepted],
        .out_of_slice_emitted = out_of_slice,
    };
}

pub const RejectionStep = struct {
    accepted: bool,
    token: u32,
    out_of_slice: bool,
};

// Exact speculative rejection with q(x) = 0 for every out-of-slice token x.
pub fn verifyRejectionStep(
    full_target_probs: []const f64,
    slice: *const Slice,
    slice_draft_probs: []const f64,
    draft_full_id: u32,
    u_accept: f64,
    u_residual: f64,
) !RejectionStep {
    if (full_target_probs.len != slice.full_vocab or slice_draft_probs.len != slice.len()) return error.InvalidHeadShape;
    const s_idx = slice.fullToSlice(draft_full_id) orelse return error.InvalidSliceIndex;
    const q_d = slice_draft_probs[s_idx];
    const p_d = full_target_probs[draft_full_id];
    if (q_d > 0.0 and u_accept * q_d <= p_d) {
        return .{ .accepted = true, .token = draft_full_id, .out_of_slice = false };
    }
    var z: f64 = 0.0;
    for (full_target_probs, 0..) |p_x, x| {
        const q_x: f64 = if (slice.fullToSlice(@intCast(x))) |si| slice_draft_probs[si] else 0.0;
        const diff = p_x - q_x;
        if (diff > 0.0) z += diff;
    }
    if (!(z > 0.0)) return .{ .accepted = true, .token = draft_full_id, .out_of_slice = false };
    const target_mass = u_residual * z;
    var cum: f64 = 0.0;
    var last_pos: u32 = 0;
    for (full_target_probs, 0..) |p_x, x| {
        const q_x: f64 = if (slice.fullToSlice(@intCast(x))) |si| slice_draft_probs[si] else 0.0;
        const diff = p_x - q_x;
        if (diff > 0.0) {
            last_pos = @intCast(x);
            cum += diff;
            if (cum >= target_mass) {
                return .{ .accepted = false, .token = last_pos, .out_of_slice = !slice.contains(last_pos) };
            }
        }
    }
    return .{ .accepted = false, .token = last_pos, .out_of_slice = !slice.contains(last_pos) };
}

pub fn exactMarginalDistribution(
    full_target_probs: []const f64,
    slice: *const Slice,
    slice_draft_probs: []const f64,
    out_marginal: []f64,
) !void {
    if (full_target_probs.len != slice.full_vocab or slice_draft_probs.len != slice.len() or out_marginal.len != slice.full_vocab) {
        return error.InvalidHeadShape;
    }
    var alpha: f64 = 0.0;
    var z: f64 = 0.0;
    for (full_target_probs, 0..) |p_x, x| {
        const q_x: f64 = if (slice.fullToSlice(@intCast(x))) |si| slice_draft_probs[si] else 0.0;
        alpha += @min(p_x, q_x);
        if (p_x > q_x) z += p_x - q_x;
    }
    const reject_prob = @max(0.0, 1.0 - alpha);
    for (full_target_probs, out_marginal, 0..) |p_x, *out, x| {
        const q_x: f64 = if (slice.fullToSlice(@intCast(x))) |si| slice_draft_probs[si] else 0.0;
        const accept_term = @min(p_x, q_x);
        const residual_term = if (z > 0.0 and p_x > q_x) reject_prob * ((p_x - q_x) / z) else 0.0;
        out.* = accept_term + residual_term;
    }
}
