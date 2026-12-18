//! Partial-edit and Esc-cancel prefix checkpoint planner with exact KV, recurrent, and UTF-8 alignment.

const std = @import("std");

pub const Hash = [32]u8;

/// A persisted KV checkpoint candidate bound to an exact weight revision, layout, and reasoning state.
pub const SavedCheckpoint = struct {
    token_pos: u32,
    checkpoint_slot: u64,
    model_rev_hash: Hash,
    kv_layout_tag: u64,
    reasoning_tag: u64 = 0,
};

/// A reasoning_content span anchored to token offsets for detecting dropped or edited thinking blocks.
pub const ReasoningSpan = struct {
    start_pos: u32,
    end_pos: u32,
    content_hash: u64,

    pub fn eql(a: ReasoningSpan, b: ReasoningSpan) bool {
        return a.start_pos == b.start_pos and a.end_pos == b.end_pos and a.content_hash == b.content_hash;
    }
};

pub const FallbackReason = enum {
    none,
    empty_sequence,
    diverged_at_zero,
    no_matching_checkpoint,
    reasoning_mismatch,
};

pub const PlanRequest = struct {
    previous_tokens: []const u32,
    new_tokens: []const u32,
    saved_checkpoints: []const SavedCheckpoint,
    recurrent_checkpoint_positions: []const u32 = &.{},
    utf8_boundaries: []const u32 = &.{},
    model_rev_hash: Hash,
    kv_layout_tag: u64,
    reasoning_tag: u64 = 0,
    previous_reasoning_spans: []const ReasoningSpan = &.{},
    new_reasoning_spans: []const ReasoningSpan = &.{},
    dropped_reasoning_pos: ?u32 = null,
    require_recurrent_checkpoint: bool = true,
    require_utf8_boundary: bool = true,
    keep_final_token_for_logits: bool = false,
};

pub const ResumePlan = struct {
    reuse_tokens: u32,
    recompute_tokens: u32,
    checkpoint_slot: ?u64,
    invalidated_tail: u32,
    first_diverged_token: u32,
    fallback_reason: FallbackReason,
};

pub const Error = error{
    SequenceTooLong,
    InvalidReasoningSpan,
    OutOfMemory,
};

fn validateSpans(spans: []const ReasoningSpan) Error!void {
    for (spans, 0..) |span, idx| {
        if (span.start_pos > span.end_pos) return error.InvalidReasoningSpan;
        if (idx > 0 and span.start_pos < spans[idx - 1].start_pos) return error.InvalidReasoningSpan;
    }
}

fn reasoningDivergenceLimit(prev: []const ReasoningSpan, next: []const ReasoningSpan) ?u32 {
    const shared = @min(prev.len, next.len);
    for (0..shared) |idx| {
        if (!ReasoningSpan.eql(prev[idx], next[idx])) {
            return @min(prev[idx].start_pos, next[idx].start_pos);
        }
    }
    if (prev.len > shared) return prev[shared].start_pos;
    if (next.len > shared) return next[shared].start_pos;
    return null;
}

fn firstDivergedToken(prev: []const u32, next: []const u32) u32 {
    const shared = @min(prev.len, next.len);
    var idx: usize = 0;
    while (idx < shared) : (idx += 1) {
        if (prev[idx] != next[idx]) break;
    }
    return @intCast(idx);
}

fn buildPositionSet(
    gpa: std.mem.Allocator,
    positions: []const u32,
    max_pos: u32,
) std.mem.Allocator.Error!std.AutoHashMapUnmanaged(u32, void) {
    var set: std.AutoHashMapUnmanaged(u32, void) = .empty;
    errdefer set.deinit(gpa);
    for (positions) |pos| {
        if (pos > 0 and pos <= max_pos) {
            try set.put(gpa, pos, {});
        }
    }
    return set;
}

/// Plans the longest bit-exact reusable prefix landing on valid KV, recurrent, and UTF-8 checkpoints.
pub fn planResume(gpa: std.mem.Allocator, req: PlanRequest) Error!ResumePlan {
    if (req.previous_tokens.len > std.math.maxInt(u32) or req.new_tokens.len > std.math.maxInt(u32)) {
        return error.SequenceTooLong;
    }
    try validateSpans(req.previous_reasoning_spans);
    try validateSpans(req.new_reasoning_spans);

    const prev_len: u32 = @intCast(req.previous_tokens.len);
    const new_len: u32 = @intCast(req.new_tokens.len);
    if (prev_len == 0 or new_len == 0) {
        return .{
            .reuse_tokens = 0,
            .recompute_tokens = new_len,
            .checkpoint_slot = null,
            .invalidated_tail = prev_len,
            .first_diverged_token = 0,
            .fallback_reason = .empty_sequence,
        };
    }

    const first_diverged = firstDivergedToken(req.previous_tokens, req.new_tokens);
    var max_allowed = first_diverged;
    var reasoning_limited = false;

    if (req.dropped_reasoning_pos) |drop_pos| {
        if (drop_pos < max_allowed) {
            max_allowed = drop_pos;
            reasoning_limited = true;
        }
    }
    if (reasoningDivergenceLimit(req.previous_reasoning_spans, req.new_reasoning_spans)) |span_limit| {
        if (span_limit < max_allowed) {
            max_allowed = span_limit;
            reasoning_limited = true;
        }
    }
    if (req.keep_final_token_for_logits and max_allowed == new_len) {
        max_allowed = new_len -| 1;
    }

    if (max_allowed == 0) {
        const reason: FallbackReason = if (first_diverged == 0)
            .diverged_at_zero
        else if (reasoning_limited)
            .reasoning_mismatch
        else
            .no_matching_checkpoint;
        return .{
            .reuse_tokens = 0,
            .recompute_tokens = new_len,
            .checkpoint_slot = null,
            .invalidated_tail = prev_len,
            .first_diverged_token = first_diverged,
            .fallback_reason = reason,
        };
    }

    const enforce_recurrent = req.require_recurrent_checkpoint or req.recurrent_checkpoint_positions.len > 0;
    const enforce_utf8 = req.require_utf8_boundary or req.utf8_boundaries.len > 0;
    if (req.saved_checkpoints.len == 0 or
        (enforce_recurrent and req.recurrent_checkpoint_positions.len == 0) or
        (enforce_utf8 and req.utf8_boundaries.len == 0))
    {
        return .{
            .reuse_tokens = 0,
            .recompute_tokens = new_len,
            .checkpoint_slot = null,
            .invalidated_tail = prev_len,
            .first_diverged_token = first_diverged,
            .fallback_reason = if (reasoning_limited) .reasoning_mismatch else .no_matching_checkpoint,
        };
    }

    var recurrent_set = if (enforce_recurrent)
        try buildPositionSet(gpa, req.recurrent_checkpoint_positions, max_allowed)
    else
        std.AutoHashMapUnmanaged(u32, void).empty;
    defer recurrent_set.deinit(gpa);

    var utf8_set = if (enforce_utf8)
        try buildPositionSet(gpa, req.utf8_boundaries, max_allowed)
    else
        std.AutoHashMapUnmanaged(u32, void).empty;
    defer utf8_set.deinit(gpa);

    var best_pos: u32 = 0;
    var best_slot: u64 = 0;
    var found = false;

    for (req.saved_checkpoints) |cp| {
        if (cp.token_pos == 0 or cp.token_pos > max_allowed) continue;
        if (cp.kv_layout_tag != req.kv_layout_tag) continue;
        if (cp.reasoning_tag != req.reasoning_tag) continue;
        if (!std.mem.eql(u8, &cp.model_rev_hash, &req.model_rev_hash)) continue;
        if (enforce_recurrent and !recurrent_set.contains(cp.token_pos)) continue;
        if (enforce_utf8 and !utf8_set.contains(cp.token_pos)) continue;
        if (!found or cp.token_pos > best_pos or (cp.token_pos == best_pos and cp.checkpoint_slot > best_slot)) {
            best_pos = cp.token_pos;
            best_slot = cp.checkpoint_slot;
            found = true;
        }
    }

    if (!found) {
        return .{
            .reuse_tokens = 0,
            .recompute_tokens = new_len,
            .checkpoint_slot = null,
            .invalidated_tail = prev_len,
            .first_diverged_token = first_diverged,
            .fallback_reason = if (reasoning_limited) .reasoning_mismatch else .no_matching_checkpoint,
        };
    }

    return .{
        .reuse_tokens = best_pos,
        .recompute_tokens = new_len - best_pos,
        .checkpoint_slot = best_slot,
        .invalidated_tail = prev_len - best_pos,
        .first_diverged_token = first_diverged,
        .fallback_reason = .none,
    };
}
