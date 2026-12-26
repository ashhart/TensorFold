//! `tensorfold verify` coverage gates: equal replies certify a mode only on evidence it ran, else UNPROVEN.

const std = @import("std");
const seal = @import("verify_seal.zig");
const Allocator = std.mem.Allocator;

fn printable(text: []const u8) []const u8 {
    if (text.len > 32) return "(unprintable)";
    for (text) |ch| if (ch < 0x20 or ch >= 0x7f) return "(unprintable)";
    return text;
}

/// A fixed-budget `ignore_eos` reply must spend its whole budget and finish on `length`; a shorter one fails.
pub fn requireBudget(a: Allocator, r: seal.Reply, max_tokens: u32, lane: ?u32) Allocator.Error!?seal.Diff {
    const finish = r.finish_reason orelse "(none)";
    if (r.completion_tokens == max_tokens and std.mem.eql(u8, finish, "length")) return null;
    const detail = "ignore_eos reply ran {d} of {d} tokens and finished on {s}, not length";
    return .{
        .kind = .incomplete_reply,
        .lane_index = lane,
        .expected_len = max_tokens,
        .actual_len = @intCast(@min(r.completion_tokens, std.math.maxInt(u32))),
        .detail = try std.fmt.allocPrint(a, detail, .{ r.completion_tokens, max_tokens, printable(finish) }),
    };
}

/// Resumption is shown only when the fresh run read no cached prompt token and the resumed run read some.
pub fn cacheGap(a: Allocator, fresh: seal.Reply, resumed: seal.Reply) Allocator.Error!?[]const u8 {
    const cold = fresh.cached_tokens orelse return "the fresh run reports no cached_tokens, so a cold prefill is unproven";
    if (cold > 0) {
        const why = "the fresh run read {d} cached prompt tokens, so a cold prefill is unproven";
        return try std.fmt.allocPrint(a, why, .{cold});
    }
    const warm = resumed.cached_tokens orelse return "the resumed run reports no cached_tokens, so a resume is unproven";
    if (warm == 0) return "the resumed run read 0 cached prompt tokens, so a resume is unproven";
    return null;
}

/// Rejected drafts alone test rollback, not a committed speculative token: acceptance needs one accepted draft.
pub fn draftGap(a: Allocator, drafted: seal.Reply) Allocator.Error!?[]const u8 {
    const n = drafted.accepted_tokens orelse return "no speculative.accepted telemetry, so draft acceptance is unproven";
    if (n > 0) return null;
    const why = "0 of {d} drafted tokens accepted: rejection-only coverage, so draft acceptance is unproven";
    return try std.fmt.allocPrint(a, why, .{drafted.drafted_tokens orelse 0});
}

/// Logprob entries known only by display text (no bytes, no token ID) cannot be told apart by their identity.
pub fn logprobGap(a: Allocator, replies: []const seal.Reply) Allocator.Error!?[]const u8 {
    var n: u64 = 0;
    for (replies) |r| n +|= r.logprob_unverified;
    if (n == 0) return null;
    const why = "{d} logprob entries carry neither bytes nor token_id, so their identity is unverified";
    return try std.fmt.allocPrint(a, why, .{n});
}

pub const Overlap = struct { ns: ?u64 = null, gap: ?[]const u8 = null };

/// Decodes lie inside their own exchanges, so decode times summing past their span overlap by the excess.
pub fn overlap(batch: []const seal.Reply) Overlap {
    const no_decode: Overlap = .{ .gap = "a lane reports no decode seconds, so shared decode is unproven" };
    const no_window: Overlap = .{ .gap = "a lane has no exchange timestamps, so shared decode is unproven" };
    var lo: u64 = std.math.maxInt(u64);
    var hi: u64 = 0;
    var sum: u64 = 0;
    for (batch) |r| {
        const d = r.decode_ns orelse return no_decode;
        const s = r.sent_ns orelse return no_window;
        const e = r.received_ns orelse return no_window;
        if (e < s or d > e - s) return .{ .gap = "a lane's decode outlasts its own exchange, so its timing is rejected" };
        lo = @min(lo, s);
        hi = @max(hi, e);
        sum +|= d;
    }
    var best: u64 = if (batch.len > 0 and sum > hi - lo) sum - (hi - lo) else 0;
    for (batch, 0..) |x, i| for (batch[i + 1 ..]) |y| {
        const span = @max(x.received_ns.?, y.received_ns.?) - @min(x.sent_ns.?, y.sent_ns.?);
        const both = x.decode_ns.? +| y.decode_ns.?;
        if (both > span) best = @max(best, both - span);
    };
    if (best == 0) return .{ .gap = "lane decode times fit end to end (a serial server), so shared decode is unproven" };
    return .{ .ns = best };
}

/// The named gaps joined in order, or null when there are none.
pub fn joinGaps(a: Allocator, gaps: []const ?[]const u8) Allocator.Error!?[]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (gaps) |g| if (g) |text| {
        if (out.items.len > 0) try out.appendSlice(a, "; ");
        try out.appendSlice(a, text);
    };
    return if (out.items.len > 0) out.items else null;
}
