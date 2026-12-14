//! What a GLM Metal reply reports: its reason and result, the outputs it calls, and a sampled stream's keyed draft.
const st = @import("state.zig");
const fwd = @import("forward.zig");
const lanes = @import("lanes");

pub const Reason = enum { stop, length, cancelled };

pub const Result = struct {
    reason: Reason,
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    min_rows: u32 = 0,
    prompt_seconds: f64 = 0,
    decode_seconds: f64 = 0,
    generated: u64 = 0,
    gpu_seconds: f64 = 0, // the rounds' GPU time (each command buffer's start to end)
    encode_seconds: f64 = 0, // the host's time from a round's first encode to its commit
    gap_seconds: f64 = 0, // the GPU idle between consecutive rounds
    copy_rounds: u64 = 0, // rounds whose drafts were copied from earlier in the history, and their drafts kept
    copy_accepted: u64 = 0,
    // GLM_RANKS=1: rounds by drafts kept m: [m][0] all kept, else the target's rank among the head's choices at a miss
    draft_ranks: [st.max_rows][4]u32 = @splat(@splat(0)),
};

/// What a reply reports while it runs (called on the engine's thread).
pub const Out = struct {
    ctx: *anyopaque,
    prefilled: *const fn (ctx: *anyopaque) void,
    /// Tokens committed, in order; true ends the reply as a stop (a stop string matched).
    tokens: *const fn (ctx: *anyopaque, toks: []const u32) bool,
    cancelled: *const fn (ctx: *anyopaque) bool,
};

/// The outputs of a reply nobody reads (a warm-up, rank 1's half of rank 0's).
pub const Quiet = struct {
    pub fn prefilled(_: *anyopaque) void {}
    pub fn tokens(_: *anyopaque, _: []const u32) bool {
        return false;
    }
    pub fn cancelled(_: *anyopaque) bool {
        return false;
    }
};
pub fn keyedDraft(s: lanes.Sampling, position: u32, vocab: u32) fwd.Draws {
    var d: fwd.Draws = .{ .n = 1 };
    d.rules[0] = @import("draw_rule.zig").draftRule(s, position, vocab);
    return d;
}
