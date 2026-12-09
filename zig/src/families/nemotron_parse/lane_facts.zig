//! Parse's lane facts: the one-step head has no shared-round table, so only lone rounds draft.
const lanes = @import("lanes");

/// Rows a window holds at most: the pending token and one draft.
pub const max_window = 32;

/// Pure facts the lane core can check without a HIP device.
pub fn factsFor(drafting: bool, streams: usize) lanes.Model {
    return .{
        .exact_width = max_window,
        .mtp = drafting,
        .speculate = drafting,
        .speculate_early = false,
        .drafts = 1,
        .hidden_rows = true,
        .batch_rows = @intCast(streams * max_window),
        .max_streams = @intCast(streams),
        .draft_streams = drafting,
        .shared_heads = false,
    };
}
