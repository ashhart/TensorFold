//! SiOQ v0.9.8 Metal verify cost tables and scheduler model facts helpers.
const lanes = @import("lanes");

pub const nano_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 11.00 },
    .{ .width = 2, .ms = 12.75 },
    .{ .width = 3, .ms = 14.40 },
    .{ .width = 4, .ms = 16.00 },
    .{ .width = 5, .ms = 17.85 },
    .{ .width = 6, .ms = 19.70 },
    .{ .width = 8, .ms = 23.80 },
    .{ .width = 12, .ms = 33.50 },
    .{ .width = 16, .ms = 42.50 },
};

pub const verify_ms_table = [17]f32{
    11.00, 11.00, 12.75, 14.40, 16.00, 17.85, 19.70, 21.75, 23.80,
    26.20, 28.60, 31.05, 33.50, 35.75, 38.00, 40.25, 42.50,
};

pub const ShortlistChoice = struct {
    use: bool,
    vocab: u32,
};

pub fn resolveDflash2Shortlist(use_shortlist: bool, shortlist_vocab: u32, vocab: u32, draft_head_n: u32, is_sioq_head: bool) ShortlistChoice {
    const short_v: u32 = @min(shortlist_vocab, draft_head_n);
    const use_short = if (is_sioq_head)
        (use_shortlist and short_v > 0 and short_v < vocab)
    else
        (use_shortlist and draft_head_n < vocab);
    return .{ .use = use_short, .vocab = if (use_short) short_v else vocab };
}

pub fn modelFactsFull(
    window: u32,
    batch_rows: u32,
    hidden: u32,
    streams: u32,
    use_mtp: bool,
    is_sioq: bool,
    sioq_tree_mtp: bool,
    flash_window_costs: []const lanes.config.Cost,
    flash_lane_costs: []const lanes.config.Cost,
    mtp_window_costs: []const lanes.config.Cost,
    mtp_lane_costs: []const lanes.config.Cost,
    mtp_prior: []const f64,
) lanes.Model {
    const is_large = (hidden >= 4096);
    if (use_mtp) {
        return .{
            .exact_width = window,
            .hidden_rows = true,
            .batch_rows = batch_rows,
            .max_streams = streams,
            .streams_exact = true,
            .copy_drafts = true,
            .root_copies = true,
            .context_copies = true,
            .copy_match = 6,
            .mtp = true,
            .speculate = true,
            .speculate_early = false,
            .plain_guard = is_sioq,
            .head_trees = false,
            .shared_trees = false,
            .drafts = if (is_sioq and !sioq_tree_mtp) 3 else 15,
            .mtp_step_ms = if (is_large) 1.05 else if (is_sioq) 0.85 else 0.58,
            .window_costs = if (is_large) flash_window_costs else if (is_sioq) &nano_window_costs else mtp_window_costs,
            .lane_costs = if (is_large) flash_lane_costs else if (is_sioq) &nano_window_costs else mtp_lane_costs,
            .draft_prior = mtp_prior,
        };
    }
    return .{
        .exact_width = window,
        .hidden_rows = true,
        .batch_rows = batch_rows,
        .max_streams = streams,
        .streams_exact = true,
        .shared_trees = false,
        .copy_drafts = true,
        .root_copies = true,
    };
}
