//! GLM's CUDA lane round-loop facts: copies, head chains and shared windows (cuda_lanes.zig's `Lanes.facts`).
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const copy_policy = @import("cuda_copy_policy.zig");
const fw = @import("cuda_forward.zig");
const dflash = @import("dflash.zig");
const max_rows = fw.window_rows;
const max_held = dflash.BLOCK - 1;
const shared_head_drafts = 3; // an MTP chain's most drafts in a shared round

/// The facts a lane host admits and prices a GLM engine by (cuda_lanes.zig's `Lanes.facts`).
pub fn of(self: anytype) lanes.Model {
    const block = self.x.e.drafter != null;
    const priced = block and self.x.e.m.priced_windows;
    const drafting = self.x.e.mtp;
    const costs = if (block and !priced) null else if (self.costs) |*c| c else null;
    const sharing = drafting and !self.alone;
    return .{
        .priced_windows = priced,
        .fixed_draft_block = priced,
        .plain_guard = priced,
        .lone_cost_tile = if (priced) 16 else 0,
        .allocate_shared_drafts = drafting and !block, // cut chances would price a block's stream at none
        .exact_width = if (drafting) max_rows else 1,
        .first_copy_rows = 4, // a first copy starts narrow; it grows as its tokens land
        .mtp = drafting,
        .speculate = drafting,
        .speculate_early = false,
        .drafts = if (block) max_held else engine.max_drafts,
        .draft_streams = block or sharing, // a shared round's heads or block pass draft in one batch
        .mtp_step_ms = if (costs) |c| c.step_ms else if (block) 1.6 / @as(f64, max_held) else 0, // a block's seven drafts share one pass
        .shared_step_ms = if (costs == null) null else 0,
        .draft_probabilities = block or self.mtp_confidence != null, // chances size each window (DFlash2's by the costs)
        .draft_confidence = if (block) null else self.mtp_confidence,
        .window_costs = if (costs) |c| &c.window else if (block) &copy_policy.window_costs else &.{},
        .shared_costs = if (block) &copy_policy.shared_costs else &.{}, // DFlash2's shared rounds keep main's prices
        .shared_heads = block, // the shared MTP head has no table: only lone rounds draft
        .window_costs_lone = costs != null, // timed windows are one stream's: shared rounds keep the rule they had
        .shared_drafts = if (block) 0 else shared_head_drafts,
        .floor_rates = !block, // a chain's step costs a forward: --mtp-confidence cuts the rates' depth, not max_drafts
        .hidden_rows = sharing,
        .batch_rows = if (sharing) engine.shared_rows else 0,
        .max_streams = if (sharing) engine.max_shared else 1,
    };
}
