//! Depth policy and shared draft prices supplied by a model.
pub const Constants = struct {
    fixed_draft_block: bool = false, // draft work is fixed across positive depths
    shared_step_ms: ?f64 = null, // a shared round's head step, when it differs from the lone price

    adaptive_depth: bool = false,
    entropy_depth: bool = false,
    depth_rate: f64 = 0.15, // weight of the newest round in a depth's acceptance
    learn_rows: bool = false, // shared_costs came from another machine: learn what a row costs here
    depth_probe_every: u64 = 8, // rounds between probes one depth deeper
    cost_rate: f64 = 0.2, // weight of the newest round in a depth's measured time
    plain_margin: f64 = 1.05, // a drafted depth must beat plain rounds' tokens a ms by this much
    depth_margin: f64 = 1.05, // another depth must beat the one a stream holds by this much: a round's estimate is noisy
    plain_wait_most: u64 = 128, // plain rounds between probes at most
    reprobe_after: u64 = 16, // zero-grant shared rounds before a stream's first re-probe (0: none; tests plant it)
    draft_slack: i64 = 2, // drafts a stream offers past what its last shared round granted it
    grant_slack: i64 = 1, // granted depths: drafts past a grant that verified every draft the stream held
    short_slack: i64 = 0, // granted depths: drafts past a grant that left some of them unverified
    keep_wait_most: u64 = 64, // plain rounds before a kept probe at most, divided by the round's streams
    lone_chances: bool = false, // Model.lone_chances: a lone stream drafts its deepest or none (lanes/block_gain.zig)
    gain_rate: f64 = 1.0 / 16.0, // weight of the newest block in what a lone stream's blocks gain
    keep_probes: bool = false, // granted depths under plain_guard: a due probe after a grant of none is not priced away
    copy_first: bool = false, // a copy ahead takes the next round whole: the head drafts none for it (else one)
    floor_rates: bool = false, // a head keeps its rates' depth with a floor or node chances (else it drafts the most)
    hold_costs: []const @import("hold_price.zig").HoldCost = &.{}, // a drafter's own hold pass by blocks and depth: granted holds must pay for it
    hold_row_ms: f64 = 0, // and what each context row its blocks read adds
    verify_row_ms: f64 = 0, // what each context row behind a verified row adds to a shared round
    absorb_ms: f64 = 0, // a lazy drafter's absorb pass: a round holding drafts pays it, a round of copies not
    lane_depth: i64 = 0, // Model.lane_depth: every drafting lane's head depth, lone or shared (0: priced)
};
