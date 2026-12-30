//! Semi-AR block-causal DFlash2 Metal kernels: the argument structs every launch binds, at their checked layout.
const std = @import("std");
const c = @import("../semiar_config.zig");

/// Rows one proposal spans at most: the pending row with its seven masks, then two blocks of eight more.
pub const proposal_rows: usize = c.max_blocks * c.block_size;

/// Rows a full proposal drafts after the pending one.
pub const proposal_depth: usize = proposal_rows - 1;

/// u32 words of one stream's walk: the row tokens, their chances, then every drafted row's candidate ids and law.
pub const walk_words: usize = 2 * proposal_rows + proposal_depth * 2 * c.top_k;
pub const walk_bytes: usize = walk_words * 4;

/// Bins the landing calibrator counts in, as the shader and the host header share them.
pub const calibration_bins: usize = 16;

/// A sampled proposal's key: the stream's seed, 1 / T and position, and the nucleus cut of its keyed draws.
pub const DraftKey = extern struct {
    seed: u64 align(16) = 0,
    /// The stream rule's 1 / T; 0 drafts greedily.
    inv_t: f32 = 0,
    /// The pending row's position; each drafted row draws one row further.
    pos: u32 = 0,
    /// Whether the walk also records the law it drew from, for the verifier; 0 records none.
    law: u32 = 0,
    /// The smallest nucleus holding this share of the candidates' mass; 0 keeps every candidate.
    top_p: f32 = 0,
    pad: [2]u32 = @splat(0),
};

/// One stream's landing step, which the selector reads for its thresholds and writes its verdict into.
pub const CalibrationHeader = extern struct {
    /// Per bin of own log-probability: the landings observed, and of those the rows that landed.
    observed: [calibration_bins]f32 align(16) = @splat(0),
    landed: [calibration_bins]f32 = @splat(0),
    /// The reach the first and the second continuation need to earn the next pass.
    tau1: f32 = 0,
    tau2: f32 = 0,
    /// The passes this proposal may run, and the depth it was asked for.
    blocks: u32 = 0,
    depth: u32 = 0,
    /// The pass that wrote this header; `continues` is nonzero when that pass earned the next one.
    pass: u32 = 0,
    continues: u32 = 0,
    /// The cumulative reach of the rows drafted so far, and how many rows the pass holds.
    reach: f32 = 1.0,
    held: u32 = 0,
};

/// The arguments the token injector, the conv carry, the norm slice, the selector and the landing step share.
pub const Args = extern struct {
    hidden: u32 align(16) = c.hidden,
    groups: u32 = c.hidden / c.conv_group_size,
    /// The pair of dynamic conv kernels; a fused selector's landing step gates on the calibrated reach when 1.
    which: u32 = 0,
    /// The proposal pass: 0 drafts after the pending row, 1 and 2 after the block drafted so far.
    pass_idx: u32 = 0,
    /// In bf16 words: the stride between two streams' states, or between the rows the norm slice extracts.
    src_stride: u32 = 0,
    src_off: u32 = 0,
    dst_rows: u32 = c.block_size,
    /// Whether the token injector lets slot zero's token embedding through untouched.
    skip_slot0: u32 = 0,
    /// The conv-carry slot a pass reads or writes: its layer, and which of its four conv states.
    layer: u32 = 0,
    side: u32 = 0,
    /// The ping-pong carry buffers a pass reads at its first row and writes at row seven; -1 for neither.
    in_buf: i32 = -1,
    out_buf: i32 = -1,
    /// Rows of one stream's walk, through which the selector addresses its tokens and chances.
    walk_stride: u32 = proposal_rows,
    /// The conv adds into place, the selector draws with the stream's key, the landing step gates on calibration.
    add: u32 = 0,
    eps: f32 = @floatCast(c.eps),
    cap: f32 = @floatCast(c.softcap),
    layers_n: u32 = c.layers_n,
    /// Whether the first pass's first draft takes its candidates' raw scores, without the selector's correction.
    bypass_slot0_selector: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(DraftKey) == 32 and @alignOf(DraftKey) == 16);
    std.debug.assert(@offsetOf(DraftKey, "top_p") == 20);
    std.debug.assert(@sizeOf(Args) == 80 and @alignOf(Args) == 16);
    std.debug.assert(@offsetOf(Args, "layers_n") == 64 and @offsetOf(Args, "bypass_slot0_selector") == 68);
    std.debug.assert(@sizeOf(CalibrationHeader) == 160 and @alignOf(CalibrationHeader) == 16);
    std.debug.assert(@offsetOf(CalibrationHeader, "landed") == 64);
    std.debug.assert(@offsetOf(CalibrationHeader, "tau1") == 128);
    std.debug.assert(@offsetOf(CalibrationHeader, "continues") == 148);
}

/// The conv carry of one layer and conv state: a second pass saves its last row, a third reads it.
pub fn carryArgs(layer: u32, side: u32, pass: u32, blocks: usize, state_words: u32) Args {
    return .{
        .which = side % 2,
        .add = side % 2,
        .src_stride = state_words,
        .layer = layer,
        .side = side,
        .in_buf = if (pass == 2) 0 else -1,
        .out_buf = if (pass == 1 and blocks >= c.max_blocks) 0 else -1,
    };
}

/// The selector's arguments for one pass: whether it draws with the stream's key, and the slot-zero bypass.
pub fn selectorArgs(pass: u32, keyed: bool, bypass_slot0: bool) Args {
    return .{ .pass_idx = pass, .add = @intFromBool(keyed), .bypass_slot0_selector = @intFromBool(bypass_slot0) };
}
