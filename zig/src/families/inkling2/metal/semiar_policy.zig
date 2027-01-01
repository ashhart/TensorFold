//! Semi-AR step policy: the passes a proposal may run, the reach each needs to continue, its calibrator and held rows.
const std = @import("std");
const abi = @import("semiar_abi.zig");
const c = @import("../semiar_config.zig");

/// The reach a pass needs to earn the next one: the trained policy's two thresholds.
pub const tau: f64 = 0.5;

/// Rows a proposal offers the verifier: the leading ones whose cumulative calibrated reach clears this floor.
pub const hold_floor: f64 = 0.13;

/// The nucleus cut of a sampled proposal's keyed draws; the verifier keeps the request's own rule.
pub const proposal_top_p: f32 = 0.90;

/// How many eight-row passes a proposal runs: by the drafter's training, the round's stream count and the depth asked.
pub const Policy = struct {
    blocks: usize = c.max_blocks,
    /// Streams that keep the whole budget; a round with more runs the first pass only.
    max_streams: usize = 4,
    crowded_blocks: usize = 1,
    tau1: f64 = tau,
    tau2: f64 = tau,

    /// The policy for a drafter: at most the block count it was trained for.
    pub fn forConfig(cfg: c.Config) Policy {
        return .{ .blocks = @intCast(cfg.blocks) };
    }

    /// The passes a stream may run in a round of `streams`: the crowded budget, or as many as its depth needs.
    pub fn effectiveBlocks(p: Policy, streams: usize, depth: u32) usize {
        if (streams == 0 or depth <= c.block_size - 1) return 1;
        const crowded = p.max_streams > 0 and streams > p.max_streams;
        const budget = if (crowded) @min(p.blocks, p.crowded_blocks) else p.blocks;
        const needed = (@as(usize, depth) + c.block_size) / c.block_size;
        return std.math.clamp(@min(budget, needed), 1, c.max_blocks);
    }

    /// The deepest proposal the policy drafts.
    pub fn depthCap(p: Policy) u32 {
        return @intCast(p.blocks * c.block_size - 1);
    }

    /// The depth a crowded round still drafts; 0 when crowding takes nothing away.
    pub fn crowdedDepth(p: Policy) u32 {
        if (p.blocks <= 1 or p.max_streams == 0 or p.crowded_blocks >= p.blocks) return 0;
        return @intCast(p.crowded_blocks * c.block_size - 1);
    }

    /// The depth one stream's proposal reaches: the policy's cap, or a row short of the target's verify window.
    pub fn reachableDepth(p: Policy, target_rows: usize) u32 {
        return @min(p.depthCap(), @as(u32, @intCast(target_rows - 1)));
    }

    /// The header a stream starts a pass with: its budget, thresholds and depth around the calibrator's table.
    pub fn header(
        p: Policy,
        streams: usize,
        depth: u32,
        pass: u32,
        sampled: bool,
        cal: *const Calibration,
    ) abi.CalibrationHeader {
        var h = cal.header(sampled);
        h.tau1 = @floatCast(p.tau1);
        h.tau2 = @floatCast(p.tau2);
        h.blocks = @intCast(p.effectiveBlocks(streams, depth));
        h.depth = depth;
        h.pass = pass;
        return h;
    }
};

/// Rows a proposal has drafted once `pass` is done.
pub fn draftedRows(pass: u32) usize {
    return (@as(usize, pass) + 1) * c.block_size - 1;
}

/// The landing calibrator: sixteen bins of own log-probability, each a Beta(2p, 2(1-p)) count of landings.
pub const Calibration = struct {
    /// The upper edges of the first fifteen bins, in own log-probability lost.
    pub const cuts = [_]f32{
        0.010, 0.030, 0.062, 0.105, 0.174, 0.274, 0.415, 0.598,
        0.850, 1.150, 1.500, 1.900, 2.400, 3.000, 4.000,
    };

    /// For greedy and for sampled rounds, per bin: the rows observed and those that landed.
    counts: [2][abi.calibration_bins][2]f64 = @splat(@splat(.{ 0, 0 })),

    /// The bin of an own log-probability, by the loss it carries; anything that is not a number lands in the last.
    pub fn bin(own: f64) usize {
        if (!std.math.isFinite(own)) return abi.calibration_bins - 1;
        const loss: f32 = @floatCast(@max(@as(f64, 0), -own));
        for (cuts, 0..) |cut, i| if (loss < cut) return i;
        return abi.calibration_bins - 1;
    }

    /// Counts one drafted row; a greedy round's landings inform the sampled table too.
    pub fn observe(cal: *Calibration, sampled: bool, own: f64, landed: bool) void {
        const b = bin(own);
        for (cal.counts[@intFromBool(sampled)..]) |*table| {
            table[b][0] += 1;
            if (landed) table[b][1] += 1;
        }
    }

    /// The chance a row with this own log-probability lands: its bin's landings over its rows, from the Beta prior.
    pub fn chance(cal: *const Calibration, sampled: bool, own: f64) f64 {
        const clamped = if (std.math.isFinite(own)) @min(own, 0) else -20.0;
        const count = cal.counts[@intFromBool(sampled)][bin(clamped)];
        return (count[1] + 2.0 * @exp(clamped)) / (count[0] + 2.0);
    }

    /// The shader's copy of one table, as the landing step reads it.
    pub fn header(cal: *const Calibration, sampled: bool) abi.CalibrationHeader {
        var h = abi.CalibrationHeader{};
        for (cal.counts[@intFromBool(sampled)], 0..) |count, b| {
            h.observed[b] = @floatCast(count[0]);
            h.landed[b] = @floatCast(count[1]);
        }
        return h;
    }
};

/// The product of the rows' chances, each at most 1: 0 once one is, and -1 when one is not a number.
pub fn reach(chances: []const f32) f64 {
    var product: f32 = 1.0;
    for (chances) |row| {
        if (!std.math.isFinite(row)) return -1.0;
        product *= std.math.clamp(row, 0, 1);
    }
    return product;
}

/// The same product with each row's chance replaced by the calibrator's estimate at its own log-probability.
pub fn calibratedReach(chances: []const f32, sampled: bool, cal: *const Calibration) f64 {
    var product: f32 = 1.0;
    for (chances) |row| {
        if (!std.math.isFinite(row)) return -1.0;
        const clamped = std.math.clamp(row, 0, 1);
        const own: f32 = if (clamped > 0) @log(clamped) else -20;
        const count = cal.counts[@intFromBool(sampled)][Calibration.bin(own)];
        const landed: f32 = @floatCast(count[1]);
        const observed: f32 = @floatCast(count[0]);
        product *= (landed + 2 * @exp(own)) / (observed + 2);
    }
    return product;
}

/// Whether a pass earns the next: the stream's budget holds one, and the reach so far clears this pass's threshold.
pub fn continues(p: Policy, pass: u32, streams: usize, depth: u32, gate: f64) bool {
    if (@as(usize, pass) + 2 > p.effectiveBlocks(streams, depth) or !(gate >= 0)) return false;
    const threshold: f32 = @floatCast(if (pass == 0) p.tau1 else p.tau2);
    return @as(f32, @floatCast(gate)) >= threshold;
}

/// Rows a proposal offers the verifier: the leading ones whose cumulative reach clears `floor`; every row at 0.
pub fn heldRows(reaches: []const f32, floor: f64) u32 {
    if (floor <= 0) return @intCast(reaches.len);
    var held: usize = 0;
    while (held < reaches.len and @as(f64, reaches[held]) >= floor) : (held += 1) {}
    return @intCast(held);
}
