//! Compact continuing proposals without changing their destination lanes.
const std = @import("std");
const abi = @import("semiar_abi.zig");
const buffers = @import("semiar_buffers.zig");
const encode = @import("semiar_encode.zig");
const c = @import("../semiar_config.zig");
const policy = @import("semiar_policy.zig");

pub const Error = error{SemiARTokenOutOfRange};

/// The verifier sees a prefix; the calibrator also sees the first unoffered row.
pub const Offered = struct {
    tokens: [abi.proposal_depth]u32 = @splat(0),
    own_logp: [abi.proposal_depth]f64 = @splat(-20.0),
    reach: [abi.proposal_depth]f64 = @splat(0.0),
    /// Rows the proposal drafted, and the leading ones whose cumulative reach clears the hold floor.
    drafted: u32 = 0,
    held: u32 = 0,

    /// Reads the walk `depth` deep: what each pass chose for every drafted row, and how likely each was to land.
    pub fn read(walk: []const u32, reach: []const f32, held_by_pass: u32, depth: u32, floor: f64) Error!Offered {
        const count: u32 = @min(held_by_pass, depth);
        var out: Offered = .{};
        for (0..count) |i| {
            const token = walk[1 + i];
            if (token >= c.valid_vocab) return error.SemiARTokenOutOfRange;
            out.tokens[i] = token;
            const raw: f32 = @bitCast(walk[abi.proposal_rows + 1 + i]);
            const clamped: f64 = if (std.math.isFinite(raw) and raw > 0) @min(@as(f64, raw), 1.0) else 0.0;
            out.own_logp[i] = if (clamped > 0) @log(@as(f32, @floatCast(clamped))) else -20.0;
            out.reach[i] = reach[i];
        }
        out.drafted = count;
        out.held = policy.heldRows(reach[0..count], floor);
        return out;
    }
};

pub fn propose(ctx: *const encode.Context, s: *const buffers.Scratch, group: []encode.Proposal) !void {
    var live = group;
    var pass: u32 = 0;
    while (live.len > 0) : (pass += 1) {
        _ = try encode.runPass(ctx, s, live, pass);
        var next: usize = 0;
        for (live) |prop| {
            const lane = prop.lane;
            const hdr = lane.header();
            if (hdr.continues != 0 and pass + 1 < ctx.policy.effectiveBlocks(group.len, prop.depth)) {
                live[next] = prop;
                next += 1;
                continue;
            }
            const offered = try Offered.read(lane.walk(), lane.chances(), hdr.held, prop.depth, policy.hold_floor);
            lane.tokens = offered.tokens;
            lane.own_logp = offered.own_logp;
            lane.cal_reach = offered.reach;
            lane.drafted = offered.drafted;
            lane.held = offered.held;
        }
        live = live[0..next];
    }
}

test "Semi-AR round: a proposal offers the rows its walk drafted, down to the hold floor" {
    const t = std.testing;
    var walk: [abi.walk_words]u32 = @splat(0);
    var reach: [abi.proposal_rows]f32 = @splat(0);
    for (0..7) |i| {
        walk[1 + i] = @intCast(100 + i);
        walk[abi.proposal_rows + 1 + i] = @bitCast(@as(f32, 0.5));
        reach[i] = @floatCast(0.9 - 0.2 * @as(f32, @floatFromInt(i)));
    }
    const offered = try Offered.read(&walk, &reach, 7, 15, policy.hold_floor);
    try t.expectEqual(@as(u32, 7), offered.drafted);
    try t.expectEqual(@as(u32, 4), offered.held);
    try t.expectEqual(@as(u32, 103), offered.tokens[3]);
    try t.expectEqual(@as(f64, @log(@as(f32, 0.5))), offered.own_logp[2]);
    const every = try Offered.read(&walk, &reach, 7, 15, 0);
    try t.expectEqual(@as(u32, 7), every.held);
    const short = try Offered.read(&walk, &reach, 7, 2, policy.hold_floor);
    try t.expectEqual(@as(u32, 2), short.drafted);
    walk[3] = c.valid_vocab;
    try t.expectError(error.SemiARTokenOutOfRange, Offered.read(&walk, &reach, 7, 15, policy.hold_floor));
    walk[3] = 0;
    walk[abi.proposal_rows + 2] = @bitCast(std.math.nan(f32));
    walk[abi.proposal_rows + 3] = 0;
    const raw = try Offered.read(&walk, &reach, 7, 15, 0);
    try t.expectEqual(-20.0, raw.own_logp[1]);
    try t.expectEqual(-20.0, raw.own_logp[2]);
    try t.expectEqual(@as(f64, reach[0]), raw.reach[0]);
}
