//! Offline round evidence only; no serving reader, policy activation or fitted timing.
const std = @import("std");
const Geometry = @import("shared_mtp_policy.zig").Geometry;
pub const Key = struct { slot: u8, generation: u64 };
pub const Stamp = struct { round: u64, key: Key };
pub const Counts = struct {
    head: u8 = 0,
    copy: u8 = 0,
    forced: u8 = 0,
    fn total(c: Counts) u16 {
        return @as(u16, c.head) + c.copy + c.forced;
    }
};
pub const Lane = struct {
    stamp: Stamp,
    context: u32,
    sampled: bool = false,
    head_enabled: bool = false,
    offered: Counts = .{},
    accepted: Counts = .{},
    head_origin: ?Stamp = null,
    next_head: u8 = 0, // produced after this verify, never this round's accepted proposals
};
/// Load-time prices are evidence, not measured phase times; null forward entries remain unknown.
pub const Baseline = struct {
    forward_ms: [129]?f64 = @splat(null),
    mtp_step_ms: f64,
    shared_step_ms: f64,
    draft_step_ms: f64,
    fn valid(b: Baseline) bool {
        for ([_]f64{ b.mtp_step_ms, b.shared_step_ms, b.draft_step_ms }) |v| if (!finite(v)) return false;
        var points: usize = 0;
        for (b.forward_ms, 0..) |value, rows| if (value) |v| {
            if (rows == 0 or !finite(v)) return false;
            points += 1;
        };
        return points > 0;
    }
};
pub const Timing = struct {
    round: u64,
    absorb_ns: u64 = 0,
    draft_ns: u64 = 0,
    verify_ns: u64,
    wall_ns: u64, // independent start-to-finish clock, not adjusted overhead or a sum of phases
    transfer_calls: u64 = 0,
    transfer_bytes: u64 = 0,
};
pub const Record = struct {
    schema: u32 = 1,
    identity: [32]u8, // caller-bound model, head, operators, device, binary and workload identity
    geometry: Geometry,
    baseline: Baseline,
    round: u64,
    lanes: []const Lane,
    timing: Timing,
};
/// Freeze selected facts independently of the mutable record lanes.
pub const SelectedLane = struct { key: Key, context: u32, sampled: bool = false, head_enabled: bool = false };
pub const Frame = struct { round: u64, geometry: Geometry, slots: []const SelectedLane };
pub const Totals = struct {
    rounds: u64 = 0,
    lane_rounds: u64 = 0,
    head_lane_rounds: u64 = 0,
    head_offered: u64 = 0,
    head_accepted: u64 = 0,
    head_produced: u64 = 0,
    head_discarded: u64 = 0,
    pending_head: u64 = 0,
    copy_offered: u64 = 0,
    copy_accepted: u64 = 0,
    forced_offered: u64 = 0,
    forced_accepted: u64 = 0,
    rows: u64 = 0,
    committed: u64 = 0,
    absorb_ns: u64 = 0,
    draft_ns: u64 = 0,
    verify_ns: u64 = 0,
    wall_ns: u64 = 0,
    transfer_calls: u64 = 0,
    transfer_bytes: u64 = 0,
    /// Ratios of sums include plain/zero-acceptance rounds and the last round's unused draft cost.
    pub fn committedPerSecond(t: Totals) ?f64 {
        if (t.wall_ns == 0) return null;
        return @as(f64, @floatFromInt(t.committed)) * 1e9 / @as(f64, @floatFromInt(t.wall_ns));
    }
    pub fn headAcceptedPerRound(t: Totals) ?f64 {
        if (t.rounds == 0) return null;
        return @as(f64, @floatFromInt(t.head_accepted)) / @as(f64, @floatFromInt(t.rounds));
    }
};
const Pending = struct { stamp: Stamp, count: u8 };
pub const Reducer = struct {
    identity: [32]u8,
    baseline: Baseline,
    totals: Totals = .{},
    pending: [128]?Pending = @splat(null),
    pub fn init(identity: [32]u8, baseline: Baseline) !Reducer {
        if (!baseline.valid()) return error.InvalidBaseline;
        return .{ .identity = identity, .baseline = baseline };
    }
    /// Validate and commit atomically; no invalid peer or counter overflow may leave a partial round.
    pub fn add(r: *Reducer, frame: Frame, record: Record) !void {
        const g = frame.geometry;
        if (g.runnable == 0 or g.runnable > 128 or g.selected == 0 or g.selected > g.runnable or
            g.heads > g.selected or g.context_min > g.context_max) return error.InvalidCell;
        if (record.schema != 1 or !std.meta.eql(record.identity, r.identity) or
            !std.meta.eql(record.geometry, g) or !std.meta.eql(record.baseline, r.baseline)) return error.CellMismatch;
        if (record.round != r.totals.rounds or frame.round != record.round or
            record.timing.round != record.round) return error.RoundMismatch;
        if (record.lanes.len != g.selected or frame.slots.len != record.lanes.len) return error.MissingLane;
        if (record.timing.verify_ns == 0 or record.timing.wall_ns == 0) return error.MissingTiming;
        var next = r.*;
        var seen: [128]bool = @splat(false);
        var heads: u16 = 0;
        var lo: u32 = std.math.maxInt(u32);
        var hi: u32 = 0;
        var sampled = false;
        var rows: u16 = 0;
        for (record.lanes, frame.slots) |lane, selected| {
            const key = selected.key;
            if (key.slot >= 128 or !std.meta.eql(lane.stamp.key, key)) return error.SlotMismatch;
            if (seen[key.slot]) return error.DuplicateSlot;
            seen[key.slot] = true;
            if (lane.stamp.round != record.round) return error.RoundMismatch;
            if (lane.context != selected.context or lane.sampled != selected.sampled or
                lane.head_enabled != selected.head_enabled) return error.GeometryMismatch;
            if (lane.offered.total() > 15 or lane.accepted.head > lane.offered.head or
                lane.accepted.copy > lane.offered.copy or lane.accepted.forced > lane.offered.forced or
                lane.next_head > 15) return error.InvalidCounts;
            if (!lane.head_enabled and (lane.next_head > 0 or lane.offered.head > 0)) return error.DisabledHead;
            const prior = r.pending[key.slot];
            if (lane.offered.head > 0) {
                const origin = lane.head_origin orelse return error.HeadOrigin;
                const held = prior orelse return error.HeadOrigin;
                if (!std.meta.eql(origin, held.stamp) or !std.meta.eql(origin.key, key) or
                    lane.offered.head > held.count) return error.HeadOrigin;
            } else if (lane.head_origin != null) return error.HeadOrigin;
            if (prior) |p| try plus(&next.totals.head_discarded, p.count - lane.offered.head);
            next.pending[key.slot] = if (lane.next_head == 0) null else .{ .stamp = lane.stamp, .count = lane.next_head };
            heads += @intFromBool(lane.head_enabled);
            lo = @min(lo, lane.context);
            hi = @max(hi, lane.context);
            sampled = sampled or lane.sampled;
            rows += 1 + lane.offered.total();
            try plus(&next.totals.lane_rounds, 1);
            try plus(&next.totals.head_lane_rounds, @intFromBool(lane.head_enabled));
            try plus(&next.totals.head_offered, lane.offered.head);
            try plus(&next.totals.head_accepted, lane.accepted.head);
            try plus(&next.totals.head_produced, lane.next_head);
            try plus(&next.totals.copy_offered, lane.offered.copy);
            try plus(&next.totals.copy_accepted, lane.accepted.copy);
            try plus(&next.totals.forced_offered, lane.offered.forced);
            try plus(&next.totals.forced_accepted, lane.accepted.forced);
            try plus(&next.totals.committed, 1 + lane.accepted.total());
        }
        if (heads != g.heads or lo != g.context_min or hi != g.context_max or
            sampled != g.sampled or rows > @min(128, 16 * g.selected)) return error.GeometryMismatch;
        try plus(&next.totals.rows, rows);
        inline for (.{ "absorb_ns", "draft_ns", "verify_ns", "wall_ns", "transfer_calls", "transfer_bytes" }) |field| {
            try plus(&@field(next.totals, field), @field(record.timing, field));
        }
        try plus(&next.totals.rounds, 1);
        r.* = next;
    }
    /// The external manifest must count every scheduled round; missing/aborted rounds cannot qualify a receipt.
    pub fn finish(r: *const Reducer, expected_rounds: u64) !Totals {
        if (expected_rounds == 0 or r.totals.rounds != expected_rounds) return error.Incomplete;
        var totals = r.totals;
        for (r.pending) |pending| if (pending) |p| try plus(&totals.pending_head, p.count);
        return totals;
    }
};
fn finite(v: f64) bool {
    return std.math.isFinite(v) and v >= 0;
}
fn plus(value: *u64, n: u64) !void {
    value.* = try std.math.add(u64, value.*, n);
}
