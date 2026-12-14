//! Pure shared MTP policy plumbing; serving activation and scheduler enforcement are separate changes.
const std = @import("std");
pub const Source = enum { none, mtp, dflash2 };
pub const Options = struct { enabled: bool = false, source: Source = .none };
pub const Status = enum { off, ineligible, unavailable, invalid, ready };
/// The mix digest binds the receipt's lane-length and draft-enabled geometry, beyond its extrema and counts.
pub const Geometry = struct {
    runnable: u16,
    selected: u16,
    heads: u16,
    context_min: u32,
    context_max: u32,
    sampled: bool = false,
    mix: [32]u8 = @splat(0),
};
pub const Cell = struct { geometry: Geometry, depth: u8 };
/// The owner retains immutable cells until all snapshots finish; identity binds the external qualification receipt.
pub const Table = struct {
    schema: u32 = 1,
    identity: [32]u8,
    threshold: u16,
    cells: []const Cell,
    fn valid(table: Table, expected: [32]u8) bool {
        if (table.schema != 1 or !std.mem.eql(u8, &table.identity, &expected)) return false;
        if (table.threshold < 2 or table.threshold > 128 or table.cells.len == 0 or table.cells.len > 256) return false;
        for (table.cells, 0..) |cell, i| {
            const g = cell.geometry;
            if (g.runnable < 2 or g.runnable > table.threshold or g.selected == 0 or g.selected > g.runnable) return false;
            if (g.heads == 0 or g.heads > g.selected or g.context_min > g.context_max or cell.depth > 15) return false;
            for (table.cells[0..i]) |prior| if (std.meta.eql(prior.geometry, g)) return false;
        }
        return true;
    }
};

/// Source is the already selected CUDA head: no-drafts, depth zero or failed head load maps to none.
pub fn activate(options: Options, expected: [32]u8, loader: anytype) Policy {
    if (!options.enabled) return .{ .status = .off };
    if (options.source != .mtp) return .{ .status = .ineligible };
    const table = loader.load() catch return .{ .status = .unavailable };
    if (!table.valid(expected)) return .{ .status = .invalid };
    return .{ .status = .ready, .table = table };
}

pub const Policy = struct {
    status: Status = .off,
    table: ?Table = null,
    /// B is runnable before fairness; selected b and head-enabled count are separate exact lookup fields.
    pub fn snapshot(policy: Policy, geometry: Geometry, epoch: u64) Round {
        var round: Round = .{ .geometry = geometry, .epoch = epoch };
        const table = policy.table orelse return round;
        if (geometry.runnable == 1) return round;
        round.head_cap = 0;
        if (geometry.runnable > table.threshold) return round;
        for (table.cells) |cell| if (std.meta.eql(cell.geometry, geometry)) {
            round.head_cap = cell.depth;
            break;
        };
        return round;
    }
};

/// Copy this value once per round; no mutable table read is needed by the final grant or held-prefix gates.
pub const Round = struct {
    geometry: Geometry,
    epoch: u64,
    head_cap: ?u8 = null, // null preserves legacy behavior, zero intentionally disables head proposals
    pub fn limit(round: Round, proposed: u32, request_cap: u32) u32 {
        const cap = round.head_cap orelse return proposed;
        return @min(proposed, request_cap, cap);
    }
    /// Intentionally disabled lanes must be excluded from re-probe tracking and have pending tracking reset.
    pub fn probeAllowed(round: Round, request_cap: u32) bool {
        return request_cap > 0 and round.limit(1, request_cap) > 0;
    }
    /// A changed policy or geometry epoch discards old re-probe rows before a later keep can increase counts.
    pub fn reprobeRows(round: Round, prior_epoch: u64, rows: ?u32, request_cap: u32) ?u32 {
        if (prior_epoch != round.epoch or !round.probeAllowed(request_cap)) return null;
        return if (rows) |n| round.limit(n, request_cap) else null;
    }
    pub fn rowCeiling(round: Round, allocated: u32) u32 {
        return @min(allocated, 128, @as(u32, round.geometry.selected) * 16);
    }
    /// After all grant writers, reserve valid fixed rows first; callers cut held head plans with the same limit.
    pub fn finish(round: Round, grants: []u32, request_caps: []const u32, fixed_rows: u32, allocated: u32) void {
        if (round.head_cap == null) return;
        std.debug.assert(grants.len == request_caps.len);
        std.debug.assert(fixed_rows >= round.geometry.selected and fixed_rows <= round.rowCeiling(allocated));
        var room = round.rowCeiling(allocated) - fixed_rows;
        for (grants, request_caps) |*grant, cap| {
            grant.* = @min(round.limit(grant.*, cap), room);
            room -= grant.*;
        }
    }
};
