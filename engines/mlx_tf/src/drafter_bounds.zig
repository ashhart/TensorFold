//! Pure validation of logical drafter positions and contiguous tap-ring spans.
const std = @import("std");

pub const block_rows: u32 = 16;
pub const Error = error{ InvalidContextRange, PositionOverflow, TooManyFreshRows, InvalidContextRows, InvalidRingSpan, BacklogCapacityExceeded };

/// A validated contiguous span; the proposal's empty tail is never encoded.
pub const ContextSpan = struct { slot: u32, first_pos: u32, rows: u32 };

pub inline fn contextRange(committed_end: u64, ctx_begin: u64, ctx_end: u64) Error!void {
    if (ctx_begin > ctx_end or ctx_end > committed_end) return error.InvalidContextRange;
    if (committed_end > std.math.maxInt(u32)) return error.PositionOverflow;
}

/// Attention also evaluates base_pos + row + 1, so reserve the entire draft block.
pub inline fn draftEnd(committed_end: u64, comptime rows: u32) Error!void {
    if (committed_end > @as(u64, std.math.maxInt(u32)) - rows) return error.PositionOverflow;
}

pub inline fn contextSpan(
    comptime window: u32,
    comptime max_rows: u32,
    slot: u32,
    first_pos: u32,
    rows: u32,
) Error!ContextSpan {
    comptime geometry(window, max_rows);
    if (rows == 0 or rows > max_rows) return error.InvalidContextRows;
    if (slot >= window or rows > window - slot or slot != first_pos % window) return error.InvalidRingSpan;
    if (rows - 1 > std.math.maxInt(u32) - first_pos) return error.PositionOverflow;
    return .{ .slot = slot, .first_pos = first_pos, .rows = rows };
}

pub const Proposal = struct { fresh: ContextSpan, ctx_begin: u32, ctx_end: u32 };

pub inline fn proposal(
    comptime window: u32,
    comptime max_fresh: u32,
    committed_end: u64,
    ctx_begin: u64,
    ctx_end: u64,
) Error!Proposal {
    comptime geometry(window, max_fresh);
    try contextRange(committed_end, ctx_begin, ctx_end);
    const fresh = committed_end - ctx_end;
    if (fresh > max_fresh) return error.TooManyFreshRows;
    try draftEnd(committed_end, block_rows);
    const slot: u32 = @intCast(ctx_end % window);
    if (fresh > window - slot) return error.InvalidRingSpan;
    return .{
        .fresh = .{ .slot = slot, .first_pos = @intCast(ctx_end), .rows = @intCast(fresh) },
        .ctx_begin = @intCast(@max(ctx_begin, committed_end -| (@as(u64, window) - 1))),
        .ctx_end = @intCast(committed_end),
    };
}

fn geometry(comptime window: u32, comptime rows: u32) void {
    if (window == 0 or rows == 0) @compileError("drafter bounds require nonzero window and rows");
}
