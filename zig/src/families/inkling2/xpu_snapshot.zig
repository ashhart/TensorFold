//! Inkling 2's kept prompt state on the Intel GPU: which rows of which key head of which visit a snapshot copies.
const std = @import("std");
const kept_state = @import("kept_state.zig");
const shape_ = @import("xpu_state_shape.zig");

/// One contiguous copy inside a visit's K (side 0) or V (side 1) ring of one slot: `len` bytes at `offset` of the ring.
pub const Piece = struct { visit: u32, side: u1, head: u32, offset: u64, len: u64 };

/// Rows a visit keeps at `at`: a global layer all of them, a sliding one the `window - 1` its next token reads.
pub fn kept(s: *const shape_.Shape, v: u32, at: u64) u64 {
    return kept_state.kept(s.v[v].global, s.window, at);
}

/// Refuses a position a ring cannot hold: a global layer keeps every row, so its ring must reach `at`.
pub fn fits(s: *const shape_.Shape, at: u64) bool {
    for (0..s.n) |v| if (kept(s, @intCast(v), at) > s.v[v].ring) return false;
    return true;
}

/// Bytes the pieces of `at` add up to, plus every conv state: what a snapshot holds.
pub fn bytes(s: *const shape_.Shape, at: u64) u64 {
    var n: u64 = 0;
    for (s.v[0..s.n], 0..) |vs, v| n += 2 * @as(u64, vs.heads) * kept(s, @intCast(v), at) * vs.row;
    return n + @as(u64, s.n) * s.convBytes();
}

/// The kept rows to `visitor.piece` in kept_state.Walk's order; a ring wrap splits a head. Returns the bytes.
pub fn walk(s: *const shape_.Shape, at: u64, visitor: anytype) !u64 {
    if (!fits(s, at)) return error.Inkling2StateShort;
    var total: u64 = 0;
    for (s.v[0..s.n], 0..) |vs, v| for (0..2) |side| for (0..vs.heads) |h| {
        var pos = at - kept(s, @intCast(v), at);
        while (pos < at) {
            const at_slot = pos % vs.ring;
            const n = @min(at - pos, vs.ring - at_slot);
            const base = @as(u64, h) * vs.ring * vs.row;
            const piece: Piece = .{ .visit = @intCast(v), .side = @intCast(side), .head = @intCast(h), .offset = base + at_slot * vs.row, .len = n * vs.row };
            try visitor.piece(piece);
            total += piece.len;
            pos += n;
        }
    };
    return total;
}
