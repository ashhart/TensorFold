//! Immutable on-disk pieces and image ranges for one restore plan.
const std = @import("std");
const image = @import("rows_image.zig");
const chain = @import("rows_chain.zig");
const file = @import("rows_file.zig");
const rows_store = @import("rows_store.zig");
const write = @import("rows_write.zig");
const Rows = rows_store.Rows;
const Name = chain.Name;
const Allocator = std.mem.Allocator;

/// One file a state's read takes: name, kind, position, payload, its image ranges and logical offset.
pub const Piece = struct { name: Name, kind: file.Kind, at: u32, len: u64, first: usize, end: usize, off: u64 };

/// Every file a disk state's read takes, in the order `read` scatters them, with their ranges of its image.
pub const Plan = struct {
    pieces: []Piece = &.{},
    ranges: []image.Range = &.{},
    bytes: u64 = 0, // logical layout: each payload at an aligned offset

    /// The files of state `s`: its blocks, then its own file.
    pub fn of(r: *const Rows, a: Allocator, s: *const rows_store.State) !Plan {
        const parts = try r.parts(a, s.at);
        defer a.free(parts);
        var wants: std.ArrayList(write.Want) = .empty;
        defer wants.deinit(a);
        try r.blockNames(a, parts, s.tokens, s.spans, s.starts, s.at, &wants);
        var pieces: std.ArrayList(Piece) = .empty;
        errdefer pieces.deinit(a);
        var ranges: std.ArrayList(image.Range) = .empty;
        errdefer ranges.deinit(a);
        var off: u64 = 0;
        for (wants.items) |w| {
            const first = ranges.items.len;
            try image.blockRanges(parts, r.keying.block, w.window, w.k, &ranges, a);
            try add(&pieces, a, .{ .name = w.name, .kind = .block, .at = 0, .len = image.total(ranges.items[first..]), .first = first, .end = ranges.items.len, .off = off }, &off);
        }
        const first = ranges.items.len;
        try image.ownRanges(parts, s.at, r.keying.block, &ranges, a);
        try add(&pieces, a, .{ .name = s.name, .kind = .state, .at = s.at, .len = image.total(ranges.items[first..]), .first = first, .end = ranges.items.len, .off = off }, &off);
        const owned = try pieces.toOwnedSlice(a);
        errdefer a.free(owned);
        return .{ .pieces = owned, .ranges = try ranges.toOwnedSlice(a), .bytes = off };
    }

    fn add(pieces: *std.ArrayList(Piece), a: Allocator, p: Piece, off: *u64) !void {
        try pieces.append(a, p);
        off.* += std.mem.alignForward(u64, p.len, file.alignment);
    }

    pub fn deinit(p: *Plan, a: Allocator) void {
        a.free(p.pieces);
        a.free(p.ranges);
        p.* = .{};
    }

    pub fn rangesOf(p: *const Plan, x: Piece) []const image.Range {
        return p.ranges[x.first..x.end];
    }

    /// Whether `o` reads the same files, each of the same payload.
    pub fn same(p: *const Plan, o: *const Plan) bool {
        if (p.pieces.len != o.pieces.len) return false;
        for (p.pieces, o.pieces) |x, y| if (!std.mem.eql(u8, &x.name, &y.name) or x.kind != y.kind or x.at != y.at or x.len != y.len) return false;
        return true;
    }
};
