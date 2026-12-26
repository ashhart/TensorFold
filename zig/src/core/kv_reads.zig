const std = @import("std");

/// Queries one pass reads together (`Read.queries` is their bit set); a lane count has no such ceiling.
pub const cap = 16;
pub const Selection = struct {
    lane: u32,
    slots: []const u32,
};
pub const Traffic = struct {
    requested: u64 = 0,
    visited: u64 = 0,
    avoided_bytes: u64 = 0,
};
pub const Read = struct { slot: u32, queries: u16 };
const Heads = @Vector(cap, u32);
const max_slot = std.math.maxInt(u32);
const query_bits = @as(@Vector(cap, u16), @splat(1)) << std.simd.iota(u4, cap);

pub const Cursor = struct {
    entries: []const Selection,
    offsets: [cap]usize = @splat(0),
    heads: [cap]u32 = @splat(max_slot),
    active: u16 = 0,

    pub fn init(entries: []const Selection, lanes: usize, prompt: usize, keys: usize, valid: ?[]const u8) !Cursor {
        if (entries.len == 0 or entries.len > cap or lanes == 0 or prompt > keys) return error.InvalidLayout;
        if (valid) |v| if (v.len < keys) return error.InvalidLayout;
        var cursor: Cursor = .{ .entries = entries };
        for (entries, 0..) |entry, i| {
            if (entry.lane >= lanes or entry.slots.len == 0) return error.InvalidSelection;
            for (entry.slots, 0..) |slot, j| {
                if (slot >= keys or (j != 0 and slot <= entry.slots[j - 1])) return error.InvalidSelection;
                if (slot >= prompt and (slot - prompt) % lanes != entry.lane) return error.ForeignLane;
                if (valid) |v| if (v[slot] == 0) return error.InactiveSlot;
            }
            cursor.heads[i] = entry.slots[0];
            cursor.active |= @as(u16, 1) << @intCast(i);
        }
        return cursor;
    }

    pub fn next(self: *Cursor) ?Read {
        if (self.entries.len == 1) {
            const slots = self.entries[0].slots;
            const offset = self.offsets[0];
            if (offset == slots.len) return null;
            self.offsets[0] = offset + 1;
            return .{ .slot = slots[offset], .queries = 1 };
        }
        if (self.active == 0) return null;
        const heads: Heads = self.heads;
        const slot = @reduce(.Min, heads);
        const matches = heads == @as(Heads, @splat(slot));
        const queries = @reduce(.Or, @select(u16, matches, query_bits, @as(@Vector(cap, u16), @splat(0)))) & self.active;
        var mask = queries;
        while (mask != 0) : (mask &= mask - 1) {
            const i = @ctz(mask);
            const offset = self.offsets[i] + 1;
            self.offsets[i] = offset;
            const slots = self.entries[i].slots;
            if (offset == slots.len) {
                self.heads[i] = max_slot;
                self.active &= ~(@as(u16, 1) << @intCast(i));
            } else self.heads[i] = slots[offset];
        }
        return .{ .slot = slot, .queries = queries };
    }
};

test "merge uneven selections through exhaustion, including the highest slot" {
    if (@sizeOf(usize) == @sizeOf(u32)) return error.SkipZigTest;
    var entries: [cap]Selection = undefined;
    for (&entries, 0..) |*entry, i| {
        entry.* = .{ .lane = @intCast(i), .slots = if (i == cap - 1) &.{ 0, 3, max_slot } else &.{ 0, 2 } };
    }
    const keys = @as(usize, max_slot) + 1;
    var cursor = try Cursor.init(&entries, cap, keys, keys, null);
    try std.testing.expectEqual(Read{ .slot = 0, .queries = 0xffff }, cursor.next().?);
    try std.testing.expectEqual(Read{ .slot = 2, .queries = 0x7fff }, cursor.next().?);
    try std.testing.expectEqual(Read{ .slot = 3, .queries = 0x8000 }, cursor.next().?);
    try std.testing.expectEqual(Read{ .slot = max_slot, .queries = 0x8000 }, cursor.next().?);
    try std.testing.expectEqual(null, cursor.next());
    try std.testing.expectEqual(null, cursor.next());
}

pub const Trace = struct {
    lanes: u32,
    prompt: u32,
    keys: u32,
    row_bytes: u32,
    requests: []const Selection,

    pub fn count(self: Trace) !Traffic {
        if (self.row_bytes == 0) return error.InvalidLayout;
        var cursor = try Cursor.init(self.requests, self.lanes, self.prompt, self.keys, null);
        var result = Traffic{};
        while (cursor.next()) |read| {
            result.visited += 1;
            result.requested += @popCount(read.queries);
        }
        result.avoided_bytes = try std.math.mul(u64, result.requested - result.visited, self.row_bytes);
        return result;
    }
};
