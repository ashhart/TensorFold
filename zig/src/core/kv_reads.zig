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

pub const Cursor = struct {
    entries: []const Selection,
    offsets: [cap]usize = @splat(0),

    pub fn init(entries: []const Selection, lanes: usize, prompt: usize, keys: usize, valid: ?[]const u8) !Cursor {
        if (entries.len == 0 or entries.len > cap or lanes == 0 or prompt > keys) return error.InvalidLayout;
        if (valid) |v| if (v.len < keys) return error.InvalidLayout;
        for (entries) |entry| {
            if (entry.lane >= lanes or entry.slots.len == 0) return error.InvalidSelection;
            for (entry.slots, 0..) |slot, i| {
                if (slot >= keys or (i != 0 and slot <= entry.slots[i - 1])) return error.InvalidSelection;
                if (slot >= prompt and (slot - prompt) % lanes != entry.lane) return error.ForeignLane;
                if (valid) |v| if (v[slot] == 0) return error.InactiveSlot;
            }
        }
        return .{ .entries = entries };
    }

    pub fn next(self: *Cursor) ?Read {
        var result = Read{ .slot = std.math.maxInt(u32), .queries = 0 };
        for (self.entries, 0..) |entry, i| {
            const offset = self.offsets[i];
            if (offset == entry.slots.len) continue;
            const slot = entry.slots[offset];
            if (slot < result.slot) result = .{ .slot = slot, .queries = 0 };
            if (slot == result.slot) result.queries |= @as(u16, 1) << @intCast(i);
        }
        if (result.queries == 0) return null;
        var mask = result.queries;
        while (mask != 0) : (mask &= mask - 1) self.offsets[@ctz(mask)] += 1;
        return result;
    }
};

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
