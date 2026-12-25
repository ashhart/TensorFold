//! The token ring: one producer, one consumer, and records that vouch for themselves in a single 32-bit store.
const std = @import("std");
const Phase = @import("control_block.zig").Phase;

const end_flag: u32 = 1 << 24;
const payload: u32 = end_flag - 1;

pub const Record = union(enum) { token: u32, end: Phase };

/// The slot's lap in the top seven bits, from 1 and modulo 128. An unwritten slot holds zero or the lap before.
fn lapTag(index: u32, slots: u32) u32 {
    return (index / slots + 1) << 25;
}

/// Shader stores land in any order, so a record is one word: its lap, an end flag, and a token or a phase.
pub fn encode(index: u32, slots: u32, record: Record) u32 {
    return lapTag(index, slots) | switch (record) {
        .token => |id| id,
        .end => |phase| end_flag | @backingInt(phase),
    };
}

/// The record at `index`, or null while its slot still holds an earlier lap.
pub fn decode(word: u32, index: u32, slots: u32) !?Record {
    if (word & ~(end_flag | payload) != lapTag(index, slots)) return null;
    const low = word & payload;
    if (word & end_flag == 0) return Record{ .token = low };
    const phase = std.enums.fromInt(Phase, low) orelse return error.BadRingRecord;
    if (!phase.halted()) return error.BadRingRecord;
    return Record{ .end = phase };
}

/// The producer's end over host memory, for simulated devices: the relaxed store a shader makes.
pub const Slots = struct {
    words: []u32,

    pub fn put(self: Slots, index: u32, word: u32) void {
        @atomicStore(u32, &self.words[index % self.words.len], word, .monotonic);
    }
};

/// `end` is the phase the launch halted in; no record of that launch follows it.
pub const Drained = struct { tokens: []const u32, end: ?Phase = null };

/// The host's end, lock-free: copies ready records out, then frees their slots with one store of `tail`.
pub const Consumer = struct {
    words: []const u32,
    tail: *u32,

    pub fn drain(self: Consumer, out: []u32) !Drained {
        const slots: u32 = @intCast(self.words.len);
        const first = self.tail.*;
        var index = first;
        var count: usize = 0;
        var end: ?Phase = null;
        while (end == null and count < out.len) : (index +%= 1) {
            const word = @atomicLoad(u32, &self.words[index % slots], .acquire);
            const record = try decode(word, index, slots) orelse break;
            switch (record) {
                .token => |id| {
                    out[count] = id;
                    count += 1;
                },
                .end => |phase| end = phase,
            }
        }
        if (index != first) @atomicStore(u32, self.tail, index, .release);
        return .{ .tokens = out[0..count], .end = end };
    }
};
