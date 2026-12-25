//! The leader names a restored or spilled entry by logical identity: entry ids are each rank's own.

const std = @import("std");

pub const Want = struct {
    pos: u64,
    key: [16]u8,

    pub fn encode(w: Want, words: []i64) void {
        words[0] = @intCast(w.pos);
        words[1] = std.mem.readInt(i64, w.key[0..8], .little);
        words[2] = std.mem.readInt(i64, w.key[8..16], .little);
    }

    pub fn decode(words: []const i64) !Want {
        if (words.len != 3 or words[0] < 0) return error.BadPlan;
        var w: Want = .{ .pos = @intCast(words[0]), .key = undefined };
        std.mem.writeInt(i64, w.key[0..8], words[1], .little);
        std.mem.writeInt(i64, w.key[8..16], words[2], .little);
        return w;
    }

    /// This rank's id of the entry: the leader's `id` if it holds it here, else where this rank's index holds it.
    pub fn resolve(w: Want, index: anytype, id: u32) ?u32 {
        if (index.holds(id, w.pos, w.key)) return id;
        const own = index.lookup(w.key) orelse return null;
        return if (index.holds(own, w.pos, w.key)) own else null;
    }

    pub fn check(w: Want, index: anytype, id: u32) !void {
        if (!index.holds(id, w.pos, w.key)) return error.NotTheEntry;
    }
};

test "restore identity wire preserves high key bits and refuses old or negative positions" {
    const t = std.testing;
    const w: Want = .{ .pos = 80160, .key = @splat(255) };
    var words: [3]i64 = undefined;
    w.encode(&words);
    const got = try Want.decode(&words);
    try t.expectEqual(w.pos, got.pos);
    try t.expectEqualSlices(u8, &w.key, &got.key);
    try t.expectError(error.BadPlan, Want.decode(words[0..2]));
    words[0] = -1;
    try t.expectError(error.BadPlan, Want.decode(&words));
}

/// An entry the leader spills at an admission: its id there and its identity, wired as [id, position, key words].
pub const Spill = struct {
    id: u32,
    want: Want,

    pub const words = 4;

    pub fn encode(x: Spill, out: []i64) void {
        out[0] = x.id;
        x.want.encode(out[1..words]);
    }

    pub fn decode(in: []const i64) !Spill {
        if (in.len != words or in[0] < 0 or in[0] > std.math.maxInt(u32)) return error.BadPlan;
        return .{ .id = @intCast(in[0]), .want = try Want.decode(in[1..]) };
    }
};

test "spill wire: an id and an identity round-trip; a short record and an id out of range are refused" {
    const t = std.testing;
    const x: Spill = .{ .id = 7, .want = .{ .pos = 185883, .key = @splat(254) } };
    var out: [Spill.words]i64 = undefined;
    x.encode(&out);
    try t.expectEqual(x, try Spill.decode(&out));
    try t.expectError(error.BadPlan, Spill.decode(out[0..3]));
    for ([_]i64{ -1, 1 << 32 }) |bad| {
        out[0] = bad;
        try t.expectError(error.BadPlan, Spill.decode(&out));
    }
}
