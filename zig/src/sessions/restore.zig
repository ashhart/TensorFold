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

/// An admission's words: [pages to reserve, spill count, spills..., files its round restores after them...].
pub const Admission = struct {
    need: u32,
    spills: []const Spill,
    files: []const Want = &.{},

    pub fn encode(a: Admission, gpa: std.mem.Allocator, out: *std.ArrayList(i64)) !void {
        try out.appendSlice(gpa, &.{ a.need, @intCast(a.spills.len) });
        for (a.spills) |x| x.encode(try out.addManyAsSlice(gpa, Spill.words));
        for (a.files) |w| w.encode(try out.addManyAsSlice(gpa, 3));
    }

    /// The caller calls `free`.
    pub fn decode(gpa: std.mem.Allocator, in: []const i64) !Admission {
        if (in.len < 2 or in[0] < 0 or in[0] > std.math.maxInt(u32) or in[1] < 0) return error.BadPlan;
        const records = in[2..];
        if (in[1] > records.len / Spill.words) return error.BadPlan;
        const n: usize = @intCast(in[1]);
        const rest = records[n * Spill.words ..];
        if (rest.len % 3 != 0) return error.BadPlan;
        const files = try gpa.alloc(Want, rest.len / 3);
        errdefer gpa.free(files);
        for (files, 0..) |*w, i| w.* = try Want.decode(rest[3 * i ..][0..3]);
        const spills = try gpa.alloc(Spill, n);
        errdefer gpa.free(spills);
        for (spills, 0..) |*x, i| x.* = try Spill.decode(records[i * Spill.words ..][0..Spill.words]);
        return .{ .need = @intCast(in[0]), .spills = spills, .files = files };
    }

    pub fn free(a: Admission, gpa: std.mem.Allocator) void {
        gpa.free(a.spills);
        gpa.free(a.files);
    }
};

test "admission wire: spills and the files restored next round-trip; short, long and negative messages are refused" {
    const t = std.testing;
    const files = [_]Want{ .{ .pos = 80160, .key = @splat(255) }, .{ .pos = 64, .key = @splat(2) } };
    const spills = [_]Spill{ .{ .id = 7, .want = .{ .pos = 512, .key = @splat(1) } }, .{ .id = 9, .want = files[0] } };
    for (0..3) |nspills| for (0..3) |nfiles| {
        var out: std.ArrayList(i64) = .empty;
        defer out.deinit(t.allocator);
        try (Admission{ .need = 40, .spills = spills[0..nspills], .files = files[0..nfiles] }).encode(t.allocator, &out);
        const got = try Admission.decode(t.allocator, out.items);
        defer got.free(t.allocator);
        try t.expectEqual(@as(u32, 40), got.need);
        try t.expectEqualSlices(Spill, spills[0..nspills], got.spills);
        try t.expectEqualSlices(Want, files[0..nfiles], got.files);
        try t.expectError(error.BadPlan, Admission.decode(t.allocator, out.items[0 .. out.items.len - 1]));
        try out.append(t.allocator, 0);
        try t.expectError(error.BadPlan, Admission.decode(t.allocator, out.items));
        for ([_]usize{ 0, 1 }) |at| {
            const kept = out.items[at];
            out.items[at] = -1;
            try t.expectError(error.BadPlan, Admission.decode(t.allocator, out.items[0 .. out.items.len - 1]));
            out.items[at] = kept;
        }
    };
}
