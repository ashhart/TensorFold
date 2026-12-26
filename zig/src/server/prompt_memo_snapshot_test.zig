//! A prompt memo snapshot gives back every prepared field, the reasoning boundary the cache cuts before included.
const std = @import("std");
const api = @import("engine_api");
const memo = @import("prompt_memo.zig");
const pc = api.prompt_cache;
const t = std.testing;

/// A prepared result and the key it is kept under.
pub const Kept = struct { key: []const u8, r: memo.Result };

/// `<think>` spelled as seven tokens, as a tokenizer without one special token for it writes it.
const think = [_]u32{ 60, 116, 104, 105, 110, 107, 62 };

fn expectSame(want: memo.Result, got: memo.Result) !void {
    try t.expectEqualSlices(u32, want.ids, got.ids);
    try t.expectEqualSlices(u32, want.message_starts, got.message_starts);
    try t.expectEqual(want.history_len, got.history_len);
    try t.expectEqual(want.rewind_len, got.rewind_len);
    try t.expectEqual(want.user_end, got.user_end);
    try t.expectEqual(want.reasoning_open_at, got.reasoning_open_at);
}

/// Each kept result, got back from `m` exactly as it was kept.
pub fn expectKept(m: *memo.Memo, kept: []const Kept) !void {
    for (kept) |k| {
        const got = (try m.get(t.io, t.allocator, k.key)) orelse return error.TestExpectedHit;
        defer t.allocator.free(got.ids);
        defer t.allocator.free(got.message_starts);
        try expectSame(k.r, got);
    }
}

pub fn fixtures(a: std.mem.Allocator) ![4]Kept {
    const long = try a.alloc(u32, 9216);
    for (long, 0..) |*v, i| v.* = @intCast(100 + (i * 13 + 17) % 50000);
    @memcpy(long[8002..][0..think.len], &think); // the header opens at 8002, past the assistant turn at 8000
    return .{
        .{ .key = "closed", .r = .{ .ids = &.{ 5, 6, 7, 8 }, .history_len = 2, .rewind_len = 1, .user_end = 4, .message_starts = &.{ 0, 2 } } },
        .{ .key = "open at 3", .r = .{ .ids = &.{ 9, 10, 11, 151667, 12 }, .history_len = 3, .user_end = 3, .message_starts = &.{ 0, 3 }, .reasoning_open_at = 3 } },
        .{ .key = "spelled header", .r = .{ .ids = long, .history_len = 9200, .rewind_len = 2, .user_end = 7990, .message_starts = &.{ 0, 2000, 4000, 6000, 8000 }, .reasoning_open_at = 8002 } },
        .{ .key = "no starts", .r = .{ .ids = &.{ 1, 2 }, .reasoning_open_at = 1 } },
    };
}

fn fill(m: *memo.Memo, kept: []const Kept) void {
    for (kept) |k| m.put(t.io, k.key, k.r);
}

test "prompt memo: a snapshot round trip gives back every field, the reasoning boundary included" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const kept = try fixtures(arena.allocator());
    var m: memo.Memo = .{ .gpa = t.allocator };
    defer m.deinit();
    fill(&m, &kept);
    const snap = try m.exportSnapshot(t.io, t.allocator);
    defer t.allocator.free(snap);
    m.clear(t.io);
    try t.expect((try m.get(t.io, t.allocator, "open at 3")) == null);
    try t.expectEqual(kept.len, try m.importSnapshot(t.io, snap));
    try expectKept(&m, &kept);
    // the restored memo exports the same bytes: nothing is lost on a second park
    const again = try m.exportSnapshot(t.io, t.allocator);
    defer t.allocator.free(again);
    var other: memo.Memo = .{ .gpa = t.allocator };
    defer other.deinit();
    try t.expectEqual(kept.len, try other.importSnapshot(t.io, again));
    try expectKept(&other, &kept);
}

/// The unversioned layout every snapshot had before the boundary was kept: magic, count, 36-byte headers.
fn legacy(a: std.mem.Allocator, kept: []const Kept) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "TFPM");
    try out.appendSlice(a, std.mem.asBytes(&std.mem.nativeToLittle(u32, @intCast(kept.len))));
    for (kept) |k| {
        for ([_]u32{ @intCast(k.key.len), @intCast(k.r.ids.len), @intCast(k.r.message_starts.len) }) |n| try out.appendSlice(a, std.mem.asBytes(&std.mem.nativeToLittle(u32, n)));
        for ([_]u64{ k.r.history_len, k.r.rewind_len, k.r.user_end }) |n| try out.appendSlice(a, std.mem.asBytes(&std.mem.nativeToLittle(u64, n)));
        try out.appendSlice(a, k.key);
        for (k.r.ids) |n| try out.appendSlice(a, std.mem.asBytes(&std.mem.nativeToLittle(u32, n)));
        for (k.r.message_starts) |n| try out.appendSlice(a, std.mem.asBytes(&std.mem.nativeToLittle(u32, n)));
    }
    return out.items;
}

test "prompt memo: a snapshot without the reasoning boundary, or of another version, restores only misses" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kept = try fixtures(a);
    var m: memo.Memo = .{ .gpa = t.allocator };
    defer m.deinit();
    // a legacy snapshot of two entries: its count where the version now stands must not read as version 2
    for ([_][]const Kept{ kept[0..1], kept[0..2], &kept }) |some| {
        try t.expectEqual(@as(usize, 0), try m.importSnapshot(t.io, try legacy(a, some)));
        for (some) |k| try t.expect((try m.get(t.io, t.allocator, k.key)) == null);
    }
    fill(&m, &kept);
    const snap = try m.exportSnapshot(t.io, a);
    m.clear(t.io);
    for ([_]u32{ 0, 1, 3, 0xffff_ffff }) |version| {
        const other = try a.dupe(u8, snap);
        std.mem.writeInt(u32, other[4..8], version, .little);
        try t.expectEqual(@as(usize, 0), try m.importSnapshot(t.io, other));
    }
    try t.expect((try m.get(t.io, t.allocator, "closed")) == null);
}

test "prompt memo: a snapshot entry whose boundary lies past its own prompt is a miss; the others restore" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kept = try fixtures(a);
    var m: memo.Memo = .{ .gpa = t.allocator };
    defer m.deinit();
    fill(&m, kept[0..2]);
    const snap = try m.exportSnapshot(t.io, a);
    m.clear(t.io);
    // the first entry's boundary (its header's last word) moves to its prompt's length
    const at = 12 + 36;
    try t.expectEqual(@as(u32, 0), std.mem.readInt(u32, snap[at..][0..4], .little));
    std.mem.writeInt(u32, snap[at..][0..4], @intCast(kept[0].r.ids.len), .little);
    try t.expectEqual(@as(usize, 1), try m.importSnapshot(t.io, snap));
    try t.expect((try m.get(t.io, t.allocator, kept[0].key)) == null);
    try expectKept(&m, kept[1..2]);
}

test "prompt memo: every cut of a snapshot restores only whole entries, each as it was kept" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kept = try fixtures(a);
    const small = [_]Kept{ kept[0], kept[1], kept[3] }; // cut at each byte: not the long prompt
    var src: memo.Memo = .{ .gpa = t.allocator };
    defer src.deinit();
    fill(&src, &small);
    const snap = try src.exportSnapshot(t.io, a);
    // where each entry ends: a cut there or later restores it
    var ends: [small.len]usize = undefined;
    var pos: usize = 12;
    for (src.entries.items, &ends) |e, *end| {
        pos += 40 + e.key.len + 4 * (e.ids.len + e.starts.len);
        end.* = pos;
    }
    try t.expectEqual(snap.len, pos);
    for (0..snap.len + 1) |cut| {
        var m: memo.Memo = .{ .gpa = t.allocator };
        defer m.deinit();
        const n = try m.importSnapshot(t.io, snap[0..cut]);
        var whole: usize = 0;
        for (ends) |end| whole += @intFromBool(end <= cut);
        try t.expectEqual(whole, n);
        for (src.entries.items[0..n]) |e| for (small) |k| if (std.mem.eql(u8, k.key, e.key)) try expectKept(&m, &.{k});
    }
}

const Snaps = struct {
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 64;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
        return error.NotSaved;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.NotSaved;
    }
    fn drop(_: *anyopaque, _: pc.Saved) void {}
};

/// The marks a cold cache plans for `r`'s prompt, the boundary scoped in as a lane does for its lookup.
pub fn plannedMarks(a: std.mem.Allocator, r: memo.Result) ![]const u32 {
    var none: u8 = 0;
    var s = pc.Store.init(t.allocator, .{ .ptr = &none, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .lookahead = 0, .min_prompt = 0, .min_gap = 256 }, 1 << 24);
    defer s.deinit();
    s.message_starts = r.message_starts;
    s.reasoning_open_at = r.reasoning_open_at;
    const plan = try s.beginUser(a, r.ids, @intCast(r.history_len), 0, 0, &.{}, &.{}, null, &.{});
    return a.dupe(u32, plan.marks);
}

test "prompt memo: the cache's cut before a spelled reasoning header survives a snapshot round trip" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kept = try fixtures(a);
    const spelled = kept[2];
    const before = try plannedMarks(a, spelled.r);
    // the cut is the assistant turn before the header: no one token marks it, only the boundary finds it
    try t.expect(std.mem.indexOfScalar(u32, before, 8000) != null);
    var lost = spelled.r;
    lost.reasoning_open_at = 0;
    try t.expect(std.mem.indexOfScalar(u32, try plannedMarks(a, lost), 8000) == null);
    var m: memo.Memo = .{ .gpa = t.allocator };
    defer m.deinit();
    fill(&m, &kept);
    const snap = try m.exportSnapshot(t.io, a);
    m.clear(t.io);
    _ = try m.importSnapshot(t.io, snap);
    const got = (try m.get(t.io, a, spelled.key)).?;
    try t.expectEqualSlices(u32, before, try plannedMarks(a, got));
}
