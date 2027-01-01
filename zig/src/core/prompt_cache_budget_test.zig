//! Affordable cold checkpoints preserve the baseline chunk arithmetic and every snapshot identity.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const t = std.testing;
const rules: pc.Rules = .{ .planned = true, .grid = 2048, .chunk = 2048, .chunk_starts = false, .lookahead = 1, .min_prompt = 0 };

fn bytes(_: *anyopaque, at: u32) u64 {
    return at;
}

fn words(a: std.mem.Allocator, n: usize) ![]u32 {
    const out = try a.alloc(u32, n);
    for (out, 0..) |*x, i| x.* = @intCast(i % 101);
    return out;
}

// The backend owns 2048-row cold calls; ending one at another position changes all subsequent state bytes.
fn pass(f: *Fake, s: ?*pc.Store, ids: []const u32, p: pc.Plan) ![2]u64 {
    if (p.from == 0) f.at, f.sum = .{ 0, 0 };
    while (f.at < ids.len) {
        const start = f.at;
        var end = @min(@as(u32, @intCast(ids.len)), start + 2048);
        for (p.marks) |at| if (at > start and at < end) {
            end = at;
        };
        for (ids[start..end]) |id| f.sum = f.sum *% 31 +% id;
        f.sum ^= @as(u64, end - start) *% 0x9e3779b97f4a7c15;
        f.at = end;
        if (s) |store| if (std.mem.indexOfScalar(u32, p.marks, end) != null) try t.expect(store.keep(ids, end, null, &.{}, &.{}));
    }
    return .{ f.at, f.sum };
}

test "cache budget fallback: undersized symbolic budget retains the greatest earlier cut exactly" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 12719);
    var f: Fake = .{ .gpa = t.allocator };
    var vtable = f.snapshots().vtable.*;
    vtable.bytes = bytes;
    var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, 8192);
    defer s.deinit();
    const p = try s.beginUser(a, ids, 12705, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqualSlices(u32, &.{8192}, p.marks);
    var cold: Fake = .{ .gpa = t.allocator };
    const expected = try pass(&cold, null, ids, .{});
    const saved = try pass(&f, &s, ids, p);
    try t.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&saved));
    const q = try s.beginUser(a, ids, 12705, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 8192), q.from);
    const resumed = try pass(&f, &s, ids, q);
    try t.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&resumed));
    // Planted corrupt restore: the full-state comparison must detect it.
    _ = try s.beginUser(a, ids, 12705, 0, 0, &.{}, &.{}, null, &.{});
    f.sum ^= 1;
    const bad = try pass(&f, null, ids, q);
    try t.expect(!std.mem.eql(u8, std.mem.asBytes(&expected), std.mem.asBytes(&bad)));
    // Planted arithmetic change: an extra 8191-row cut must also fail the state oracle.
    const split = try pass(&cold, null, ids, .{ .marks = &.{8191} });
    try t.expect(!std.mem.eql(u8, std.mem.asBytes(&expected), std.mem.asBytes(&split)));
    try t.expect(s.held + s.spare() <= s.budget);
}

test "cache budget fallback: nothing affordable stays empty and an affordable endpoint is unchanged" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 12719);
    for ([_]u64{ 0, 2047, 2048, 12287, 12288, 1 << 20 }) |budget| {
        var f: Fake = .{ .gpa = t.allocator };
        var vtable = f.snapshots().vtable.*;
        vtable.bytes = bytes;
        var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, budget);
        defer s.deinit();
        const p = try s.beginUser(a, ids, 12705, 0, 0, &.{}, &.{}, null, &.{});
        const at: u32 = @intCast(@min(budget - budget % 2048, 12288));
        if (at == 0) try t.expectEqual(@as(usize, 0), p.marks.len) else try t.expectEqualSlices(u32, &.{at}, p.marks);
    }
}

test "cache budget fallback: non-GLM chunked family uses an existing cold cut" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 12719);
    var f: Fake = .{ .gpa = t.allocator };
    var vtable = f.snapshots().vtable.*;
    vtable.bytes = bytes;
    var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, .{ .chunk = 2048, .chunk_starts = false, .min_prompt = 0 }, 8192);
    defer s.deinit();
    const p = try s.beginUser(a, ids, 12705, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqualSlices(u32, &.{8192}, p.marks);
    var cold: Fake = .{ .gpa = t.allocator };
    const expected = try pass(&cold, null, ids, .{});
    const got = try pass(&f, &s, ids, p);
    try t.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&got));
}

fn none(_: *anyopaque, _: *const pc.Entry) bool {
    return false;
}
fn all(_: *anyopaque, _: *const pc.Entry) bool {
    return true;
}
fn spare(ptr: *anyopaque) u64 {
    return @as(*Fake, @ptrCast(@alignCast(ptr))).spare_bytes;
}

test "cache budget fallback: spill-pinned room cannot justify evicting a usable snapshot" {
    const reserve = @import("prompt_cache_reserve.zig");
    const pin = @import("rows_pin.zig");
    var f: Fake = .{ .gpa = t.allocator };
    // Snapshot charges are 100 bytes plus the token position.
    var s = pc.Store.init(t.allocator, f.snapshots(), .{ .min_prompt = 0 }, 220);
    defer s.deinit();
    const pinned_prompt = &[_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const hot_prompt = &[_]u32{ 9, 10, 11, 12, 29 };
    const incoming = &[_]u32{ 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28 };
    f.at = 8;
    try t.expect(s.keep(pinned_prompt, 8, null, &.{}, &.{}));
    f.at = 4;
    try t.expect(s.keep(hot_prompt, 4, null, &.{}, &.{}));
    const pinned = s.entries.items[0];
    const hot = s.entries.items[1];
    s.most = 2;
    s.reservation_guard = .{ .ctx = &f, .needed = none };

    {
        pin.pinEntry(pinned);
        defer pin.unpinEntry(pinned);
        try t.expectEqual(reserve.Room{ .bytes = 104, .slots = 1 }, reserve.evictable(&s, null, incoming, .immediate));
        try t.expectEqual(reserve.Room{ .bytes = 212, .slots = 2 }, reserve.evictable(&s, null, incoming, .after_fence));
        reserve.reserveFallback(&s, incoming, 16, null, &.{16}, &.{});
        try t.expectEqual(@as(u64, 0), s.counts.evicted);
        try t.expectEqual(@as(u64, 212), s.held);
        try t.expectEqual(@as(?*pc.Entry, hot), s.find(hot_prompt, &.{}, &.{}));
        // Even if the new request extends the pinned restore, it cannot budget a replacement with that credit.
        try t.expectEqual(reserve.Room{ .bytes = 112, .slots = 1 }, reserve.fallbackRoom(
            &s,
            &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 },
            16,
            pinned,
            &.{},
            &.{},
        ));
    }

    reserve.reserveFallback(&s, incoming, 16, null, &.{16}, &.{});
    try t.expectEqual(@as(u64, 1), s.counts.evicted);
    try t.expectEqual(@as(u64, 104), s.held);
    try t.expectEqual(@as(?*pc.Entry, hot), s.find(hot_prompt, &.{}, &.{}));
}

test "cache budget fallback: borrowers, protected states, promises, slots and eviction fund only real room" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 12719);
    const foreign = try a.dupe(u32, ids);
    foreign[0] += 1;
    for (0..7) |mode| {
        var f: Fake = .{ .gpa = t.allocator };
        var vtable = f.snapshots().vtable.*;
        vtable.bytes = bytes;
        var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, 8192);
        defer s.deinit();
        f.at = 2048;
        try t.expect(s.keep(foreign, 2048, null, &.{}, &.{}));
        const held = s.entries.items[0];
        if (mode == 0 or mode == 4) held.borrowers = 1;
        if (mode != 0) s.reservation_guard = .{ .ctx = &f, .needed = if (mode == 1 or mode == 2) all else none };
        if (mode == 2) s.reservation_guard.?.promised = .{ .bytes = 4096 };
        if (mode == 3) s.reservation_guard.?.promised = .{ .bytes = 10000 };
        if (mode == 4) s.most = 1;
        if (mode == 5) {
            s.most = 2;
            s.reservation_guard.?.promised = .{ .slots = 2 };
        }
        var promised: @import("prompt_cache_reserve.zig").Room = .{};
        if (mode == 6) s.reservation_guard.?.promise = &promised;
        const p = try s.beginUser(a, ids, 12705, 0, 0, &.{}, &.{}, null, &.{});
        const at: u32 = switch (mode) {
            0, 1 => 6144,
            2 => 2048,
            6 => 8192,
            else => 0,
        };
        if (at == 0) try t.expectEqual(@as(usize, 0), p.marks.len) else try t.expectEqualSlices(u32, &.{at}, p.marks);
        try t.expectEqual(@as(u64, if (mode == 6) 1 else 0), s.counts.evicted);
        if (mode == 6) {
            try t.expectEqual(@as(u64, 8192), promised.bytes);
            try t.expectEqual(@as(usize, 1), promised.slots);
        }
        _ = try pass(&f, &s, ids, p);
        try t.expect(s.held + s.spare() <= s.budget);
        if (mode == 0 or mode == 4) s.release(held);
    }
}

test "cache budget fallback: existing admitted marks and fixed spare storage keep their room" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 12719);
    for ([_]bool{ false, true }) |fixed_spare| {
        var f: Fake = .{ .gpa = t.allocator, .spare_bytes = if (fixed_spare) 4096 else 0 };
        var vtable = f.snapshots().vtable.*;
        vtable.bytes = bytes;
        if (fixed_spare) vtable.spare = spare;
        var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, 8192);
        defer s.deinit();
        const p = try s.beginUser(a, ids, 12705, if (fixed_spare) 0 else 2049, 0, &.{}, &.{}, null, &.{});
        try t.expectEqualSlices(u32, if (fixed_spare) &.{4096} else &.{ 2048, 6144 }, p.marks);
        _ = try pass(&f, &s, ids, p);
        try t.expect(s.held + s.spare() <= s.budget);
    }
}

test "cache budget fallback: supplied cuts, decoded edges, tap banks and unknown geometry" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 12719);
    const cases = [_]struct { r: pc.Rules, starts: []const u32 = &.{}, spans: []const @import("cache_modes.zig").Span = &.{}, at: u32 }{
        .{ .r = .{ .chunk = 1024, .min_prompt = 0 }, .starts = &.{ 1500, 3500 }, .spans = &.{.{ 4000, 4700 }}, .at = 7772 },
        .{ .r = .{ .chunk = 1024, .chunk_starts = false, .min_prompt = 0 }, .starts = &.{ 1500, 3500 }, .spans = &.{.{ 4000, 4700 }}, .at = 8192 },
        .{ .r = rules, .starts = &.{ 1500, 3500, 4700, 9000, 12000 }, .at = 4700 },
        .{ .r = .{ .chunk = 1024, .chunk_marks = false, .min_prompt = 0 }, .starts = &.{ 1500, 3500, 4700, 9000 }, .at = 4700 },
        .{ .r = .{ .chunk = 1024, .chunk_marks = false, .min_prompt = 0 }, .at = 0 },
        .{ .r = .{ .min_prompt = 0 }, .at = 0 },
    };
    for (cases) |case| {
        var f: Fake = .{ .gpa = t.allocator };
        var vtable = f.snapshots().vtable.*;
        vtable.bytes = bytes;
        var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, case.r, 8192);
        defer s.deinit();
        const p = try s.beginUser(a, ids, 12705, 0, 0, &.{}, case.starts, null, case.spans);
        if (case.at == 0) try t.expectEqual(@as(usize, 0), p.marks.len) else try t.expectEqualSlices(u32, &.{case.at}, p.marks);
    }
}

fn uneven(_: *anyopaque, at: u32) u64 {
    return if (at == 6144) 8000 else 20000;
}

test "cache budget fallback: state sizes need not be monotone and holds or absent slots keep nothing" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 12719);
    for (0..3) |mode| {
        var f: Fake = .{ .gpa = t.allocator };
        var vtable = f.snapshots().vtable.*;
        vtable.bytes = uneven;
        var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, 8192);
        defer s.deinit();
        if (mode == 1) s.hold = true;
        if (mode == 2) s.most = 0;
        const p = try s.beginUser(a, ids, 12705, 0, 0, &.{}, &.{}, null, &.{});
        if (mode == 0) try t.expectEqualSlices(u32, &.{6144}, p.marks) else try t.expectEqual(@as(usize, 0), p.marks.len);
    }
}

test "cache budget fallback: keep the right representation for drafted and plain selective queries" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 524_290);
    var f: Fake = .{ .gpa = t.allocator, .full_extra_bytes = 100_000, .draftable_through = 131_072 };
    var s = pc.Store.init(t.allocator, f.draftAwareSnapshots(), .{ .planned = true, .grid = 8192, .lookahead = 1, .min_prompt = 0 }, 100 + 262_144);
    defer s.deinit();
    for ([_]struct { drafted: bool, want: u32 }{
        .{ .drafted = true, .want = 131_072 },
        .{ .drafted = false, .want = 262_144 },
    }) |case| {
        s.draft_query = case.drafted;
        const got = try pc.budget_fallback.add(&s, a, &.{}, .{
            .prompt = ids,
            .born = @intCast(ids.len),
            .from = 0,
            .endpoint = 524_289,
            .requested = true,
            .starts = &.{},
            .spans = &.{},
            .restored = null,
        });
        try t.expectEqualSlices(u32, &.{case.want}, got);
    }
}

test "cache budget fallback: lookahead, decoded spans, image identities, frames and salt still key the state" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 12719);
    var f: Fake = .{ .gpa = t.allocator };
    var vtable = f.snapshots().vtable.*;
    vtable.bytes = bytes;
    var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, 8192);
    defer s.deinit();
    const Image = @import("lanes").stream.Image;
    const image: Image = .{ .pixels = &.{}, .gh = 2, .gw = 2, .at = 512, .tokens = 1, .hash = 7 };
    const spans: []const @import("cache_modes.zig").Span = &.{.{ 100, 200 }};
    const p = try s.lookupUserFrame(a, ids, @intCast(ids.len), 12705, 0, 0, &.{}, &.{}, spans, &.{image}, 42, false);
    try t.expectEqualSlices(u32, &.{8192}, p.marks);
    f.at = 8192;
    try t.expect(s.keepBornFrame(ids, @intCast(ids.len), 8192, null, &.{}, spans, &.{image}, 42));
    const entry = s.entries.items[0];
    entry.borrowers = 1; // miss probes cannot evict the state whose different identities they test
    defer s.release(entry);
    try t.expectEqual(@as(usize, 8193), entry.tokens.len);
    const good = try s.lookupUserFrame(a, ids, @intCast(ids.len), 12705, 0, 0, &.{}, &.{}, spans, &.{image}, 42, false);
    try t.expectEqual(entry, good.entry.?);
    s.release(good.entry.?);
    const edited = try a.dupe(u32, ids);
    edited[8192] += 1;
    for (0..5) |mode| {
        var changed_image = image;
        if (mode == 2) changed_image.hash += 1;
        if (mode == 4) s.salt = 1;
        const miss = try s.lookupUserFrame(a, if (mode == 0) edited else ids, @intCast(ids.len), 12705, 0, 0, &.{}, &.{}, if (mode == 1) &.{.{ 100, 201 }} else spans, &.{changed_image}, if (mode == 3) 43 else 42, false);
        try t.expect(miss.entry == null);
    }
}

test "cache budget fallback: evicting a longer old image cannot spend its shorter restore credit twice" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const old = try words(a, 30000);
    const ids = try a.dupe(u32, old[0..20000]);
    ids[3000] += 1;
    var f: Fake = .{ .gpa = t.allocator };
    var vtable = f.snapshots().vtable.*;
    vtable.bytes = bytes;
    var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, 12288);
    defer s.deinit();
    for ([_]u32{ 2048, 4096 }) |at| {
        f.at = at;
        try t.expect(s.keepBorn(old, 30000, at, null, &.{}, &.{}));
    }
    var promise: @import("prompt_cache_reserve.zig").Room = .{};
    s.reservation_guard = .{ .ctx = &f, .needed = none, .promise = &promise };
    const p = try s.lookupUser(a, ids, @intCast(ids.len), 19986, 4097, 0, &.{}, &.{}, &.{});
    defer s.release(p.entry.?);
    try t.expectEqual(@as(u32, 2048), p.entry.?.at);
    try t.expectEqualSlices(u32, &.{ 4096, 6144 }, p.marks);
    try t.expectEqual(@as(u64, 10240), promise.bytes);
    try t.expectEqual(@as(u64, 1), s.counts.evicted);
}

fn slotCreditBytes(_: *anyopaque, at: u32) u64 {
    return if (at > 8192) 32769 else at;
}

fn keepOthersCredit(slot_bound: bool) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 20000);
    var f: Fake = .{ .gpa = t.allocator };
    var vtable = f.snapshots().vtable.*;
    vtable.bytes = if (slot_bound) slotCreditBytes else bytes;
    var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, if (slot_bound) 32768 else 14336);
    defer s.deinit();
    s.keep_others = true;
    for ([_]u32{ 2048, 4096 }) |at| {
        _ = try pass(&f, null, ids[0..at], .{});
        try t.expect(s.keep(ids, at, null, &.{}, &.{}));
    }
    if (slot_bound) s.most = 2;
    var promise: @import("prompt_cache_reserve.zig").Room = .{};
    s.reservation_guard = .{ .ctx = &f, .needed = none, .promise = &promise };
    const restore = s.find(ids, &.{}, &.{}).?;
    try t.expectEqual(@as(u32, 4096), restore.at);
    // Ordinary save admission has no restore credit and must keep its stricter rule.
    try t.expect(!pc.others.fits(&s, restore, ids, 14336, 2));
    const l = try s.lookupUser(a, ids, 20000, 19986, 0, 0, &.{6144}, &.{}, &.{});
    var resumed = false;
    defer if (!resumed) s.release(l.entry.?);
    try t.expectEqual(restore, l.entry.?);
    try t.expectEqualSlices(u32, &.{ 6144, 8192 }, l.marks);
    try t.expectEqual(@as(u64, 1), s.counts.evicted);
    try t.expectEqual(@as(u64, 0), s.counts.trimmed);
    try t.expectEqual(@as(u64, 4096), s.held);
    try t.expectEqual(@as(usize, 1), s.entries.items.len);
    try t.expectEqual(@as(u64, 10240), promise.bytes);
    try t.expectEqual(@as(usize, 1), promise.slots);
    try s.family.vtable.restore(s.family.ptr, null, restore.saved);
    s.resumed(restore, ids, true);
    resumed = true;
    const got = try pass(&f, &s, ids, .{ .from = 4096, .marks = l.marks });
    var cold: Fake = .{ .gpa = t.allocator };
    const want = try pass(&cold, null, ids, .{});
    try t.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
    try t.expectEqual(@as(usize, 2), s.entries.items.len);
    try t.expectEqual(@as(u64, 14336), s.held);
    try t.expect(s.find(ids, &.{}, &.{}) != null);
    for (s.entries.items) |e| try t.expect(e.at == 6144 or e.at == 8192);
}

test "cache budget fallback: KEEP_OTHERS retains admitted marks using restore byte credit" {
    try keepOthersCredit(false);
}

test "cache budget fallback: KEEP_OTHERS retains admitted marks using restore slot credit" {
    try keepOthersCredit(true);
}

test "cache budget fallback: growing tool-result turns restore exact cache-off states" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try words(a, 17000);
    ids[12719] = 1001; // assistant boundary after the first user turn
    ids[12720] = 1002; // tool-result boundary after the first assistant turn
    ids[14567] = 2001; // assistant boundary after the resumed tool result
    ids[14568] = 2002; // second tool-result boundary
    var f: Fake = .{ .gpa = t.allocator };
    var vtable = f.snapshots().vtable.*;
    vtable.bytes = bytes;
    var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, 8192);
    defer s.deinit();
    const turns = [_]struct { len: u32, history: u32 }{
        .{ .len = 12719, .history = 12705 },
        .{ .len = 14567, .history = 14553 },
        .{ .len = 17000, .history = 16986 },
    };
    for (turns, 0..) |turn, index| {
        const prompt = ids[0..turn.len];
        const p = try s.lookupUser(a, prompt, @intCast(index), turn.history, 0, 0, &.{}, &.{}, &.{});
        if (index == 0) try t.expectEqualSlices(u32, &.{8192}, p.marks);
        if (p.entry) |entry| {
            try t.expectEqual(@as(u32, 8192), entry.at);
            try s.family.vtable.restore(s.family.ptr, null, entry.saved);
            s.resumed(entry, prompt, true);
        }
        const got = try pass(&f, &s, prompt, .{ .from = if (p.entry) |entry| entry.at else 0, .marks = p.marks });
        var cold: Fake = .{ .gpa = t.allocator };
        const expected = try pass(&cold, null, prompt, .{});
        try t.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&got));
        try t.expect(s.held + s.spare() <= s.budget);
    }
    try t.expect(s.counts.hits > 0);
}

test "cache budget fallback: allocation failures in add and lookup neither leak nor double-free marks" {
    const ids = try words(t.allocator, 12719);
    defer t.allocator.free(ids);
    for ([_]bool{ false, true }) |guarded| {
        var saw_oom = false;
        var saw_ok = false;
        var fail_index: usize = 0;
        while (fail_index < 16) : (fail_index += 1) {
            var f: Fake = .{ .gpa = t.allocator };
            var vtable = f.snapshots().vtable.*;
            vtable.bytes = bytes;
            var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, 8192);
            defer s.deinit();
            var promise: @import("prompt_cache_reserve.zig").Room = .{};
            if (guarded) s.reservation_guard = .{ .ctx = &f, .needed = none, .promise = &promise };
            var fa = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail_index });
            const a = fa.allocator();
            const initial = try t.allocator.alloc(u32, 0);
            const got = pc.budget_fallback.add(&s, a, initial, .{
                .prompt = ids,
                .born = @intCast(ids.len),
                .from = 0,
                .endpoint = 12705,
                .requested = true,
                .starts = &.{},
                .spans = &.{},
                .restored = null,
            }) catch |err| {
                try t.expectEqual(error.OutOfMemory, err);
                t.allocator.free(initial);
                saw_oom = true;
                continue;
            };
            defer t.allocator.free(got);
            try t.expectEqualSlices(u32, &.{8192}, got);
            saw_ok = true;
            break;
        }
        try t.expect(saw_oom and saw_ok);
    }
    // Exercise Store.lookupUser catch-path ownership with reservation_guard enabled.
    var saw_lookup_oom = false;
    var saw_lookup_ok = false;
    var fail_index: usize = 0;
    while (fail_index < 16) : (fail_index += 1) {
        var f: Fake = .{ .gpa = t.allocator };
        var vtable = f.snapshots().vtable.*;
        vtable.bytes = bytes;
        var s = pc.Store.init(t.allocator, .{ .ptr = &f, .vtable = &vtable }, rules, 8192);
        defer s.deinit();
        var promise: @import("prompt_cache_reserve.zig").Room = .{};
        s.reservation_guard = .{ .ctx = &f, .needed = none, .promise = &promise };
        var fa = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail_index });
        const got = s.lookupUser(fa.allocator(), ids, @intCast(ids.len), 12705, 0, 0, &.{}, &.{}, &.{}) catch |err| {
            try t.expectEqual(error.OutOfMemory, err);
            saw_lookup_oom = true;
            continue;
        };
        defer t.allocator.free(got.marks);
        try t.expectEqualSlices(u32, &.{8192}, got.marks);
        saw_lookup_ok = true;
        break;
    }
    try t.expect(saw_lookup_oom and saw_lookup_ok);
}
