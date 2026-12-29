//! The bounded ladder of intermediate checkpoints: planned, admitted beside the endpoint, resumed when compacted.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const im = @import("prompt_intermediate.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const fresh = @import("prompt_cache_test.zig").fresh;

const ladder: pc.Rules = .{ .chunk = 2048, .intermediate = 8192, .intermediate_most = 4 };

test "ladder takes the largest powers-of-two positions under the history" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { rules: pc.Rules, prompt: usize, history: u32, from: u32, marks: []const u32, want: []const u32 }{
        .{ .rules = ladder, .prompt = 160 * 1024, .history = 160 * 1024 - 8, .from = 0, .marks = &.{}, .want = &.{ 32768, 65536, 131072 } },
        .{ .rules = ladder, .prompt = 40 * 1024, .history = 40 * 1024, .from = 0, .marks = &.{}, .want = &.{32768} },
        // An existing mark and the resume point drop their positions; a short prompt or the default rules plan none.
        .{ .rules = ladder, .prompt = 40 * 1024, .history = 40 * 1024, .from = 0, .marks = &.{32768}, .want = &.{} },
        .{ .rules = ladder, .prompt = 40 * 1024, .history = 40 * 1024, .from = 32768, .marks = &.{}, .want = &.{} },
        .{ .rules = ladder, .prompt = 40 * 1024, .history = 40 * 1024, .from = 0, .marks = &.{40000}, .want = &.{32768} },
        .{ .rules = ladder, .prompt = 8192, .history = 8192, .from = 0, .marks = &.{}, .want = &.{} },
        .{ .rules = .{ .chunk = 2048 }, .prompt = 160 * 1024, .history = 160 * 1024, .from = 0, .marks = &.{}, .want = &.{} },
    };
    for (cases) |c| {
        const got = try im.cuts(gpa, c.rules, c.prompt, c.history, c.from, c.marks);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u32, c.want, got);
    }
}

test "the 8K planner models a theoretical 1M Qwen4 ladder and its representations" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // This fixture supplies lookahead; it does not test runtime admission at 1M.
    const prompt = try a.alloc(u32, 1_048_577);
    @memset(prompt, 17);
    const rules: pc.Rules = .{ .lookahead = 1, .chunk = 1536, .min_prompt = 0, .min_gap = 256, .intermediate = 8192, .intermediate_most = 4, .intermediate_min = 32_768 };
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, 1 << 32);
    defer s.deinit();
    s.most = 8;
    s.draft_query = true;
    const plan = try s.beginUser(a, prompt, 1_048_576, 0, 0, &.{}, &.{}, null, &.{});
    const expected = [_]struct { at: u32, draftable: bool }{
        .{ .at = 65_536, .draftable = true },
        .{ .at = 131_072, .draftable = true },
        .{ .at = 262_144, .draftable = false },
        .{ .at = 524_288, .draftable = true },
        .{ .at = 1_048_576, .draftable = true },
    };
    for (expected, plan.marks) |x, at| {
        try std.testing.expectEqual(x.at, at);
        // Mirror the representation rule for every planned checkpoint.
        f.at = at;
        f.draft_state = x.draftable;
        try std.testing.expect(s.keepBorn(prompt, @intCast(prompt.len), at, null, &.{}, &.{}));
        const entry = for (s.entries.items) |e| {
            if (e.at == at) break e;
        } else return error.MissingCheckpoint;
        try std.testing.expectEqual(x.draftable, entry.draftable);
    }
    try std.testing.expectEqual(expected.len, plan.marks.len);

    const query = prompt[0..300_001];
    const drafted = s.findFor(query, &.{}, &.{}, true) orelse return error.MissingDraftCheckpoint;
    const plain = s.findFor(query, &.{}, &.{}, false) orelse return error.MissingTargetCheckpoint;
    try std.testing.expectEqual(@as(u32, 131_072), drafted.at);
    try std.testing.expectEqual(@as(u32, 262_144), plain.at);
}

test "a 1M-token prompt cannot keep a 1M checkpoint with one token of lookahead" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 1_048_576);
    @memset(prompt, 17);
    const rules: pc.Rules = .{ .lookahead = 1, .chunk = 1536, .min_prompt = 0, .min_gap = 256, .intermediate = 8192, .intermediate_most = 4, .intermediate_min = 32_768 };
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, 1 << 32);
    defer s.deinit();
    s.most = 8;
    const plan = try s.beginUser(a, prompt, 1_048_576, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expect(std.mem.indexOfScalar(u32, plan.marks, 1_048_576) == null);
    try std.testing.expect(std.mem.indexOfScalar(u32, plan.marks, 524_288) != null);
}

test "ladder accounting keeps a borrowed target-only copy beside its full checkpoint" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 65);
    @memset(prompt, 1);
    const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1, .intermediate = 8, .intermediate_most = 2, .intermediate_min = 8 };
    var f: Fake = .{ .gpa = gpa, .draft_state = false, .full_extra_bytes = 100 };
    var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, 700);
    defer s.deinit();
    s.most = 4;

    f.at = 16;
    try std.testing.expect(s.keepBorn(prompt, @intCast(prompt.len), 16, null, &.{}, &.{}));
    const target = s.entries.items[0];
    target.borrowers = 1;

    f.draft_state = true;
    s.draft_query = true;
    try std.testing.expect(s.keepBorn(prompt, @intCast(prompt.len), 16, null, &.{}, &.{}));
    const full = s.findFor(prompt[0..17], &.{}, &.{}, true) orelse return error.MissingFullCheckpoint;
    full.borrowers = 1;
    defer {
        target.borrowers = 0;
        full.borrowers = 0;
    }
    try std.testing.expectEqual(@as(usize, 2), s.entries.items.len);

    const required = try a.dupe(u32, &.{ 16, 32 });
    const planned = try im.add(&s, a, prompt, 0, 32, &.{}, &.{}, required, 32, s.family.vtable.bytes(s.family.ptr, 32), null);
    try std.testing.expectEqualSlices(u32, &.{ 16, 32 }, planned.marks);
    try std.testing.expectEqual(@as(?u32, null), planned.replacement);
}

test "ladder planning counts an incompatible borrowed image separately from its required full image" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 33);
    @memset(prompt, 1);
    const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1, .intermediate = 4, .intermediate_most = 2, .intermediate_min = 4 };
    var f: Fake = .{ .gpa = gpa, .draft_state = false, .full_extra_bytes = 100 };
    var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, 700);
    defer s.deinit();
    s.most = 4;

    f.at = 4;
    try std.testing.expect(s.keepBorn(prompt, @intCast(prompt.len), 4, null, &.{}, &.{}));
    const borrowed = s.entries.items[0];
    borrowed.borrowers = 1;

    // Charge the target-only predecessor because another borrower keeps it live.
    f.draft_state = true;
    s.draft_query = true;
    const marks = try a.dupe(u32, &.{ 4, 32 });
    const planned = try im.add(&s, a, prompt, 0, 32, &.{}, &.{}, marks, 32, 0, borrowed);
    try std.testing.expectEqualSlices(u32, &.{ 4, 32 }, planned.marks);
    try std.testing.expectEqual(@as(?u32, null), planned.replacement);
}

test "a target-only endpoint yields the deepest fitting full rung, including when the endpoint exceeds budget" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 300_001);
    @memset(prompt, 5);
    const history: u32 = 300_000;
    const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 256, .intermediate = 8192, .intermediate_most = 4, .intermediate_min = 32_768 };
    const full_at_128k: u64 = 100 + 131_072 + 100_000;

    for ([_]u64{ 100 + history, full_at_128k }) |budget| {
        var f: Fake = .{ .gpa = gpa, .full_extra_bytes = 100_000, .draftable_through = 131_072 };
        var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, budget);
        defer s.deinit();
        s.most = 1;
        s.draft_query = true;
        const plan = try s.beginUser(a, prompt, history, 0, 0, &.{}, &.{}, null, &.{});
        try std.testing.expect(std.mem.indexOfScalar(u32, plan.marks, 131_072) != null);
        try std.testing.expect(std.mem.indexOfScalar(u32, plan.marks, 262_144) == null);
        _ = f.pass(&s, prompt, plan);
        const full = s.findFor(prompt, &.{}, &.{}, true) orelse return error.MissingFullCheckpoint;
        try std.testing.expectEqual(@as(u32, 131_072), full.at);
    }
}

test "a target-only shared cut does not take the only slot from a drafted replacement rung" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 300_001);
    @memset(prompt, 5);
    const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 256, .intermediate = 8192, .intermediate_most = 4, .intermediate_min = 32_768 };
    const budget: u64 = 300_100;
    var f: Fake = .{ .gpa = gpa, .full_extra_bytes = 100_000, .draftable_through = 131_072 };
    var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, budget);
    defer s.deinit();
    s.most = 1;
    s.draft_query = true;

    const plan = try s.beginUser(a, prompt, 300_000, 0, 0, &.{262_144}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{131_072}, plan.marks);
    try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, plan));
    const full = s.findFor(prompt, &.{}, &.{}, true) orelse return error.MissingFullCheckpoint;
    try std.testing.expectEqual(@as(u32, 131_072), full.at);
}

test "guarded admission evicts an unrelated entry for the selected full replacement rung" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 300_001);
    @memset(prompt, 5);
    const other = [_]u32{ 99, 100 };
    const history: u32 = 300_000;
    const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 256, .intermediate = 8192, .intermediate_most = 4, .intermediate_min = 32_768 };
    const full_at_128k: u64 = 100 + 131_072 + 100_000;
    var f: Fake = .{ .gpa = gpa, .full_extra_bytes = 100_000, .draftable_through = 131_072 };
    var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, full_at_128k);
    defer s.deinit();
    s.most = 2;
    f.at = 1;
    try std.testing.expect(s.keepBorn(&other, 2, 1, null, &.{}, &.{}));
    s.draft_query = true;
    s.reservation_guard = .{ .ctx = &f, .needed = none };
    defer s.reservation_guard = null;

    const lookup = try s.lookupUser(a, prompt, @intCast(prompt.len), history, 0, 0, &.{}, &.{}, &.{});
    try std.testing.expectEqual(@as(usize, 1), s.counts.evicted);
    try std.testing.expectEqual(@as(usize, 0), s.entries.items.len);
    try std.testing.expect(std.mem.indexOfScalar(u32, lookup.marks, 131_072) != null);
    _ = f.pass(&s, prompt, .{ .marks = lookup.marks });
    try std.testing.expectEqual(fresh(prompt), f.sum);
    const resumed = try s.beginUser(a, prompt, history, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 131_072), resumed.from);
}

test "memory pressure does not reserve or evict for a selective replacement rung" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 300_001);
    @memset(prompt, 5);
    const other = [_]u32{ 99, 100 };
    const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 256, .intermediate = 8192, .intermediate_most = 4, .intermediate_min = 32_768 };
    var f: Fake = .{ .gpa = gpa, .full_extra_bytes = 100_000, .draftable_through = 131_072 };
    var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, 100 + 131_072 + 100_000);
    defer s.deinit();
    f.at = 1;
    try std.testing.expect(s.keepBorn(&other, 2, 1, null, &.{}, &.{}));
    s.hold = true;
    s.draft_query = true;
    const lookup = try s.lookupUser(a, prompt, @intCast(prompt.len), 300_000, 0, 0, &.{}, &.{}, &.{});
    try std.testing.expectEqual(@as(usize, 0), lookup.marks.len);
    try std.testing.expectEqual(@as(usize, 0), s.counts.evicted);
    try std.testing.expectEqual(@as(usize, 1), s.entries.items.len);
}

test "a compacted long history resumes its longest ladder checkpoint exactly" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 160 * 1024);
    for (prompt, 0..) |*t, i| t.* = @intCast(i % 65521);
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), ladder, 1 << 20);
    defer s.deinit();
    const history: u32 = @intCast(prompt.len - 8);
    const p = try s.beginUser(a, prompt, history, 0, 0, &.{4096}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{ 4096, 32768, 65536, 131072, history }, p.marks);
    try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
    const compacted = try a.dupe(u32, prompt[0 .. 120 * 1024]);
    for (compacted[100 * 1024 ..]) |*t| t.* = @intCast((t.* + 1) % 65521);
    const q = try s.beginUser(a, compacted, @intCast(compacted.len - 8), 0, 0, &.{4096}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 65536), q.from);
    try std.testing.expectEqual(fresh(compacted), f.pass(&s, compacted, q));
    try std.testing.expectEqual(@as(u64, 1), s.counts.hits);
}

test "without the ladder a compacted long history resumes only its shared cut" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 160 * 1024);
    for (prompt, 0..) |*t, i| t.* = @intCast(i % 65521);
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .chunk = 2048 }, 1 << 20);
    defer s.deinit();
    const history: u32 = @intCast(prompt.len - 8);
    const p = try s.beginUser(a, prompt, history, 0, 0, &.{4096}, &.{}, null, &.{});
    try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
    const compacted = try a.dupe(u32, prompt[0 .. 120 * 1024]);
    for (compacted[100 * 1024 ..]) |*t| t.* = @intCast((t.* + 1) % 65521);
    const q = try s.beginUser(a, compacted, @intCast(compacted.len - 8), 0, 0, &.{4096}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 4096), q.from);
}

test "ladder checkpoints stay across an append turn and are evictable" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 160 * 1024);
    for (prompt, 0..) |*t, i| t.* = @intCast(i % 65521);
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), ladder, 1 << 20);
    defer s.deinit();
    const p = try s.beginUser(a, prompt, @intCast(prompt.len - 8), 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
    const rung = for (s.entries.items) |e| {
        if (e.at == 65536) break e;
    } else null;
    try std.testing.expect(rung != null and rung.?.intermediate);
    // The next turn extends the prompt; the checkpoint is not superseded by the later state.
    const grown = try a.alloc(u32, 200 * 1024);
    @memcpy(grown[0..prompt.len], prompt);
    for (grown[prompt.len..], 0..) |*t, i| t.* = @intCast(i % 7);
    const q = try s.beginUser(a, grown, @intCast(grown.len - 8), 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, @intCast(prompt.len - 8)), q.from);
    try std.testing.expectEqual(fresh(grown), f.pass(&s, grown, q));
    const compacted = try a.dupe(u32, grown[0 .. 120 * 1024]);
    for (compacted[100 * 1024 ..]) |*t| t.* = @intCast((t.* + 1) % 7);
    const r = try s.beginUser(a, compacted, @intCast(compacted.len - 8), 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 65536), r.from);
    try std.testing.expectEqual(fresh(compacted), f.pass(&s, compacted, r));
    // Under pressure the same checkpoint is no immortal state: evicting picks it once better victims are gone.
    var picked = false;
    while (s.entries.items.len > 0) {
        const victim = s.victimBut(null, grown, @intCast(grown.len)) orelse break;
        picked = picked or s.entries.items[victim].intermediate;
        s.remove(victim);
    }
    try std.testing.expect(picked);
}

test "ladder admission keeps the endpoint ahead of the checkpoints" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 160 * 1024);
    @memset(prompt, 5);
    const history: u32 = @intCast(prompt.len - 8);
    const endpoint: u64 = 100 + history;
    for ([_]u64{ 0, endpoint - 1, endpoint, endpoint + 100 + 32768, 1 << 20 }) |budget| for ([_]usize{ 1, 2, 3, 6 }) |slots| {
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), ladder, budget);
        defer s.deinit();
        s.most = slots;
        const p = try s.beginUser(a, prompt, history, 0, 0, &.{}, &.{}, null, &.{});
        const rungs = for (p.marks) |m| {
            if (im.is(ladder, prompt.len, m)) break true;
        } else false;
        try std.testing.expectEqual(budget >= endpoint and slots >= 1, std.mem.indexOfScalar(u32, p.marks, history) != null);
        try std.testing.expectEqual(budget >= endpoint + 100 + 32768 and slots >= 2, rungs);
        try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
        try std.testing.expect(s.held + s.spare() <= budget);
        try std.testing.expect(s.entries.items.len <= slots);
    };
}

test "a drafted query replaces a target-only endpoint with the nearest full checkpoint" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 139_373);
    @memset(prompt, 5);
    const history: u32 = 139_372;
    const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 256, .intermediate = 8192, .intermediate_most = 4, .intermediate_min = 32_768 };
    const full_checkpoint_bytes: u64 = 100 + 131_072 + 100_000;

    for ([_]struct { drafted: bool, want: u32 }{
        .{ .drafted = true, .want = 131_072 },
        .{ .drafted = false, .want = history },
    }) |case| {
        var f: Fake = .{ .gpa = gpa, .full_extra_bytes = 100_000, .draftable_through = 131_072 };
        var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, full_checkpoint_bytes);
        defer s.deinit();
        s.most = 1;
        s.draft_query = case.drafted;
        const plan = try s.beginUser(a, prompt, history, 0, 0, &.{}, &.{}, null, &.{});
        try std.testing.expectEqualSlices(u32, &.{case.want}, plan.marks);
        if (case.drafted) {
            try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, plan));
            const resumed = s.findFor(prompt, &.{}, &.{}, true) orelse return error.MissingFullCheckpoint;
            try std.testing.expectEqual(@as(u32, 131_072), resumed.at);
            try std.testing.expect(resumed.draftable);
        }
    }
}

test "a short prompt or a cache-off store plans no ladder" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 8000);
    @memset(prompt, 7);
    for ([_]pc.Rules{ ladder, .{ .chunk = 2048 } }) |rules| {
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 20);
        defer s.deinit();
        const p = try s.beginUser(a, prompt, 7992, 16, 7992, &.{}, &.{}, null, &.{});
        for (p.marks) |m| try std.testing.expect(!im.is(rules, prompt.len, m));
        try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
    }
}

fn none(_: *anyopaque, _: *const pc.Entry) bool {
    return false;
}

fn put(f: *Fake, s: *pc.Store, words: []const u32, at: u32) !void {
    _ = f.pass(s, words[0..at], .{});
    try std.testing.expect(s.keepBorn(words, @intCast(words.len), at, null, &.{}, &.{}));
}

test "a superseded ladder checkpoint goes after other redundant copies but before any conversation's newest state" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .intermediate = 8, .intermediate_most = 4, .intermediate_min = 16 }, 1 << 20);
    defer s.deinit();
    var other: [40]u32 = undefined;
    var own: [40]u32 = undefined;
    for (&other, &own, 0..) |*o, *w, i| {
        o.* = @intCast(9000 + i);
        w.* = @intCast(1 + i);
    }
    try put(&f, &s, &other, 36); // the other conversation's newest state, and the oldest
    try put(&f, &s, &own, 20); // a plain copy its own later states supersede
    try put(&f, &s, &own, 32); // a ladder position: 32 is 8 times 4
    try put(&f, &s, &own, 36); // this conversation's newest state
    var order: [4]u32 = undefined;
    var from: [4]u32 = undefined;
    for (&order, &from) |*at, *first| {
        const i = s.victimBut(null, &.{}, 0).?;
        at.* = s.entries.items[i].at;
        first.* = s.entries.items[i].tokens[0];
        s.remove(i);
    }
    try std.testing.expectEqualSlices(u32, &.{ 20, 32, 36, 36 }, &order);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 9000, 1 }, &from);
}

test "ladder checkpoints fit only in the room the endpoint, the rewind state and other passes' promises leave" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 160 * 1024);
    for (prompt, 0..) |*t, i| t.* = @intCast(i % 65521);
    const history: u32 = @intCast(prompt.len - 8);
    const rewind: u32 = history - 4096;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), ladder, 1 << 20);
    defer s.deinit();
    const open = try s.lookupRewind(a, prompt, @intCast(prompt.len), history, rewind, &.{}, &.{}, &.{});
    try std.testing.expectEqualSlices(u32, &.{ 32768, 65536, 131072, rewind, history }, open.marks);
    // Other admitted passes hold all but the endpoint's and the rewind state's bytes, and a little more.
    const left = (100 + @as(u64, history)) + (100 + @as(u64, rewind)) + 1000;
    s.reservation_guard = .{ .ctx = &f, .needed = none, .promised = .{ .bytes = s.budget - left } };
    defer s.reservation_guard = null;
    const tight = try s.lookupRewind(a, prompt, @intCast(prompt.len), history, rewind, &.{}, &.{}, &.{});
    try std.testing.expectEqualSlices(u32, &.{ rewind, history }, tight.marks);
    try std.testing.expectEqual(@as(u64, 3), s.counts.trimmed);
}
