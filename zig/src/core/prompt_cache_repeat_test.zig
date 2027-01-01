//! Raw completion repeats add one useful kept mark; chat endpoints, budgets and full keys retain priority.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const fake = @import("prompt_cache_fake.zig");
test "repeat cache: first computes, second keeps, third resumes with identical state" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var f: fake.Fake = .{ .gpa = a };
    var store = pc.Store.init(a, f.snapshots(), .{ .repeat_min = 16, .min_prompt = 0, .lookahead = 1 }, 1024);
    defer store.deinit();
    var prompt: [20]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = @intCast(i + 1);
    const first = try store.begin(arena.allocator(), &prompt, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(usize, 0), first.marks.len);
    const want = f.pass(&store, &prompt, first);
    store.repeat_log.note(a, store.rules.repeat_min, &prompt);
    const second = try store.begin(arena.allocator(), &prompt, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{19}, second.marks);
    try std.testing.expectEqual(want, f.pass(&store, &prompt, second));
    const third = try store.begin(arena.allocator(), &prompt, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 19), third.from);
    try std.testing.expectEqual(want, f.pass(&store, &prompt, third));
    var changed = prompt;
    changed[19] += 1;
    const miss = try store.begin(arena.allocator(), &changed, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 0), miss.from);
    store.rules.repeat_min = 0;
    const disabled = try store.marks(arena.allocator(), &prompt, 0, 0, &.{}, &.{}, &.{});
    try std.testing.expectEqual(@as(usize, 0), disabled.len);
    store.rules.repeat_min = 16;
    store.budget = 1;
    const small = try store.lookup(arena.allocator(), &prompt, 0, &.{}, &.{}, &.{});
    try std.testing.expectEqual(@as(usize, 0), small.marks.len);
    const chat = try store.marks(arena.allocator(), &prompt, 0, 12, &.{}, &.{}, &.{});
    try std.testing.expectEqualSlices(u32, &.{12}, chat);
}

test "a repeated raw drafted completion keeps and resumes its nearest full Qwen4 rung" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 139_373);
    for (prompt, 0..) |*token, i| token.* = @intCast(i + 1);
    const rules: pc.Rules = .{
        .repeat_min = 16,
        .min_prompt = 0,
        .min_gap = 256,
        .lookahead = 1,
        .intermediate = 8192,
        .intermediate_most = 4,
        .intermediate_min = 32_768,
    };
    var f: fake.Fake = .{ .gpa = gpa, .full_extra_bytes = 4096, .draftable_through = 131_072 };
    var store = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, 1 << 30);
    defer store.deinit();

    const first = try store.beginUser(a, prompt, 0, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(usize, 0), first.marks.len);
    const expected = f.pass(&store, prompt, first);
    store.repeat_log.note(gpa, store.rules.repeat_min, prompt);

    store.draft_query = true;
    const repeated = try store.beginUser(a, prompt, 0, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expect(std.mem.indexOfScalar(u32, repeated.marks, 131_072) != null);
    try std.testing.expect(std.mem.indexOfScalar(u32, repeated.marks, 139_372) == null);
    try std.testing.expectEqual(expected, f.pass(&store, prompt, repeated));
    store.repeat_log.note(gpa, store.rules.repeat_min, prompt);

    const resumed = try store.beginUser(a, prompt, 0, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 131_072), resumed.from);
    try std.testing.expectEqual(expected, f.pass(&store, prompt, resumed));
}
