//! A required message-start checkpoint remains required when an older representation is borrowed.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const ms = @import("prompt_message_starts.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const len_32k = 32768;
const history_32k = 32700;
const starts_32k = [_]u32{ 1000, 5000, 9000, 13000, 17000, 21000, 25000, 29000 };

fn tokens(a: std.mem.Allocator, n: usize) ![]u32 {
    const out = try a.alloc(u32, n);
    for (out, 0..) |*t, i| t.* = @intCast((i * 7 + 9) % 65521);
    return out;
}

test "message-start planner charges a borrowed target-only state beside its required replacement" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k);
    var f: Fake = .{ .gpa = gpa, .draft_state = false, .full_extra_bytes = 100 };
    const rules: pc.Rules = .{ .message_starts = 7, .lookahead = 1, .min_prompt = 0, .min_gap = 1 };
    // The 10,300-byte budget holds both required states but no 1,200-byte message-start state.
    var s = pc.Store.init(gpa, f.draftAwareSnapshots(), rules, 10_300);
    defer s.deinit();
    s.message_starts = &starts_32k;
    f.at = 5000;
    try std.testing.expect(s.keepBorn(prompt, 5000, 5000, null, &.{}, &.{}));
    const borrowed = s.entries.items[0];
    borrowed.borrowers = 1;
    f.draft_state = true;
    s.draft_query = true;

    const required = try a.dupe(u32, &.{5000});
    const planned_marks = try ms.add(&s, a, prompt, history_32k, 0, history_32k, &.{}, &.{}, required, 0, 0, null);
    defer a.free(planned_marks);
    try std.testing.expectEqualSlices(u32, &.{5000}, planned_marks);
    s.release(borrowed);
}
