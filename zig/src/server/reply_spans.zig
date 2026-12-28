const std = @import("std");

/// Remember each next opener so a marker absent from a long chat costs a single scan.
pub fn spansBetween(a: std.mem.Allocator, prompt: []const u32, openers: [2][]const u32, eos: []const u32) std.mem.Allocator.Error![]const [2]u32 {
    var spans: std.ArrayList([2]u32) = .empty;
    var next: [2]?usize = undefined;
    for (&next, openers) |*n, o| n.* = if (o.len > 0) std.mem.indexOf(u32, prompt, o) else null;
    var i: usize = 0;
    while (i < prompt.len) {
        var start: ?usize = null;
        var at_min: usize = prompt.len;
        for (&next, openers) |*n, o| {
            if (n.*) |at| if (at < i) {
                n.* = std.mem.indexOfPos(u32, prompt, i, o);
            };
            if (n.*) |at| if (at < at_min) {
                at_min = at;
                start = at + o.len;
            };
        }
        const first = start orelse break;
        const end = std.mem.indexOfAnyPos(u32, prompt, first, eos) orelse break;
        try spans.append(a, .{ @intCast(first), @intCast(end + 1) });
        i = end + 1;
    }
    return spans.items;
}

test "reply spans: the remembered search finds what a search from every turn finds" {
    const Every = struct {
        fn of(a: std.mem.Allocator, prompt: []const u32, openers: [2][]const u32, eos: []const u32) ![]const [2]u32 {
            var spans: std.ArrayList([2]u32) = .empty;
            var i: usize = 0;
            while (i < prompt.len) {
                var start: ?usize = null;
                var at_min: usize = prompt.len;
                for (openers) |o| if (o.len > 0) if (std.mem.indexOfPos(u32, prompt, i, o)) |at| if (at < at_min) {
                    at_min = at;
                    start = at + o.len;
                };
                const first = start orelse break;
                const end = std.mem.indexOfAnyPos(u32, prompt, first, eos) orelse break;
                try spans.append(a, .{ @intCast(first), @intCast(end + 1) });
                i = end + 1;
            }
            return spans.items;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var random = std.Random.DefaultPrng.init(7);
    const r = random.random();
    // few distinct ids, so openers overlap, share a start, touch an end token or never occur (9)
    const shapes = [_][2][]const u32{ .{ &.{ 1, 2 }, &.{ 1, 3 } }, .{ &.{1}, &.{ 1, 2 } }, .{ &.{ 1, 2, 1 }, &.{9} }, .{ &.{}, &.{ 2, 2 } }, .{ &.{ 9, 9 }, &.{} }, .{ &.{ 0, 1 }, &.{ 1, 0 } } };
    var found: usize = 0;
    for (0..3000) |k| {
        var prompt: [48]u32 = undefined;
        for (&prompt) |*x| x.* = r.uintLessThan(u32, 4);
        const p = prompt[0..r.uintAtMost(usize, prompt.len)];
        const eos: []const u32 = if (k % 3 == 0) &.{ 0, 3 } else &.{0};
        const want = try Every.of(a, p, shapes[k % shapes.len], eos);
        try std.testing.expectEqualSlices([2]u32, want, try spansBetween(a, p, shapes[k % shapes.len], eos));
        found += want.len;
    }
    try std.testing.expect(found > 3000);
}
