//! fill.suffixCandidates' single pass is output-identical to the per-length rescans it replaced.
const std = @import("std");
const fill = @import("fill.zig");

const gpa = std.testing.allocator;

/// The pre-rewrite algorithm: every length n re-walks the whole context.
fn referenceCandidates(a: std.mem.Allocator, context: []const u32, longest: usize, shortest: usize, span: usize, most: usize) ![]fill.Proposal {
    var out: std.ArrayList(fill.Proposal) = .empty;
    errdefer {
        for (out.items) |p| a.free(p.tokens);
        out.deinit(a);
    }
    if (context.len < shortest + 1 or shortest == 0) return out.toOwnedSlice(a);
    var n = @min(longest, context.len - 1);
    while (n >= shortest and out.items.len < most) : (n -= 1) {
        const tail = context[context.len - n ..];
        var i = context.len - n;
        while (i > 0 and out.items.len < most) {
            i -= 1;
            if (!std.mem.eql(u32, context[i .. i + n], tail)) continue;
            const next = context[i + n .. @min(i + n + span, context.len)];
            if (refSeen(out.items, next)) continue;
            try out.append(a, .{ .tokens = try a.dupe(u32, next), .weight = @floatFromInt(n) });
        }
    }
    return out.toOwnedSlice(a);
}

fn refSeen(have: []const fill.Proposal, next: []const u32) bool {
    for (have) |p| if (std.mem.eql(u32, p.tokens, next)) return true;
    return false;
}

fn expectSame(context: []const u32, longest: usize, shortest: usize, span: usize, most: usize) !void {
    const got = try fill.suffixCandidates(gpa, context, longest, shortest, span, most);
    defer fill.freeProposals(gpa, got);
    const want = try referenceCandidates(gpa, context, longest, shortest, span, most);
    defer fill.freeProposals(gpa, want);
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try std.testing.expectEqualSlices(u32, w.tokens, g.tokens);
        try std.testing.expectEqual(w.weight, g.weight);
        try std.testing.expectEqual(w.recalled, g.recalled);
    }
}

fn periodic(a: std.mem.Allocator, period: []const u32, len: usize) ![]u32 {
    const out = try a.alloc(u32, len);
    for (out, 0..) |*t, i| t.* = period[i % period.len];
    return out;
}

test "suffix candidates stop at the cap on long short-period loops" {
    const pattern = [_]u32{ 1, 2, 3, 4 };
    for (1..5) |period| {
        const ctx = try periodic(gpa, pattern[0..period], 65536);
        defer gpa.free(ctx);
        // Eight nearby matches fit; indexing the entire loop does not.
        var buffer: [4096]u8 = undefined;
        var fixed = std.heap.FixedBufferAllocator.init(&buffer);
        const got = try fill.suffixCandidates(fixed.allocator(), ctx, 16, 4, 32, 8);
        defer fill.freeProposals(fixed.allocator(), got);
        try std.testing.expectEqual(8, got.len);
        for (got, 1..) |p, i| try std.testing.expectEqualSlices(u32, ctx[ctx.len - i * period ..], p.tokens);
    }
}

fn checkSuffixAllocations(a: std.mem.Allocator) !void {
    const ctx: [64]u32 = @splat(1);
    const got = try fill.suffixCandidates(a, &ctx, 16, 4, 32, 8);
    defer fill.freeProposals(a, got);
    try std.testing.expectEqual(8, got.len);
}

test "suffix candidates clean up on allocation failure" {
    try std.testing.checkAllAllocationFailures(gpa, checkSuffixAllocations, .{});
}

test "suffix candidates match the per-length rescan on periodic contexts" {
    const periods = [_][]const u32{ &.{1}, &.{ 7, 3 }, &.{ 5, 5, 9, 2 }, &.{ 1, 2, 3, 4, 5, 6, 7 } };
    for (periods) |p| {
        for ([_]usize{ 8, 33, 200, 1025 }) |len| {
            const ctx = try periodic(gpa, p, len);
            defer gpa.free(ctx);
            for ([_]usize{ 16, 4, 2 }) |longest| {
                for ([_]usize{ 4, 2, 1 }) |shortest| {
                    if (shortest > longest) continue;
                    for ([_]usize{ 4, 64 }) |span| {
                        for ([_]usize{ 8, 3, 1 }) |most| {
                            try expectSame(ctx, longest, shortest, span, most);
                        }
                    }
                }
            }
        }
    }
}

test "suffix candidates match the per-length rescan on seeded contexts" {
    var rng = std.Random.DefaultPrng.init(0x9e3779b97f4a7c15);
    var case: usize = 0;
    while (case < 400) : (case += 1) {
        const r = rng.random();
        const len = 1 + r.uintLessThan(usize, 300);
        const vocab = 1 + r.uintLessThan(u32, 17);
        const ctx = try gpa.alloc(u32, len);
        defer gpa.free(ctx);
        for (ctx) |*t| t.* = r.uintLessThan(u32, vocab);
        const shortest = 1 + r.uintLessThan(usize, 8);
        const longest = shortest + r.uintLessThan(usize, 16);
        try expectSame(ctx, longest, shortest, 1 + r.uintLessThan(usize, 40), 1 + r.uintLessThan(usize, 12));
    }
}

test "suffix candidates boundaries and caps match" {
    // empty tails, exact-boundary lengths, cap mid-scan, span past the end
    for ([_]usize{ 0, 1, 2, 4, 9 }) |len| {
        const ctx = try periodic(gpa, &.{ 2, 7 }, len);
        defer gpa.free(ctx);
        for ([_]usize{ 0, 1, 2, 4, 16 }) |shortest| {
            for ([_]usize{ 1, 4, 16, 64 }) |longest| {
                for ([_]usize{ 0, 1, 8 }) |most| {
                    try expectSame(ctx, longest, shortest, 8, most);
                }
            }
        }
    }
    // the same continuation reached by two lengths is emitted once, at the longer weight
    const ctx = [_]u32{ 9, 1, 2, 9, 1, 2, 9, 1, 2 };
    try expectSame(&ctx, 4, 1, 4, 8);
    // overlapping matches near the tail's own start
    const ctx2 = [_]u32{ 3, 3, 3, 3, 3, 3 };
    try expectSame(&ctx2, 5, 1, 3, 8);
    // `most` cuts a length's scan exactly as the rescan did
    const ctx3 = [_]u32{ 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2 };
    for (0..9) |most| try expectSame(&ctx3, 6, 2, 2, most);
}
