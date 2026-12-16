//! copy_index.zig against drafts.copyDrafts and a linear skip scan: random parity, limits, refusals and OOM unwinds.
const std = @import("std");
const ci = @import("copy_index.zig");
const drafts = @import("drafts.zig");
const t = std.testing;

/// The skip rule by a linear scan: the latest earlier match of the last skip_len tokens, kept with enough after it.
fn skipLinear(hist: []const u32, out: []u32) ?usize {
    const n = hist.len;
    if (out.len == 0 or n < ci.skip_len + 1) return null;
    const suffix = hist[n - ci.skip_len ..];
    var end: usize = n - 1;
    while (end >= ci.skip_len) : (end -= 1) {
        if (!std.mem.eql(u32, hist[end - ci.skip_len .. end], suffix)) continue;
        if (n - end < ci.skip_min_continuation) return null;
        const k = @min(out.len, n - end);
        @memcpy(out[0..k], hist[end .. end + k]);
        return k;
    }
    return null;
}

fn expectSame(x: *const ci.Index, min: usize, width: usize) !void {
    var want: [16]u32 = @splat(0xdead);
    var got: [16]u32 = @splat(0xdead);
    const a = drafts.copyDrafts(x.history(), min, want[0..width]);
    const b = x.copy(min, got[0..width]);
    try t.expectEqual(a, b);
    try t.expectEqualSlices(u32, &want, &got);
    want = @splat(0xbeef);
    got = @splat(0xbeef);
    try t.expectEqual(skipLinear(x.history(), want[0..width]), x.skip(got[0..width]));
    try t.expectEqualSlices(u32, &want, &got);
}

test "copy index: random histories copy what the linear scan copies, token for token, after every token" {
    var prng = std.Random.DefaultPrng.init(0x8045);
    const rnd = prng.random();
    for (0..240) |round| {
        const alphabet = ([_]u32{ 1, 2, 3, 4, 16, 1 << 20 })[round % 6];
        const total = rnd.intRangeAtMost(usize, 1, 320);
        var x = try ci.Index.init(t.allocator, total);
        defer x.deinit(t.allocator);
        for (0..total) |_| {
            const tok = if (rnd.uintLessThan(u32, 8) == 0 and x.n > 12) x.history()[rnd.uintLessThan(usize, x.n - 12)] else rnd.uintLessThan(u32, alphabet);
            try x.append(tok);
            const min = rnd.uintAtMost(usize, 10);
            const width = ([_]usize{ 0, 1, 3, 7, 8, 16 })[rnd.uintLessThan(usize, 6)];
            try expectSame(&x, min, width);
        }
        for (0..11) |min| try expectSame(&x, min, 16);
    }
}

test "copy index: the skip rule takes a 10-token repeat with 6 tokens after it, and nothing shorter" {
    for ([_]struct { period: u32, want: ?usize }{ .{ .period = 5, .want = null }, .{ .period = 6, .want = 6 }, .{ .period = 7, .want = 7 } }) |c| {
        var x = try ci.Index.init(t.allocator, 64);
        defer x.deinit(t.allocator);
        try x.appendSlice(&.{ 1000, 1001 });
        for (0..40) |i| try x.append(@as(u32, @intCast(i)) % c.period);
        var out: [8]u32 = @splat(0);
        try t.expectEqual(c.want, x.skip(&out));
        if (c.want) |k| try t.expectEqualSlices(u32, x.history()[x.n - c.period ..][0..k], out[0..k]);
        try expectSame(&x, 1, 8);
    }
    const body = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
    for ([_]bool{ false, true }) |nine| {
        var x = try ci.Index.init(t.allocator, 64);
        defer x.deinit(t.allocator);
        try x.appendSlice(&.{ 1, 2 });
        try x.appendSlice(&body);
        try x.appendSlice(&.{ 100, 101, 102 });
        try x.appendSlice(if (nine) &([_]u32{77} ++ body[1..].*) else &body);
        var out: [8]u32 = @splat(0);
        try t.expectEqual(if (nine) null else @as(?usize, 8), x.skip(&out));
        if (!nine) try t.expectEqualSlices(u32, x.history()[12..20], &out);
        try expectSame(&x, 1, 8);
    }
}

test "copy index: limits are refused, a full index refuses whole batches and keeps its answers" {
    try t.expectError(error.IndexLimit, ci.Index.init(t.allocator, 0));
    try t.expectError(error.IndexLimit, ci.Index.init(t.allocator, ci.max_limit + 1));
    var x = try ci.Index.init(t.allocator, 24);
    defer x.deinit(t.allocator);
    try x.appendSlice(&.{ 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5 });
    var before: [8]u32 = undefined;
    const k = x.copy(2, &before);
    try t.expectError(error.IndexFull, x.appendSlice(&.{ 9, 9, 9, 9, 9 }));
    try t.expectEqual(@as(usize, 20), x.n);
    var after: [8]u32 = undefined;
    try t.expectEqual(k, x.copy(2, &after));
    try t.expectEqualSlices(u32, before[0..k], after[0..k]);
    try x.appendSlice(&.{ 1, 2, 3, 4 });
    try t.expectError(error.IndexFull, x.append(5));
    try t.expectEqual(@as(usize, 24), x.n);
    try expectSame(&x, 2, 8);
}

test "copy index: only opening allocates; appends and lookups run on what it reserved" {
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    const gpa = failing.allocator();
    var x = try ci.Index.init(gpa, 4096);
    defer x.deinit(gpa);
    failing.fail_index = failing.alloc_index;
    var prng = std.Random.DefaultPrng.init(7);
    for (0..4096) |_| {
        try x.append(prng.random().uintLessThan(u32, 3));
        try expectSame(&x, 1, 8);
    }
}

fn openAndFill(gpa: std.mem.Allocator, limit: usize) !void {
    var x = try ci.Index.init(gpa, limit);
    defer x.deinit(gpa);
    for (0..limit) |i| try x.append(@intCast(i % 5));
    var out: [8]u32 = undefined;
    try t.expect(x.copy(1, &out) > 0);
}

test "copy index: a refused allocation at any point while opening leaks nothing" {
    try t.checkAllAllocationFailures(t.allocator, openAndFill, .{@as(usize, 64)});
}

test "copy index: nothing on the decode path reaches it yet" {
    const generate = @embedFile("engine_generate.zig");
    const engine = @embedFile("engine.zig");
    try t.expect(std.mem.indexOf(u8, generate, "copy_index") == null);
    try t.expect(std.mem.indexOf(u8, engine, "copy_index") == null);
    try t.expect(std.mem.indexOf(u8, generate, "r.enc.setPipeline(r.lookup_pipe);") != null);
}
