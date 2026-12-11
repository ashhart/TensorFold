//! Data-parallel loops for CPU mirrors and references in FITQ CUDA contract tests (contiguous ranges over CPUs).
const std = @import("std");

/// Upper bound on worker threads.
pub const most = 16;

/// Worker threads to use: min(CPUs in affinity set, most).
pub fn threads() usize {
    const cpus = std.Thread.getCpuCount() catch 1;
    return @max(1, @min(cpus, most));
}

/// Calls body(ctx, lo, hi) over [0, n) in at most threads() contiguous, non-overlapping ranges.
pub fn ranges(n: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize, usize) void) void {
    const t = @min(threads(), n);
    if (t <= 1) return body(ctx, 0, n);
    var pool: [most]std.Thread = undefined;
    var started: usize = 0;
    const chunk = (n + t - 1) / t;
    var lo: usize = 0;
    while (lo + chunk < n) : (lo += chunk) {
        pool[started] = std.Thread.spawn(.{}, body, .{ ctx, lo, lo + chunk }) catch {
            body(ctx, lo, lo + chunk);
            continue;
        };
        started += 1;
    }
    body(ctx, lo, n);
    for (pool[0..started]) |th| th.join();
}

test "ranges: every index once" {
    const Ctx = struct {
        hits: []u8,
        fn body(c: @This(), lo: usize, hi: usize) void {
            for (lo..hi) |i| c.hits[i] += 1;
        }
    };
    var hits: [1000]u8 = undefined;
    for ([_]usize{ 0, 1, 2, 7, 999, 1000 }) |n| {
        @memset(&hits, 0);
        ranges(n, Ctx{ .hits = hits[0..n] }, Ctx.body);
        for (hits[0..n]) |h| try std.testing.expectEqual(@as(u8, 1), h);
    }
}
