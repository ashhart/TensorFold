//! Benchmarks rerank response ordering independently of model inference.
const std = @import("std");
const rank = @import("rank");
extern "c" fn clock_gettime(id: c_int, time: *std.os.linux.timespec) c_int;

fn cpuNs() !u64 {
    var time: std.os.linux.timespec = undefined;
    if (clock_gettime(2, &time) != 0) return error.ClockFailed;
    return @as(u64, @intCast(time.sec)) * std.time.ns_per_s + @as(u64, @intCast(time.nsec));
}

fn run(n: usize, ordered: bool) !void {
    const a = std.heap.page_allocator;
    const scored = try a.alloc(rank.Scored, n);
    defer a.free(scored);
    const results = try a.alloc(usize, n);
    defer a.free(results);
    var rng = std.Random.DefaultPrng.init(0xb0b0);
    for (scored, 0..) |*doc, i| {
        const s: f64 = @floatFromInt(if (ordered) (n - i) * 255 / n else rng.random().int(u8));
        doc.* = .{ .score = s / 255.0, .yes = 0, .no = 0 };
    }
    for (0..16) |_| rank.sort(scored, results);
    const repeats = 16_384 / n;
    const start = try cpuNs();
    for (0..repeats) |_| {
        @call(.never_inline, rank.sort, .{ scored, results });
        std.mem.doNotOptimizeAway(results.ptr);
    }
    const elapsed: f64 = @floatFromInt((try cpuNs()) - start);
    for (results[0 .. n - 1], results[1..]) |x, y| {
        if (scored[x].score < scored[y].score or (scored[x].score == scored[y].score and x >= y))
            return error.BadRank;
    }
    std.debug.print("{s} {d} {d} {d:.2} {x}\n", .{
        if (ordered) "ordered" else "mixed",                    n, repeats, elapsed / @as(f64, @floatFromInt(repeats)),
        std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(results)),
    });
}

pub fn main() !void {
    for ([_]usize{ 16, 128, 512, 2048 }) |n| {
        try run(n, false);
        try run(n, true);
    }
}
