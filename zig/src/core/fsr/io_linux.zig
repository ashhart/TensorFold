//! Several reads in flight on plain threads (Android's app sandbox blocks io_uring), all joined before the return.
const std = @import("std");
const reader = @import("reader.zig");
const finish = @import("io_macos.zig").finish;

/// Up to `inflight` threads, the caller among them, each take the next request until none is left or one fails.
pub fn group(comptime inflight: usize, files: anytype, requests: []const reader.Request, stats: *reader.Stats) !void {
    if (requests.len > @max(reader.batch_width, inflight)) return error.InvalidExpertComponents;
    for (requests) |request| {
        if (request.span.file >= files.len) return error.NoFile;
        if (request.span.length != request.destination.len or request.span.offset > std.math.maxInt(i64))
            return error.InvalidTensorSpan;
    }
    const Worker = struct {
        stats: reader.Stats = .{},
        failed_at: usize = std.math.maxInt(usize),
        failure: anyerror = error.ReadFailed,

        fn run(w: *@This(), all: @TypeOf(files), work: []const reader.Request, next: *std.atomic.Value(usize)) void {
            while (true) {
                const at = next.fetchAdd(1, .monotonic);
                if (at >= work.len) return;
                finish(all, work[at], 0, &w.stats) catch |err| {
                    w.failed_at = at;
                    w.failure = err;
                    return next.store(work.len, .monotonic);
                };
            }
        }
    };
    var next: std.atomic.Value(usize) = .init(0);
    var workers: [inflight]Worker = @splat(.{});
    var threads: [inflight]std.Thread = undefined;
    var started: usize = 1;
    // A thread the system refuses leaves fewer reads in flight, not another way of reading.
    while (started < @min(inflight, requests.len)) : (started += 1)
        threads[started] = std.Thread.spawn(.{}, Worker.run, .{ &workers[started], files, requests, &next }) catch break;
    workers[0].run(files, requests, &next);
    for (threads[1..started]) |thread| thread.join();
    var first = &workers[0];
    for (&workers) |*w| {
        stats.calls += w.stats.calls;
        stats.bytes += w.stats.bytes;
        if (w.failed_at < first.failed_at) first = w;
    }
    // Requests start in order, so the lowest one that fails has always run and its error is the one returned.
    if (first.failed_at < requests.len) return first.failure;
}
