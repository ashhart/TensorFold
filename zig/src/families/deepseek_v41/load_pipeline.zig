//! Two owned host images: build the next while the caller uploads the current one.
const std = @import("std");

/// `build(index)` returns an owned T with `deinit()`; uploads borrow it only until they return.
pub fn run(comptime T: type, context: anytype, count: usize, parallel: bool) !void {
    const Job = struct {
        context: @TypeOf(context),
        index: usize = 0,
        value: ?T = null,
        failure: ?anyerror = null,
        thread: ?std.Thread = null,

        fn build(j: *@This()) void {
            j.value = j.context.build(j.index) catch |err| {
                j.failure = err;
                return;
            };
        }
        fn join(j: *@This()) void {
            if (j.thread) |thread| thread.join();
            j.thread = null;
        }
        fn drop(j: *@This()) void {
            if (j.value) |*v| v.deinit();
            j.value = null;
        }
    };
    var jobs = [_]Job{ .{ .context = context }, .{ .context = context } };
    defer for (&jobs) |*j| {
        j.join();
        j.drop();
    };
    if (count == 0) return;
    jobs[0].build();
    for (0..count) |i| {
        const current = &jobs[i % 2];
        current.join();
        if (current.failure) |err| return err;
        if (i + 1 < count) {
            const next = &jobs[(i + 1) % 2];
            next.* = .{ .context = context, .index = i + 1 };
            if (parallel) next.thread = std.Thread.spawn(.{}, Job.build, .{next}) catch null;
            if (next.thread == null) next.build();
        }
        try context.upload(i, &current.value.?);
        current.drop();
    }
}
