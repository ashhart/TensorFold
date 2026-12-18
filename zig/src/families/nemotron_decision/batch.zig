//! Nemotron Decision's pass queue: one pass at a time; with batching on, a pass takes every waiting read that fits.
const std = @import("std");

/// Rows a batched pass may hold when the window is shorter.
pub const rows_default = 16384;
/// Jobs one pass takes at most.
pub const jobs_most = 256;
const model = @import("model.zig");
const readouts_most = model.readouts_most;
const candidates_most = model.candidates_most;

/// One pass's worth of a request: a group, its readouts' counts and labels, where its logits go.
pub const Job = struct {
    group: model.Group,
    counts: []const usize,
    labels: []const u32,
    out: []f32,
    rows: usize,
    done: bool = false,
    failed: bool = false,
};

pub const Queue = struct {
    io: std.Io,
    rows_most: usize, // 0: no batching, a pass is one job
    gpa: std.mem.Allocator = std.heap.page_allocator,
    mutex: std.Io.Mutex = .init,
    changed: std.Io.Condition = .init,
    busy: bool = false,
    waiting: std.ArrayList(*Job) = .empty,

    /// Runs `jobs` to completion: this thread runs passes while none is running, taking others' waiting jobs too.
    pub fn run(q: *Queue, jobs: []Job, ctx: anytype, comptime pass: fn (@TypeOf(ctx), []const *Job) error{Failed}!void) !void {
        q.mutex.lockUncancelable(q.io);
        defer q.mutex.unlock(q.io);
        // all or none: a queued job points into its request's memory, so a partial enqueue must not stay behind
        q.waiting.ensureUnusedCapacity(q.gpa, jobs.len) catch return error.Failed;
        for (jobs) |*j| q.waiting.appendAssumeCapacity(j);
        while (true) {
            var all = true;
            for (jobs) |j| if (!j.done) {
                all = false;
            };
            if (all) break;
            if (q.busy) {
                q.changed.waitUncancelable(q.io, &q.mutex);
                continue;
            }
            var taken: [jobs_most]*Job = undefined;
            const n = q.take(&taken);
            q.busy = true;
            q.mutex.unlock(q.io);
            const ok = if (pass(ctx, taken[0..n])) true else |_| false;
            q.mutex.lockUncancelable(q.io);
            q.busy = false;
            for (taken[0..n]) |j| {
                j.done = true;
                j.failed = !ok;
            }
            q.changed.broadcast(q.io);
        }
        for (jobs) |j| if (j.failed) return error.Failed;
    }

    pub fn deinit(q: *Queue) void {
        q.waiting.deinit(q.gpa);
    }

    /// The oldest waiting jobs that fit one pass (always at least one), removed from the queue.
    fn take(q: *Queue, out: []*Job) usize {
        var n: usize = 0;
        var rows: usize = 0;
        var readouts: usize = 0;
        var cands: usize = 0;
        var i: usize = 0;
        while (i < q.waiting.items.len and n < out.len) {
            const j = q.waiting.items[i];
            const r = j.counts.len;
            const c = j.labels.len;
            const fits = n == 0 or (q.rows_most > 0 and rows + j.rows <= q.rows_most and readouts + r <= readouts_most and cands + c <= candidates_most);
            if (!fits) break;
            out[n] = j;
            n += 1;
            rows += j.rows;
            readouts += r;
            cands += c;
            i += 1;
        }
        q.waiting.replaceRangeAssumeCapacity(0, n, &.{});
        return n;
    }
};

const Recorder = struct {
    sizes: [16]usize = @splat(0),
    passes: usize = 0,
    fail_rows: ?usize = null, // a pass holding a job of this many rows fails

    fn pass(r: *Recorder, js: []const *Job) error{Failed}!void {
        r.sizes[r.passes] = js.len;
        r.passes += 1;
        for (js) |j| if (r.fail_rows) |f| if (f == j.rows) return error.Failed;
        for (js) |j| @memset(j.out, @floatFromInt(j.rows));
    }
};

fn makeJobs(comptime rows: []const usize, out: *[rows.len]f32) [rows.len]Job {
    var js: [rows.len]Job = undefined;
    for (&js, rows, out) |*j, r, *o| j.* = .{ .group = .{ .trunk = &.{}, .branches = &.{} }, .counts = &.{1}, .labels = &.{0}, .out = o[0..1], .rows = r };
    return js;
}

test "queue: empty, one pass a job without batching, batches cut at the row cap, a job past it alone" {
    const t = std.testing;
    var q: Queue = .{ .io = t.io, .rows_most = 0, .gpa = t.allocator };
    defer q.deinit();
    var r: Recorder = .{};
    try q.run(&.{}, &r, Recorder.pass);
    try t.expectEqual(@as(usize, 0), r.passes);
    var out: [3]f32 = undefined;
    var a = makeJobs(&.{ 1, 2, 3 }, &out);
    try q.run(&a, &r, Recorder.pass);
    try t.expectEqualSlices(usize, &.{ 1, 1, 1 }, r.sizes[0..r.passes]);
    try t.expectEqualSlices(f32, &.{ 1, 2, 3 }, &out);
    q.rows_most = 100;
    r = .{};
    var out2: [5]f32 = undefined;
    var b = makeJobs(&.{ 40, 60, 1, 150, 5 }, &out2);
    try q.run(&b, &r, Recorder.pass);
    try t.expectEqualSlices(usize, &.{ 2, 1, 1, 1 }, r.sizes[0..r.passes]);
    try t.expectEqualSlices(f32, &.{ 40, 60, 1, 150, 5 }, &out2);
    try t.expectEqual(@as(usize, 0), q.waiting.items.len);
}

test "queue: a failing pass fails its own jobs, the rest answer, and the queue keeps serving" {
    const t = std.testing;
    var q: Queue = .{ .io = t.io, .rows_most = 0, .gpa = t.allocator };
    defer q.deinit();
    var r: Recorder = .{ .fail_rows = 2 };
    var out: [3]f32 = @splat(-1);
    var a = makeJobs(&.{ 1, 2, 3 }, &out);
    try t.expectError(error.Failed, q.run(&a, &r, Recorder.pass));
    try t.expect(!a[0].failed and a[1].failed and !a[2].failed);
    try t.expectEqualSlices(f32, &.{ 1, -1, 3 }, &out);
    try t.expect(!q.busy and q.waiting.items.len == 0);
    var out2: [1]f32 = undefined;
    var b = makeJobs(&.{4}, &out2);
    try q.run(&b, &r, Recorder.pass);
    try t.expectEqual(@as(f32, 4), out2[0]);
}

test "queue: an allocation failure while queueing leaves no job behind" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var q: Queue = .{ .io = t.io, .rows_most = 100, .gpa = failing.allocator() };
    defer q.deinit();
    var r: Recorder = .{};
    var out: [2]f32 = undefined;
    var a = makeJobs(&.{ 1, 2 }, &out);
    try t.expectError(error.Failed, q.run(&a, &r, Recorder.pass));
    try t.expectEqual(@as(usize, 0), q.waiting.items.len);
    try t.expectEqual(@as(usize, 0), r.passes);
}
