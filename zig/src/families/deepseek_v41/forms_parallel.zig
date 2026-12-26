//! Bounded CPU form batches; device reads and uploads stay on the caller's CUDA context.
const std = @import("std");
const forms = @import("forms.zig");
const prepare = @import("prepare.zig");
const buffers = @import("buffers.zig");
const sourceOf = @import("forms_inplace.zig").sourceOf;
pub const max_workers = 8;
pub const batch_bytes: usize = 64 << 20;

pub const Dense = struct {
    bytes: []const u8,
    shape: [3]usize,
    lanes: bool,

    pub fn build(d: Dense, a: std.mem.Allocator) ![]const u8 {
        const st = try prepare.strips(a, d.bytes, d.shape[0], d.shape[1], d.shape[2]);
        return if (d.lanes) try prepare.lanes(a, st, d.shape[0], d.shape[2] / 8) else st;
    }
};

const Job = struct {
    arena: std.heap.ArenaAllocator,
    dense: ?Dense = null,
    bytes: ?[]const u8 = null,
    failure: ?anyerror = null,

    fn run(j: *Job) void {
        j.bytes = j.dense.?.build(j.arena.allocator()) catch |err| {
            j.failure = err;
            return;
        };
    }
};

/// Persistent forms in plan order, a bounded batch at a time: every snapshot in a batch precedes its uploads.
pub const Batches = struct {
    gpa: std.mem.Allocator,
    src: *const forms.Source,
    plan: *const buffers.Plan,
    at: usize = 0,
    snapshots: ?std.heap.ArenaAllocator = null,
    jobs: [max_workers]Job = undefined,
    roles: [max_workers][]const u8 = undefined,
    count: usize = 0,
    taken: usize = 0,

    pub fn init(gpa: std.mem.Allocator, src: *const forms.Source, p: *const buffers.Plan) Batches {
        return .{ .gpa = gpa, .src = src, .plan = p };
    }

    /// The next role and its bytes, valid until the following call; null (all memory released) after the last.
    pub fn next(it: *Batches) !?struct { []const u8, []const u8 } {
        while (it.taken == it.count) {
            it.release();
            if (it.at == it.plan.sizes.count()) return null;
            try it.fill();
        }
        defer it.taken += 1;
        return .{ it.roles[it.taken], it.jobs[it.taken].bytes.? };
    }

    pub fn deinit(it: *Batches) void {
        it.release();
    }

    fn release(it: *Batches) void {
        for (it.jobs[0..it.count]) |*j| j.arena.deinit();
        if (it.snapshots) |*s| s.deinit();
        it.snapshots = null;
        it.count = 0;
        it.taken = 0;
    }

    /// Downloads on the caller's thread, then converts the batch's dense forms on joined workers.
    fn fill(it: *Batches) !void {
        it.snapshots = std.heap.ArenaAllocator.init(it.gpa);
        const a = it.snapshots.?.allocator();
        var held: usize = 0;
        while (it.at < it.plan.sizes.count() and it.count < max_workers) : (it.at += 1) {
            const role = it.plan.sizes.keys()[it.at];
            if (buffers.scopeOf(role) != .persistent) continue;
            var job: Job = .{ .arena = std.heap.ArenaAllocator.init(std.heap.page_allocator) };
            errdefer job.arena.deinit();
            if (sourceOf(role)) |name| {
                const tr = try std.fmt.allocPrint(a, "{s}.trellis", .{name});
                const len = (it.src.weights.get(tr) orelse return error.MissingWeight).len;
                if (it.count > 0 and len > batch_bytes -| held) break;
                const raw = try it.src.download(a, tr);
                held += len;
                job.dense = .{ .bytes = raw, .shape = try it.src.trellis(name), .lanes = std.mem.endsWith(u8, role, ".lanes") };
            } else {
                job.bytes = (try forms.build(a, it.src, role)) orelse {
                    job.arena.deinit();
                    continue;
                };
            }
            it.jobs[it.count] = job;
            it.roles[it.count] = role;
            it.count += 1;
        }
        try buildJobs(it.jobs[0..it.count]);
    }
};

fn buildJobs(jobs: []Job) !void {
    var threads: [max_workers]?std.Thread = @splat(null);
    for (jobs, 0..) |*j, i| if (j.dense != null) {
        if (jobs.len == 1) j.run() else {
            threads[i] = std.Thread.spawn(.{}, Job.run, .{j}) catch null;
            if (threads[i] == null) j.run();
        }
    };
    for (threads[0..jobs.len]) |thread| if (thread) |t| t.join();
    for (jobs) |j| if (j.failure) |err| return err;
}

test "parallel forms: eight CPU conversions equal serial bytes and leave inputs unchanged" {
    const t = std.testing;
    var raw: [8][1024]u8 = undefined;
    for (&raw, 0..) |*r, k| for (r, 0..) |*b, i| {
        b.* = @truncate(i *% 37 +% k);
    };
    const before = raw;
    var jobs: [max_workers]Job = undefined;
    for (&jobs, 0..) |*j, i| j.* = .{
        .arena = std.heap.ArenaAllocator.init(std.heap.page_allocator),
        .dense = .{ .bytes = &raw[i], .shape = .{ 2, 8, 32 }, .lanes = i % 2 == 0 },
    };
    defer for (&jobs) |*j| j.arena.deinit();
    try buildJobs(&jobs);
    for (jobs) |j| {
        var serial = std.heap.ArenaAllocator.init(t.allocator);
        defer serial.deinit();
        try t.expectEqualSlices(u8, try j.dense.?.build(serial.allocator()), j.bytes.?);
    }
    try t.expectEqualSlices(u8, std.mem.asBytes(&before), std.mem.asBytes(&raw));
}

test "parallel forms: an invalid conversion joins every other worker before returning" {
    var raw: [1024]u8 = @splat(0);
    var jobs: [2]Job = .{
        .{ .arena = std.heap.ArenaAllocator.init(std.heap.page_allocator), .dense = .{ .bytes = &raw, .shape = .{ 2, 8, 32 }, .lanes = true } },
        .{ .arena = std.heap.ArenaAllocator.init(std.heap.page_allocator), .dense = .{ .bytes = &raw, .shape = .{ 2, 8, 24 }, .lanes = false } },
    };
    defer for (&jobs) |*j| j.arena.deinit();
    if (buildJobs(&jobs)) |_| return error.ExpectedFailure else |_| {}
    try std.testing.expect(jobs[0].bytes != null);
    try std.testing.expect(jobs[1].failure != null);
}

test "parallel forms: caller snapshots and in-place uploads match the serial builder" {
    const t = std.testing;
    const mock = @import("load_mock.zig");
    var driver = mock.init();
    @import("cuda").download_stage.forget();
    defer @import("cuda").download_stage.closeDriver(&driver);
    var weights: @import("cuda_weights.zig").Weights = .{ .gpa = t.allocator };
    defer weights.map.deinit(t.allocator);
    const names = [_][]const u8{ "first.trellis", "second.trellis" };
    for (names, 1..) |name, i| {
        for (&mock.memory[i], 0..) |*b, j| b.* = @truncate(i *% 19 +% j *% 31);
        try weights.map.put(t.allocator, name, .{ .ptr = i * 256, .len = 1024, .kind = .i16, .sha256 = @splat(0), .rank = 3, .shape = .{ 2, 8, 32, 1 } });
    }
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var plan: buffers.Plan = .{ .a = a };
    for ([_][]const u8{ "s.first.lanes", "s.second.T", "s.state", "w.temporary" }) |role| try plan.sizes.put(a, role, 1024);
    const source: forms.Source = .{ .d = &driver, .weights = &weights, .plan = undefined };
    const one = (try forms.build(a, &source, "s.first.lanes")).?;
    const two = (try forms.build(a, &source, "s.second.T")).?;
    var it = Batches.init(t.allocator, &source, &plan);
    defer it.deinit();
    var calls: usize = 0;
    while (try it.next()) |form| {
        const role, const bytes = form;
        const i: usize = if (std.mem.eql(u8, role, "s.first.lanes")) 1 else 2;
        @memcpy(&mock.memory[i], bytes);
        calls += 1;
    }
    try t.expectEqual(@as(usize, 2), calls);
    try t.expectEqualSlices(u8, one, &mock.memory[1]);
    try t.expectEqualSlices(u8, two, &mock.memory[2]);
}

test "parallel forms: batches past eight workers keep plan order and the serial bytes" {
    const t = std.testing;
    const mock = @import("load_mock.zig");
    var driver = mock.init();
    @import("cuda").download_stage.forget();
    defer @import("cuda").download_stage.closeDriver(&driver);
    var weights: @import("cuda_weights.zig").Weights = .{ .gpa = t.allocator };
    defer weights.map.deinit(t.allocator);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var plan: buffers.Plan = .{ .a = a };
    var expected: std.ArrayList([]const u8) = .empty;
    const source: forms.Source = .{ .d = &driver, .weights = &weights, .plan = undefined };
    for (1..13) |i| {
        const name = try std.fmt.allocPrint(a, "w{d}", .{i});
        for (&mock.memory[i], 0..) |*b, j| b.* = @truncate(i *% 23 +% j *% 7);
        const shape: [4]usize = .{ 2, 8, 32, 1 };
        try weights.map.put(t.allocator, try std.fmt.allocPrint(a, "{s}.trellis", .{name}), .{ .ptr = i * 256, .len = 1024, .kind = .i16, .sha256 = @splat(0), .rank = 3, .shape = shape });
        try plan.sizes.put(a, try std.fmt.allocPrint(a, "s.{s}.{s}", .{ name, if (i % 3 == 0) "T" else "lanes" }), 1024);
        if (i % 4 == 0) try plan.sizes.put(a, try std.fmt.allocPrint(a, "w.scratch{d}", .{i}), 64);
    }
    for (plan.sizes.keys()) |role| if (buffers.scopeOf(role) == .persistent) {
        if (try forms.build(a, &source, role)) |bytes| try expected.append(a, bytes);
    };
    var it = Batches.init(t.allocator, &source, &plan);
    defer it.deinit();
    var k: usize = 0;
    while (try it.next()) |form| : (k += 1) {
        const role, const bytes = form;
        try t.expect(buffers.scopeOf(role) == .persistent);
        try t.expectEqualSlices(u8, expected.items[k], bytes);
    }
    try t.expectEqual(@as(usize, 12), k);
    try t.expect(it.snapshots == null);
    try t.expect((try it.next()) == null);
}
