//! A fixed pool of worker threads for the CPU forward's operations; tasks own disjoint outputs, so any order serves.
const std = @import("std");
const builtin = @import("builtin");

pub const Task = *const fn (ctx: *anyopaque, index: usize, worker: usize) void;

pub const Pool = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    threads: []std.Thread,
    /// The current job, or a wrap while the caller waits for every worker to pass it before generations repeat.
    generation: std.atomic.Value(u32) = .init(0),
    /// The next index to claim, tagged with its job's generation (stored after the job): an old claim is void.
    next: std.atomic.Value(u64) = .init(0),
    /// Workers yet to pass the current wrap.
    unwrapped: std.atomic.Value(u32) = .init(0),
    /// The wrap the next barrier publishes (caller only): never the last one, which a worker may still hold.
    wrap: u32 = wrap_a,
    pending: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    task: Task = undefined,
    ctx: *anyopaque = undefined,
    count: std.atomic.Value(usize) = .init(0), // a worker leaving the last job may still read it
    cpus: if (builtin.os.tag == .linux) [max_workers]usize else void = if (builtin.os.tag == .linux) @splat(0) else {},
    cpu_count: if (builtin.os.tag == .linux) usize else void = if (builtin.os.tag == .linux) 0 else {},

    /// The caller plus `threads` workers (the host's logical CPUs less one when null, at least one worker).
    pub fn init(gpa: std.mem.Allocator, io: std.Io, threads: ?usize) !*Pool {
        const p = try gpa.create(Pool);
        errdefer gpa.destroy(p);
        const cpus = std.Thread.getCpuCount() catch 2;
        const n = threads orelse @max(1, @min(cpus, max_workers) - 1);
        p.* = .{ .gpa = gpa, .io = io, .threads = try gpa.alloc(std.Thread, n) };
        errdefer gpa.free(p.threads);
        if (comptime builtin.os.tag == .linux) {
            var mask: std.os.linux.cpu_set_t = @splat(0);
            if (std.os.linux.errno(std.os.linux.sched_getaffinity(0, @sizeOf(std.os.linux.cpu_set_t), &mask)) == .SUCCESS) {
                p.cpu_count = extractPhysicalFirstCpus(&mask, &p.cpus);
            }
        }
        var spawned: usize = 0;
        errdefer p.shutdown(spawned);
        for (p.threads, 1..) |*t, worker| {
            t.* = try std.Thread.spawn(.{}, serve, .{ p, worker });
            spawned += 1;
        }
        return p;
    }

    pub fn deinit(p: *Pool) void {
        p.shutdown(p.threads.len);
        p.gpa.free(p.threads);
        p.gpa.destroy(p);
    }

    /// Threads working together on one job, the caller included.
    pub fn workers(p: *const Pool) usize {
        return p.threads.len + 1;
    }

    fn shutdown(p: *Pool, spawned: usize) void {
        p.stop.store(true, .release);
        p.generation.store(p.wrap, .release); // like a wrap, a value no worker holds, so none sleeps through it
        p.io.futexWake(u32, &p.generation.raw, std.math.maxInt(u32));
        for (p.threads[0..spawned]) |t| t.join();
    }

    /// Run `task` for every index in [0, count), the caller working beside the threads; returns once all are done.
    pub fn run(p: *Pool, ctx: *anyopaque, task: Task, count: usize) void {
        if (count == 0) return;
        if (count == 1 or p.threads.len == 0) {
            for (0..count) |i| task(ctx, i, 0);
            return;
        }
        p.next.store(closed, .release); // a worker leaving the last job claims nothing while the job changes
        var gen = p.generation.load(.acquire) +% 1;
        if (gen == wrap_b) {
            // once per 2^32 - 2 jobs: no worker may keep a generation the jobs are about to reuse
            p.unwrapped.store(@intCast(p.threads.len), .release);
            p.publish(p.wrap);
            waitZero(p, &p.unwrapped);
            p.wrap = if (p.wrap == wrap_a) wrap_b else wrap_a;
            gen = 0;
        }
        p.task = task;
        p.ctx = ctx;
        p.count.store(count, .release); // a worker still reading it holds a stale `next` and fails its claim
        p.pending.store(@intCast(count), .release);
        p.next.store(@as(u64, gen) << 32, .release);
        if (builtin.is_test) if (before_publish) |hook| hook(p, gen);
        p.publish(gen);
        p.work(0, gen);
        waitZero(p, &p.pending);
    }

    fn publish(p: *Pool, gen: u32) void {
        p.generation.store(gen, .release);
        p.io.futexWake(u32, &p.generation.raw, std.math.maxInt(u32));
    }

    fn waitZero(p: *Pool, v: *std.atomic.Value(u32)) void {
        var spins: usize = 0;
        while (true) {
            const left = v.load(.acquire);
            if (left == 0) return;
            if (spins < spin_limit) {
                spins += 1;
                std.atomic.spinLoopHint();
            } else p.io.futexWaitUncancelable(u32, &v.raw, left);
        }
    }

    /// Claims indices of job `gen` until they run out; a claim from another job is never taken.
    fn work(p: *Pool, worker: usize, gen: u32) void {
        while (true) {
            var claim = p.next.load(.acquire);
            while (true) {
                if (@as(u32, @intCast(claim >> 32)) != gen) return;
                if ((claim & 0xffff_ffff) >= p.count.load(.acquire)) return;
                claim = p.next.cmpxchgWeak(claim, claim + 1, .acq_rel, .acquire) orelse break;
            }
            p.task(p.ctx, @intCast(claim & 0xffff_ffff), worker);
            if (p.pending.fetchSub(1, .acq_rel) == 1) p.io.futexWake(u32, &p.pending.raw, 1);
        }
    }

    fn serve(p: *Pool, worker: usize) void {
        if (comptime builtin.os.tag == .linux) {
            if (worker < p.cpu_count) pinSingleCpu(p.cpus[worker]);
        }
        var seen: u32 = 0;
        while (true) {
            var spins: usize = 0;
            // the job is the generation read before the stop check, so a later shutdown's store wakes the worker
            var gen = p.generation.load(.acquire);
            while (gen == seen) {
                if (p.stop.load(.acquire)) return;
                if (spins < spin_limit) {
                    spins += 1;
                    std.atomic.spinLoopHint();
                } else {
                    if (builtin.is_test) if (before_sleep) |hook| hook(p, seen);
                    p.io.futexWaitUncancelable(u32, &p.generation.raw, seen);
                }
                gen = p.generation.load(.acquire);
            }
            if (p.stop.load(.acquire)) return;
            if (builtin.is_test) if (after_stop_check) |hook| hook(p, gen);
            seen = gen;
            if (gen >= wrap_b) {
                if (p.unwrapped.fetchSub(1, .acq_rel) == 1) p.io.futexWake(u32, &p.unwrapped.raw, 1);
            } else p.work(worker, gen);
        }
    }
};

/// Reorder `cpus` so primary physical cores come before SMT siblings.
pub fn orderPhysicalFirst(cpus: []const usize, primary_sibling: []const usize, out: []usize) usize {
    const n = @min(cpus.len, primary_sibling.len);
    var count: usize = 0;
    for (0..n) |i| {
        if (count >= out.len) return count;
        if (primary_sibling[i] == cpus[i]) {
            out[count] = cpus[i];
            count += 1;
        }
    }
    for (0..n) |i| {
        if (count >= out.len) return count;
        if (primary_sibling[i] != cpus[i]) {
            out[count] = cpus[i];
            count += 1;
        }
    }
    return count;
}

fn firstSiblingCpu(cpu: usize) usize {
    if (comptime builtin.os.tag != .linux) return cpu;
    var pbuf: [96]u8 = undefined;
    var vbuf: [64]u8 = undefined;
    const s = std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{cpu}) catch return cpu;
    pbuf[s.len] = 0;
    const fd_rc = std.os.linux.open(@ptrCast(&pbuf), .{ .ACCMODE = .RDONLY }, 0);
    if (std.os.linux.errno(fd_rc) != .SUCCESS) return cpu;
    const fd: std.os.linux.fd_t = @intCast(fd_rc);
    const n_rc = std.os.linux.read(fd, &vbuf, vbuf.len);
    _ = std.os.linux.close(fd);
    if (std.os.linux.errno(n_rc) != .SUCCESS or n_rc == 0) return cpu;
    var i: usize = 0;
    while (i < n_rc and (vbuf[i] < '0' or vbuf[i] > '9')) : (i += 1) {}
    if (i >= n_rc) return cpu;
    var first: usize = 0;
    while (i < n_rc and vbuf[i] >= '0' and vbuf[i] <= '9') : (i += 1) first = first *| 10 +| (vbuf[i] - '0');
    return first;
}

/// Extracts allowed Linux CPUs ordered with primary physical cores ahead of SMT siblings.
pub fn extractPhysicalFirstCpus(words: []const usize, out: []usize) usize {
    var raw: [128]usize = undefined;
    var n: usize = 0;
    const bits = @bitSizeOf(usize);
    for (words, 0..) |word_init, wi| {
        var w = word_init;
        while (w != 0 and n < raw.len) {
            raw[n] = wi * bits + @ctz(w);
            n += 1;
            w &= w - 1;
        }
    }
    var prim: [128]usize = undefined;
    for (0..n) |i| prim[i] = firstSiblingCpu(raw[i]);
    return orderPhysicalFirst(raw[0..n], prim[0..n], out);
}

/// Pins the calling Linux thread to a single logical CPU index.
pub fn pinSingleCpu(cpu: usize) void {
    if (comptime builtin.os.tag != .linux) return;
    const bits = @bitSizeOf(usize);
    var set: std.os.linux.cpu_set_t = @splat(0);
    if (cpu >= set.len * bits) return;
    set[cpu / bits] = @as(usize, 1) << @intCast(cpu % bits);
    std.os.linux.sched_setaffinity(0, &set) catch {};
}

const max_workers = 64;
/// Two wraps taken in turn, never by a job: a worker may still hold the last wrap, never the next one.
const wrap_a = std.math.maxInt(u32);
const wrap_b = wrap_a - 1;
/// `next` between jobs: no generation's claim matches it.
const closed = std.math.maxInt(u64);
/// Tests only: runs in a worker between its stop check and the generation it read before.
var after_stop_check: ?*const fn (p: *Pool, gen: u32) void = null;
/// Tests only: runs in the caller after `next` opens job `gen` and before the workers are told of it.
var before_publish: ?*const fn (p: *Pool, gen: u32) void = null;
/// Tests only: runs in a worker that found no new generation after `seen` and is about to sleep on it.
var before_sleep: ?*const fn (p: *Pool, seen: u32) void = null;
/// Iterations a thread spins on a change before it sleeps on the futex: short enough to idle cheaply between tokens.
const spin_limit = 20_000;

test "every index runs once, on any worker, the caller returns after the last, and back-to-back jobs never mix" {
    const gpa = std.testing.allocator;
    const Counts = struct {
        hits: [1000]std.atomic.Value(u32) = @splat(.init(0)),
        fn task(ctx: *anyopaque, index: usize, worker: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = worker;
            _ = self.hits[index].fetchAdd(1, .monotonic);
        }
    };
    var counts: Counts = .{};
    const pool = try Pool.init(gpa, std.testing.io, 3);
    defer pool.deinit();
    for (0..5) |_| {
        pool.run(&counts, Counts.task, 1000);
        pool.run(&counts, Counts.task, 1);
    }
    for (counts.hits, 0..) |h, i| try std.testing.expectEqual(@as(u32, if (i == 0) 10 else 5), h.load(.monotonic));
    var small: Counts = .{};
    for (0..4000) |_| pool.run(&small, Counts.task, 5);
    for (small.hits[0..5]) |h| try std.testing.expectEqual(@as(u32, 4000), h.load(.monotonic));
    for (small.hits[5..]) |h| try std.testing.expectEqual(@as(u32, 0), h.load(.monotonic));
}

/// Past 5 s, wakes a worker the shutdown left asleep and a caller left waiting, so a regression fails, not hangs.
const Watchdog = struct {
    p: *Pool,
    done: std.atomic.Value(bool) = .init(false),
    rescued: bool = false,

    fn run(w: *Watchdog) void {
        var waited: usize = 0;
        while (!w.done.load(.acquire)) : (waited += 1) {
            std.Io.sleep(w.p.io, .fromMilliseconds(1), .awake) catch {};
            if (waited < 5000) continue;
            w.rescued = true;
            _ = w.p.generation.fetchAdd(1, .release);
            w.p.io.futexWake(u32, &w.p.generation.raw, std.math.maxInt(u32));
            for ([_]*std.atomic.Value(u32){ &w.p.pending, &w.p.unwrapped }) |v| {
                v.store(0, .release);
                w.p.io.futexWake(u32, &v.raw, 1);
            }
        }
    }
};

test "a shutdown between a worker's stop check and its job still ends the worker" {
    const Hold = struct {
        var entered: std.atomic.Value(u32) = .init(0);
        /// Holds the worker until a shutdown moves past job `gen`, read before the caller knew of the hold.
        fn hook(p: *Pool, gen: u32) void {
            if (entered.swap(1, .acq_rel) != 0) return;
            p.io.futexWake(u32, &entered.raw, 1);
            while (p.generation.load(.acquire) == gen) p.io.futexWaitUncancelable(u32, &p.generation.raw, gen);
        }
        fn task(_: *anyopaque, _: usize, _: usize) void {}
    };
    const gpa = std.testing.allocator;
    after_stop_check = Hold.hook;
    defer after_stop_check = null;
    const p = try Pool.init(gpa, std.testing.io, 1);
    var unit: u8 = 0;
    p.run(&unit, Hold.task, 5); // the caller runs every index while the worker is held
    while (Hold.entered.load(.acquire) == 0) p.io.futexWaitUncancelable(u32, &Hold.entered.raw, 0);
    var watch: Watchdog = .{ .p = p };
    const dog = try std.Thread.spawn(.{}, Watchdog.run, .{&watch});
    // a worker that read the generation after its stop check would take this store as its job and sleep for good
    p.shutdown(p.threads.len);
    watch.done.store(true, .release);
    dog.join();
    gpa.free(p.threads);
    gpa.destroy(p);
    try std.testing.expect(!watch.rescued);
}

test "pools started, given a small job and shut down at once, always shut down" {
    const gpa = std.testing.allocator;
    const Hits = struct {
        hits: [5]std.atomic.Value(u32) = @splat(.init(0)),
        fn task(ctx: *anyopaque, index: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.hits[index].fetchAdd(1, .monotonic);
        }
    };
    for (0..500) |_| {
        var hits: Hits = .{};
        const pool = try Pool.init(gpa, std.testing.io, 3);
        pool.run(&hits, Hits.task, 5);
        pool.deinit();
        for (hits.hits) |h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
    }
}

test "jobs carry on across the generation's wrap, every worker passing it" {
    const gpa = std.testing.allocator;
    const Sum = struct {
        total: std.atomic.Value(usize) = .init(0),
        fn task(ctx: *anyopaque, index: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.total.fetchAdd(index + 1, .monotonic);
        }
    };
    var sum: Sum = .{};
    const pool = try Pool.init(gpa, std.testing.io, 2);
    defer pool.deinit();
    for (0..3) |_| { // both wraps, then the first again
        pool.generation.store(wrap_b - 2, .release); // as if the caller had run the rest of the cycle
        for (0..3) |_| pool.run(&sum, Sum.task, 100);
    }
    try std.testing.expectEqual(@as(usize, 9 * 5050), sum.total.load(.monotonic));
}

test "a worker held from job 1 across the generation's wrap never runs a job twice or leaves one unfinished" {
    const Stale = struct {
        hits: [5]std.atomic.Value(u32) = @splat(.init(0)),
        /// 1 while the worker is held at job 1, 2 once it goes on.
        var held: std.atomic.Value(u32) = .init(0);
        var reopened: std.atomic.Value(bool) = .init(false);
        var back: std.atomic.Value(bool) = .init(false);
        fn task(ctx: *anyopaque, index: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.hits[index].fetchAdd(1, .monotonic);
        }
        /// Holds the worker that woke for job 1 until the wrap waits for it, or until job 1 comes round again.
        fn hold(p: *Pool, gen: u32) void {
            if (held.load(.acquire) == 2) back.store(true, .release);
            if (gen != 1 or held.cmpxchgStrong(0, 1, .acq_rel, .acquire) != null) return;
            p.io.futexWake(u32, &held.raw, 1);
            while (!reopened.load(.acquire)) {
                if (p.generation.load(.acquire) == wrap_a and p.next.load(.acquire) == closed) break;
                std.Io.sleep(p.io, .fromMilliseconds(1), .awake) catch {};
            }
            held.store(2, .release);
        }
        /// If job 1 comes round again with the worker still held, lets it try job 1 before the workers are told.
        fn reopen(p: *Pool, gen: u32) void {
            if (gen != 1 or held.load(.acquire) != 1) return;
            reopened.store(true, .release);
            while (!back.load(.acquire)) std.Io.sleep(p.io, .fromMilliseconds(1), .awake) catch {};
        }
    };
    const gpa = std.testing.allocator;
    after_stop_check = Stale.hold;
    before_publish = Stale.reopen;
    defer after_stop_check = null;
    defer before_publish = null;
    const p = try Pool.init(gpa, std.testing.io, 1);
    var watch: Watchdog = .{ .p = p };
    const dog = try std.Thread.spawn(.{}, Watchdog.run, .{&watch});
    var jobs: [4]Stale = @splat(.{});
    p.run(&jobs[0], Stale.task, 5); // the caller runs every index while the worker is held
    while (Stale.held.load(.acquire) == 0) p.io.futexWaitUncancelable(u32, &Stale.held.raw, 0);
    p.generation.store(wrap_b - 1, .release); // as if the caller ran 2^32 - 4 more jobs alone
    var ran: usize = 1;
    while (ran < jobs.len and p.generation.load(.acquire) != 1) : (ran += 1) p.run(&jobs[ran], Stale.task, 5);
    const reused = p.generation.load(.acquire) == 1;
    p.shutdown(p.threads.len);
    watch.done.store(true, .release);
    dog.join();
    gpa.free(p.threads);
    gpa.destroy(p);
    try std.testing.expect(!watch.rescued);
    try std.testing.expect(reused);
    try std.testing.expect(!Stale.reopened.load(.acquire)); // the wrap let the worker go before job 1 came round
    for (jobs[0..ran]) |*job| for (&job.hits) |*h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
}

/// Test hooks that park the worker, as if descheduled, between passing a wrap and sleeping on it.
const Parked = struct {
    var parks: std.atomic.Value(u32) = .init(0);
    var limit: std.atomic.Value(u32) = .init(0);
    /// Parks the caller wants before it lets a wrap's first job go.
    var want: std.atomic.Value(u32) = .init(0);
    const last_job = wrap_b - 1;
    hits: [5]std.atomic.Value(u32) = @splat(.init(0)),

    fn task(ctx: *anyopaque, index: usize, _: usize) void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        _ = self.hits[index].fetchAdd(1, .monotonic);
    }
    /// Holds a worker about to sleep on a wrap until the next wrap is published, or a shutdown's generation is.
    fn park(p: *Pool, seen: u32) void {
        if (seen <= last_job or parks.load(.acquire) >= limit.load(.acquire)) return;
        _ = parks.fetchAdd(1, .acq_rel);
        p.io.futexWake(u32, &parks.raw, 1);
        while (true) {
            const gen = p.generation.load(.acquire); // the tests leave it at `last_job` before a wrap or shutdown
            if (gen > last_job and p.unwrapped.load(.acquire) != 0) break;
            if (gen != last_job and p.stop.load(.acquire)) break;
            std.Io.sleep(p.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
    /// Keeps the wrap published until the worker that passed it is parked, so it parks holding that wrap.
    fn hold(p: *Pool, gen: u32) void {
        if (gen != 0) return;
        var waited: usize = 0;
        while (parks.load(.acquire) < want.load(.acquire) and waited < 5000) : (waited += 1)
            std.Io.sleep(p.io, .fromMilliseconds(1), .awake) catch {};
    }
    fn arm(n: u32) void {
        parks.store(0, .release);
        limit.store(n, .release);
        want.store(0, .release);
        before_sleep = park;
        before_publish = hold;
    }
    fn disarm() void {
        before_sleep = null;
        before_publish = null;
    }
    /// Runs `job`, the generation set as if the caller had run the rest of the cycle alone, so a wrap comes first.
    fn wrapThen(p: *Pool, job: *@This(), parked: u32) void {
        want.store(parked, .release);
        p.generation.store(last_job, .release);
        p.run(job, task, job.hits.len);
    }
};

test "a worker asleep from one wrap through the next cycle passes the next wrap, and the one after" {
    const gpa = std.testing.allocator;
    Parked.arm(2);
    defer Parked.disarm();
    const p = try Pool.init(gpa, std.testing.io, 1);
    var watch: Watchdog = .{ .p = p };
    const dog = try std.Thread.spawn(.{}, Watchdog.run, .{&watch});
    var jobs: [4]Parked = @splat(.{});
    Parked.wrapThen(p, &jobs[0], 1); // the first wrap; the worker then sleeps holding it, the caller working alone
    Parked.wrapThen(p, &jobs[1], 2); // the second wrap wakes it, already told, then it sleeps holding this one
    Parked.wrapThen(p, &jobs[2], 2); // the first wrap again
    p.run(&jobs[3], Parked.task, jobs[3].hits.len);
    p.shutdown(p.threads.len);
    watch.done.store(true, .release);
    dog.join();
    gpa.free(p.threads);
    gpa.destroy(p);
    try std.testing.expect(!watch.rescued);
    try std.testing.expectEqual(@as(u32, 2), Parked.parks.load(.acquire));
    for (&jobs) |*job| for (&job.hits) |*h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
}

test "a shutdown after a whole cycle ends a worker asleep since the cycle's wrap" {
    const gpa = std.testing.allocator;
    Parked.arm(1);
    defer Parked.disarm();
    const p = try Pool.init(gpa, std.testing.io, 1);
    var watch: Watchdog = .{ .p = p };
    const dog = try std.Thread.spawn(.{}, Watchdog.run, .{&watch});
    var jobs: [1]Parked = @splat(.{});
    p.wrap = wrap_b; // as if the first wrap had passed: the shutdown then follows the second
    Parked.wrapThen(p, &jobs[0], 1);
    p.generation.store(Parked.last_job, .release); // as if the caller ran the rest of the cycle alone
    p.shutdown(p.threads.len); // a shutdown taking the next generation would take the wrap the worker holds
    watch.done.store(true, .release);
    dog.join();
    gpa.free(p.threads);
    gpa.destroy(p);
    try std.testing.expect(!watch.rescued);
    try std.testing.expectEqual(@as(u32, 1), Parked.parks.load(.acquire));
    for (&jobs) |*job| for (&job.hits) |*h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
}

test "orderPhysicalFirst places primary physical cores ahead of interleaved and split SMT siblings" {
    const interleaved = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const inter_prim = [_]usize{ 0, 0, 2, 2, 4, 4, 6, 6 };
    var out8: [8]usize = undefined;
    try std.testing.expectEqual(@as(usize, 8), orderPhysicalFirst(&interleaved, &inter_prim, &out8));
    try std.testing.expectEqualSlices(usize, &.{ 0, 2, 4, 6, 1, 3, 5, 7 }, &out8);
    const amd = [_]usize{ 0, 1, 2, 3, 8, 9, 10, 11 };
    const amd_prim = [_]usize{ 0, 1, 2, 3, 0, 1, 2, 3 };
    var out4: [4]usize = undefined;
    try std.testing.expectEqual(@as(usize, 4), orderPhysicalFirst(&amd, &amd_prim, &out4));
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2, 3 }, &out4);
}
