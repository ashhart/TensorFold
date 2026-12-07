//! One disk worker owns staged images; it never sees a cache entry, family, device buffer or store.
const std = @import("std");
const platform = @import("sys");
const file = @import("rows_file.zig");
const chain = @import("rows_chain.zig");
const Span = @import("cache_modes.zig").Span;
const Want = @import("rows_write_sync.zig").Want;
pub const allocator = std.heap.page_allocator;
pub const max_jobs = 8;

pub const File = struct {
    trailer: file.Trailer,
    payload: []u8 = &.{},
    meta: []const []const u8 = &.{},
    writer: ?file.Writer = null,
    bytes: u64 = 0,
    charge: u64 = 0,
    ready: std.atomic.Value(bool) = .init(false),
};

pub const Job = struct {
    arena: std.heap.ArenaAllocator,
    payload_alloc: std.mem.Allocator = allocator,
    id: u64,
    generation: u64,
    name: chain.Name,
    at: u32,
    shared: bool,
    sliced: bool = false,
    eviction: bool = false,
    tokens: []u32,
    spans: []Span,
    starts: []u32,
    wants: []Want,
    files: []File,
    bytes: u64,
    staged: u64,
    verify: bool = false,
    began: i128 = 0,
    abandoned: std.atomic.Value(bool) = .init(false),
    abandon_err: ?anyerror = null,
    done: std.atomic.Value(bool) = .init(false),
    taken: bool = false,
    failure: ?anyerror = null,
    io_failure: bool = false, // a write, seal or verify error ended this job: the disk, not a cancel

    /// The block files it writes: every file but the last, which is the state's own.
    pub fn blocks(j: *const Job) []File {
        return j.files[0..j.files.len -| 1];
    }

    pub fn destroy(j: *Job) void {
        for (j.files) |*f| {
            if (f.writer) |*w| {
                w.abort();
                f.writer = null;
            }
            if (j.sliced and f.payload.len > 0) {
                j.payload_alloc.free(f.payload);
                f.payload = &.{};
                f.charge = 0;
            }
        }
        j.arena.deinit();
        allocator.destroy(j);
    }
};

/// The stems of the blocks jobs in flight are writing.
pub const Promised = std.AutoHashMapUnmanaged(chain.Stem, void);

pub const Worker = struct {
    dir: [:0]u8,
    io: file.IO,
    payload_alloc: std.mem.Allocator = allocator,
    limit: u64,
    used: u64 = 0,
    eviction_allowance: u64 = 0,
    eviction_used: u64 = 0,
    slots: [max_jobs]?*Job = @splat(null),
    mutex: std.atomic.Mutex = .unlocked,
    generation: std.atomic.Value(u64) = .init(1),
    stopped: std.atomic.Value(bool) = .init(false),
    in_io: std.atomic.Value(bool) = .init(false),
    exited: std.atomic.Value(bool) = .init(false),
    refs: std.atomic.Value(u32) = .init(2),
    thread: std.Thread,

    pub fn open(dir: []const u8, limit: u64, eviction_allowance: u64, io: file.IO, payload_alloc: std.mem.Allocator) !*Worker {
        const w = try allocator.create(Worker);
        errdefer allocator.destroy(w);
        const owned = try allocator.dupeSentinel(u8, dir, 0);
        errdefer allocator.free(owned);
        w.* = .{ .dir = owned, .io = io, .payload_alloc = payload_alloc, .limit = limit, .eviction_allowance = eviction_allowance, .thread = undefined };
        w.thread = try std.Thread.spawn(.{}, run, .{w});
        return w;
    }

    fn lock(w: *Worker) void {
        while (!w.mutex.tryLock()) std.Thread.yield() catch {};
    }

    pub fn hasSlot(w: *Worker) bool {
        w.lock();
        defer w.mutex.unlock();
        if (w.stopped.load(.acquire)) return false;
        for (w.slots) |s| if (s == null) return true;
        return false;
    }

    /// Whether `amount` fits the sliced permit now (a single file larger than the whole permit goes alone when empty).
    pub fn canCharge(w: *Worker, amount: u64) bool {
        w.lock();
        defer w.mutex.unlock();
        return !w.stopped.load(.acquire) and fitsSlicedLocked(w, amount);
    }

    fn fitsSlicedLocked(w: *const Worker, amount: u64) bool {
        return amount == 0 or amount <= w.limit -| w.used or (amount > w.limit and w.used == 0);
    }

    pub fn chargeFile(w: *Worker, amount: u64) bool {
        w.lock();
        defer w.mutex.unlock();
        if (w.stopped.load(.acquire) or !fitsSlicedLocked(w, amount)) return false;
        w.used += amount;
        return true;
    }

    pub fn releaseCharge(w: *Worker, amount: u64) void {
        if (amount == 0) return;
        w.lock();
        defer w.mutex.unlock();
        w.used -= amount;
    }

    pub fn submitSliced(w: *Worker, j: *Job) void {
        w.lock();
        defer w.mutex.unlock();
        for (&w.slots) |*s| if (s.* == null) {
            s.* = j;
            return;
        };
        unreachable;
    }

    fn evictionLimitLocked(w: *const Worker) u64 {
        return @max(w.limit, w.eviction_allowance);
    }

    pub fn fitsEviction(w: *Worker, amount: u64) bool {
        w.lock();
        defer w.mutex.unlock();
        if (w.stopped.load(.acquire) or amount > w.evictionLimitLocked() -| w.eviction_used) return false;
        for (w.slots) |s| if (s == null) return true;
        return false;
    }

    /// Whether whole-image jobs in flight alone keep `amount` out of the eviction allowance.
    pub fn busyEviction(w: *Worker, amount: u64) bool {
        w.lock();
        defer w.mutex.unlock();
        if (w.stopped.load(.acquire) or amount > w.evictionLimitLocked()) return false;
        for (w.slots) |s| if (s != null) return true;
        return false;
    }

    pub fn submitEviction(w: *Worker, j: *Job) void {
        w.lock();
        defer w.mutex.unlock();
        std.debug.assert(j.staged <= w.evictionLimitLocked() -| w.eviction_used);
        for (&w.slots) |*s| if (s.* == null) {
            s.* = j;
            w.eviction_used += j.staged;
            return;
        };
        unreachable;
    }

    pub fn fits(w: *Worker, amount: u64) bool {
        w.lock();
        defer w.mutex.unlock();
        if (w.stopped.load(.acquire) or amount > w.limit -| w.used) return false;
        for (w.slots) |s| if (s == null) return true;
        return false;
    }

    /// Whether the jobs in flight alone keep `amount` out: it fits an empty permit, and one is staged to be taken.
    pub fn busy(w: *Worker, amount: u64) bool {
        w.lock();
        defer w.mutex.unlock();
        if (w.stopped.load(.acquire) or amount > w.limit) return false;
        for (w.slots) |s| if (s != null) return true;
        return false;
    }

    pub fn submit(w: *Worker, j: *Job) void {
        w.lock();
        defer w.mutex.unlock();
        std.debug.assert(j.staged <= w.limit -| w.used);
        for (&w.slots) |*s| if (s.* == null) {
            s.* = j;
            w.used += j.staged;
            return;
        };
        unreachable;
    }

    /// Completed jobs stay owned here until the engine takes them, oldest first, retaining their permits meanwhile.
    pub fn take(w: *Worker) ?*Job {
        w.lock();
        defer w.mutex.unlock();
        const s = w.oldest(finished) orelse return null;
        const j = s.*.?;
        s.* = null;
        if (j.sliced) {
            for (j.files) |*f| if (f.charge > 0) {
                w.used -= f.charge;
                f.charge = 0;
            };
        } else if (j.eviction) {
            w.eviction_used -= j.staged;
        } else {
            w.used -= j.staged;
        }
        return j;
    }

    /// The slot of the earliest staged job `ok` accepts: ids rise as jobs are staged, whichever slot each took.
    fn oldest(w: *Worker, comptime ok: fn (*const Job) bool) ?*?*Job {
        var out: ?*?*Job = null;
        for (&w.slots) |*s| if (s.*) |j| if (ok(j) and (out == null or j.id < out.?.*.?.id)) {
            out = s;
        };
        return out;
    }

    fn finished(j: *const Job) bool {
        return j.done.load(.acquire);
    }

    fn untaken(j: *const Job) bool {
        return !j.taken;
    }

    /// Whether a current-generation job that can still publish `name` is in flight.
    pub fn names(w: *Worker, name: chain.Name) bool {
        w.lock();
        defer w.mutex.unlock();
        const generation = w.generation.load(.acquire);
        for (w.slots) |s| if (s) |j| if (j.generation == generation and !lost(j) and std.mem.eql(u8, &j.name, &name)) return true;
        return false;
    }

    pub fn wanted(w: *Worker, stem: chain.Stem) bool {
        w.lock();
        defer w.mutex.unlock();
        for (w.slots) |s| if (s) |j| if (lists(j, stem)) return true;
        return false;
    }

    /// Replaces `set` with the blocks jobs that can still publish write; a job that skipped a block writes none of it.
    pub fn promised(w: *Worker, gpa: std.mem.Allocator, set: *Promised) !void {
        return w.promisedExcept(gpa, set, null);
    }

    /// As `promised`, without `skip`'s blocks: an eviction cannot trust a gather that abandons with its RAM entry.
    pub fn promisedExcept(w: *Worker, gpa: std.mem.Allocator, set: *Promised, skip: ?*const Job) !void {
        set.clearRetainingCapacity();
        w.lock();
        defer w.mutex.unlock();
        const generation = w.generation.load(.acquire);
        for (w.slots) |s| if (s) |j| if (j != skip and j.generation == generation and !lost(j)) for (j.blocks()) |f| {
            try set.put(gpa, chain.stem(f.trailer.name), {});
        };
    }

    /// Whether the job was abandoned or finished with an error (`failure` is written before `done`).
    fn lost(j: *const Job) bool {
        return j.abandoned.load(.acquire) or (j.done.load(.acquire) and j.failure != null);
    }

    /// Longest position among live current-generation jobs matching `matchFn` (must be lock-free and non-blocking).
    pub fn longestMatching(w: *Worker, ctx: anytype, comptime matchFn: fn (@TypeOf(ctx), u32, []const u32, []const Span, []const u32) bool) ?u32 {
        w.lock();
        defer w.mutex.unlock();
        const generation = w.generation.load(.acquire);
        var best: ?u32 = null;
        for (w.slots) |s| if (s) |j| if (j.generation == generation and !lost(j)) {
            if (best != null and j.at <= best.?) continue;
            if (matchFn(ctx, j.at, j.tokens, j.spans, j.starts)) best = j.at;
        };
        return best;
    }

    fn lists(j: *const Job, stem: chain.Stem) bool {
        for (j.wants) |want| if (std.mem.eql(u8, want.name[0..16], &stem)) return true;
        return false;
    }

    pub fn ready(w: *Worker) bool {
        w.lock();
        defer w.mutex.unlock();
        for (w.slots) |s| if (s) |j| if (j.done.load(.acquire)) return true;
        return false;
    }

    pub fn cancellations(w: *Worker, out: *[max_jobs]?*Job) void {
        w.lock();
        defer w.mutex.unlock();
        out.* = w.slots;
    }

    pub fn pending(w: *Worker) usize {
        w.lock();
        defer w.mutex.unlock();
        var n: usize = 0;
        for (w.slots) |s| n += @intFromBool(s != null);
        return n;
    }

    pub fn bytes(w: *Worker) u64 {
        w.lock();
        defer w.mutex.unlock();
        return w.used + w.eviction_used;
    }

    pub fn slicedUsed(w: *Worker) u64 {
        w.lock();
        defer w.mutex.unlock();
        return w.used;
    }

    pub fn reserved(w: *Worker) u64 {
        w.lock();
        defer w.mutex.unlock();
        var amount: u64 = 0;
        for (w.slots) |s| if (s) |j| {
            amount += j.bytes;
        };
        return amount;
    }

    /// No old job can publish after this returns; publication belongs only to the engine.
    pub fn fence(w: *Worker) void {
        _ = w.generation.fetchAdd(1, .acq_rel);
    }

    pub fn valid(w: *const Worker, j: *const Job) bool {
        return !w.stopped.load(.acquire) and j.generation == w.generation.load(.acquire);
    }

    fn next(w: *Worker) ?*Job {
        w.lock();
        defer w.mutex.unlock();
        const j = (w.oldest(untaken) orelse return null).*.?;
        j.taken = true;
        return j;
    }

    fn run(w: *Worker) void {
        while (!w.stopped.load(.acquire)) {
            const j = w.next() orelse {
                nap();
                continue;
            };
            w.write(j) catch |err| {
                j.failure = err;
                abortWriters(j);
            };
            j.done.store(true, .release);
        }
        for (w.slots) |s| if (s) |j| j.destroy();
        w.exited.store(true, .release);
        w.release();
    }

    fn abortWriters(j: *Job) void {
        for (j.files) |*f| if (f.writer) |*wr| {
            wr.abort();
            f.writer = null;
        };
    }

    /// A real write, seal or verify error: remembered so a later cancel cannot excuse the brake.
    fn ioFailure(j: *Job, err: anyerror) anyerror {
        j.io_failure = true;
        return err;
    }

    fn freeFile(w: *Worker, j: *Job, f: *File) void {
        if (f.payload.len > 0) {
            j.payload_alloc.free(f.payload);
            f.payload = &.{};
        }
        if (f.charge > 0) {
            const c = f.charge;
            f.charge = 0;
            w.lock();
            w.used -= c;
            w.mutex.unlock();
        }
    }

    fn write(w: *Worker, j: *Job) !void {
        for (j.files) |*f| {
            if (j.sliced) {
                // Blocks per check and holds no lock, so the engine's charges and gathers keep running.
                while (!f.ready.load(.acquire)) {
                    if (!w.valid(j)) return error.Cancelled;
                    if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
                    nap();
                }
            }
            if (!w.valid(j)) return error.Cancelled;
            if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
            errdefer if (j.sliced) w.freeFile(j, f);
            w.in_io.store(true, .release);
            defer w.in_io.store(false, .release);
            const ext: []const u8 = if (f.trailer.kind == @backingInt(file.Kind.state)) ".st" else ".blk";
            f.writer = file.Writer.openUnique(w.dir, &chain.hex(f.trailer.name), ext, j.id) catch |err| return ioFailure(j, err);
            const out = &f.writer.?;
            out.io = w.io;
            var off: usize = 0;
            while (off < f.payload.len) {
                if (!w.valid(j)) return error.Cancelled;
                if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
                const end = @min(f.payload.len, off + (4 << 20));
                out.append(f.payload[off..end]) catch |err| return ioFailure(j, err);
                off = end;
            }
            if (!w.valid(j)) return error.Cancelled;
            if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
            f.bytes = out.seal(f.trailer, f.meta, true) catch |err| return ioFailure(j, err);
            if (j.verify) verifyFile(f) catch |err| return ioFailure(j, err);
            if (j.sliced) w.freeFile(j, f);
        }
        if (!w.valid(j)) return error.Cancelled;
        if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
    }

    /// A blocked syscall may outlive the deadline; an idle or waiting worker joins briefly to unlink `.part` files.
    pub fn close(w: *Worker, deadline: i128) void {
        w.fence();
        w.stopped.store(true, .release);
        const grace = @max(deadline, nowNs() + 50 * std.time.ns_per_ms);
        while (!w.exited.load(.acquire) and (nowNs() < deadline or (!w.in_io.load(.acquire) and nowNs() < grace))) nap();
        if (w.exited.load(.acquire)) w.thread.join() else w.thread.detach();
        w.release();
    }

    fn release(w: *Worker) void {
        if (w.refs.fetchSub(1, .acq_rel) != 1) return;
        allocator.free(w.dir);
        allocator.destroy(w);
    }
};

pub fn nap() void {
    var t: platform.c.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
    _ = platform.c.nanosleep(&t, null);
}

pub fn nowNs() i128 {
    var t: platform.c.timespec = undefined;
    _ = platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &t);
    return @as(i128, t.sec) * std.time.ns_per_s + t.nsec;
}

/// Wall clock, ms since the epoch: what `used` is not, and what the dashboard shows.
pub fn wallMs() i64 {
    var t: platform.c.timespec = undefined;
    _ = platform.c.clock_gettime(platform.c.CLOCK.REALTIME, &t);
    return @as(i64, @intCast(t.sec)) * 1000 + @divTrunc(@as(i64, @intCast(t.nsec)), 1_000_000);
}

/// Monotonic clock, ms: deadlines measure this — a wall clock set back would postpone a confidential keep's expiry.
pub fn monoMs() i64 {
    var t: platform.c.timespec = undefined;
    _ = platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &t);
    return @as(i64, @intCast(t.sec)) * 1000 + @divTrunc(@as(i64, @intCast(t.nsec)), 1_000_000);
}

fn verifyFile(f: *const File) !void {
    const w = &f.writer.?;
    const path = w.tmp[0..w.tmp_len :0];
    var o = file.open(path, if (f.trailer.kind == @backingInt(file.Kind.state)) .state else .block, f.trailer.name) catch return error.VerifyFailed;
    defer o.close();
    var expected = f.trailer;
    expected.payload = f.payload.len;
    expected.payload_hash = std.hash.Wyhash.hash(0, f.payload);
    var hash = std.hash.Wyhash.init(1);
    for (f.meta) |m| {
        expected.meta += m.len;
        hash.update(m);
    }
    expected.meta_hash = hash.final();
    if (!std.mem.eql(u8, std.mem.asBytes(&expected), std.mem.asBytes(&o.trailer))) return error.VerifyFailed;
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.VerifyFailed;
    defer _ = platform.c.close(fd);
    var offset: u64 = 0;
    try compare(fd, f.payload, &offset);
    for (f.meta) |m| try compare(fd, m, &offset);
}

fn compare(fd: c_int, bytes: []const u8, offset: *u64) !void {
    var buf: [64 << 10]u8 = undefined;
    var done: usize = 0;
    while (done < bytes.len) {
        const n = platform.c.pread(fd, &buf, @min(buf.len, bytes.len - done), @intCast(offset.*));
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n <= 0) return error.VerifyFailed;
        const got: usize = @intCast(n);
        if (!std.mem.eql(u8, bytes[done..][0..got], buf[0..got])) return error.VerifyFailed;
        done += got;
        offset.* += got;
    }
}

const testing = std.testing;

fn named(b: u8) chain.Name {
    return @splat(b);
}

fn fileOf(b: u8, kind: file.Kind) File {
    return .{ .trailer = .{ .kind = @backingInt(kind), .payload = 0, .payload_hash = 0, .name = named(b) }, .payload = &.{} };
}

/// A job as the worker's slots see it: an id, the blocks its state names and the files it writes (the last is its own).
fn job(id: u64, wants: []Want, files: []File) Job {
    return .{ .arena = undefined, .id = id, .generation = 1, .name = undefined, .at = 0, .shared = false, .tokens = &.{}, .spans = &.{}, .starts = &.{}, .wants = wants, .files = files, .bytes = 0, .staged = 1 };
}

fn threadless() Worker {
    return .{ .dir = undefined, .io = .{}, .limit = 1 << 20, .thread = undefined };
}

test "rows io: jobs are run and taken in the order they were staged, whatever slot each holds" {
    var w = threadless();
    var jobs = [_]Job{ job(1, &.{}, &.{}), job(2, &.{}, &.{}), job(3, &.{}, &.{}), job(4, &.{}, &.{}) };
    for (jobs[0..3]) |*j| w.submit(j);
    try testing.expectEqual(&jobs[0], w.next().?);
    jobs[0].done.store(true, .release);
    try testing.expectEqual(&jobs[0], w.take().?);
    w.submit(&jobs[3]); // the slot job 1 left: the lowest, though the newest
    for (jobs[1..]) |*j| try testing.expectEqual(j, w.next().?);
    try testing.expectEqual(@as(?*Job, null), w.next());
    for (jobs[1..]) |*j| j.done.store(true, .release);
    for (jobs[1..]) |*j| try testing.expectEqual(j, w.take().?);
    try testing.expectEqual(@as(?*Job, null), w.take());
}

test "rows io: only the blocks a job that can still publish writes are promised" {
    var w = threadless();
    var wants = [_]Want{ .{ .name = named(1), .window = 0, .k = 0, .bytes = 1 }, .{ .name = named(2), .window = 0, .k = 1, .bytes = 1 } };
    var writes = [_]File{ fileOf(1, .block), fileOf(2, .block), fileOf(8, .state) };
    var skips = [_]File{ fileOf(3, .block), fileOf(9, .state) }; // it names blocks 1 and 2 and leaves them to the first job
    var jobs = [_]Job{ job(1, &wants, &writes), job(2, &wants, &skips) };
    for (&jobs) |*j| w.submit(j);
    var set: Promised = .empty;
    defer set.deinit(testing.allocator);
    try w.promised(testing.allocator, &set);
    try testing.expectEqual(@as(u32, 3), set.count());
    for ([_]u8{ 1, 2, 3 }) |b| try testing.expect(set.contains(chain.stem(named(b))));
    jobs[0].failure = error.NoSpaceLeft;
    jobs[0].done.store(true, .release);
    try w.promised(testing.allocator, &set);
    try testing.expectEqual(@as(u32, 1), set.count());
    try testing.expect(set.contains(chain.stem(named(3))));
    w.fence();
    try w.promised(testing.allocator, &set);
    try testing.expectEqual(@as(u32, 0), set.count());
}

test "rows io: an eviction's promises leave out the job it cannot trust" {
    var w = threadless();
    var wants = [_]Want{ .{ .name = named(1), .window = 0, .k = 0, .bytes = 1 }, .{ .name = named(2), .window = 0, .k = 1, .bytes = 1 } };
    var writes = [_]File{ fileOf(1, .block), fileOf(2, .block), fileOf(8, .state) };
    var skips = [_]File{ fileOf(3, .block), fileOf(9, .state) };
    var jobs = [_]Job{ job(1, &wants, &writes), job(2, &wants, &skips) };
    for (&jobs) |*j| w.submit(j);
    var set: Promised = .empty;
    defer set.deinit(testing.allocator);
    try w.promisedExcept(testing.allocator, &set, &jobs[0]);
    try testing.expectEqual(@as(u32, 1), set.count());
    try testing.expect(set.contains(chain.stem(named(3))));
    try w.promisedExcept(testing.allocator, &set, null);
    try testing.expectEqual(@as(u32, 3), set.count());
}

test "rows io: the idle nap blocks instead of spinning a core" {
    const began = nowNs();
    for (0..5) |_| nap();
    // Five 1 ms sleeps cannot finish this fast unless nap yields instead of sleeping.
    try testing.expect(nowNs() - began >= 2 * std.time.ns_per_ms);
}
