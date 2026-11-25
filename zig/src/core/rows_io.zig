//! One disk worker owns staged images; it never sees a cache entry, family, device buffer or store.
const std = @import("std");
const platform = @import("sys");
const file = @import("rows_file.zig");
const rowdir = @import("rows_dir.zig");
const chain = @import("rows_chain.zig");
const verify = @import("rows_io_verify.zig");
const image = @import("rows_image.zig");
pub const chunk_bytes = 4 << 20;

const Span = @import("cache_modes.zig").Span;
const Want = @import("rows_write_sync.zig").Want;
pub const allocator = std.heap.page_allocator;
pub const max_jobs = 8;

pub const File = struct {
    trailer: file.Trailer,
    payload: []u8 = &.{},
    payload_len: u64 = 0,
    ranges: []const image.Range = &.{},
    meta: []const []const u8 = &.{},
    writer: ?file.Writer = null,
    bytes: u64 = 0,
    charge: u64 = 0,
    ready: std.atomic.Value(bool) = .init(false),
};

const Chunk = struct {
    bytes: []u8,
    len: usize = 0,
    file: usize = 0,
    offset: u64 = 0,
    state: std.atomic.Value(u8) = .init(0),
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
    streamed: bool = false,
    eviction: bool = false,
    tokens: []u32,
    spans: []Span,
    starts: []u32,
    wants: []Want,
    files: []File,
    bytes: u64,
    staged: u64,
    chunks: [2]Chunk = .{ .{ .bytes = &.{} }, .{ .bytes = &.{} } },
    put: usize = 0,
    get: usize = 0,
    failed: std.atomic.Value(bool) = .init(false),
    failure_mutex: std.atomic.Mutex = .unlocked,
    producer_done: std.atomic.Value(bool) = .init(true),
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

    /// Either side's first failure wakes the other; only the worker publishes `done` and releases ownership.
    pub fn fail(j: *Job, err: anyerror) void {
        while (!j.failure_mutex.tryLock()) std.atomic.spinLoopHint();
        defer j.failure_mutex.unlock();
        if (j.failure == null) j.failure = err;
        j.failed.store(true, .release);
    }

    pub fn failedError(j: *Job) ?anyerror {
        return if (j.failed.load(.acquire)) j.failure else null;
    }
    /// Publish only completely gathered bytes, then advance the producer sequence.
    pub fn sendChunk(j: *Job, c: *Chunk, index: usize, offset: u64, len: usize) void {
        std.debug.assert(c == &j.chunks[j.put % j.chunks.len] and len <= c.bytes.len);
        c.file = index;
        c.offset = offset;
        c.len = len;
        c.state.store(1, .release);
        j.put += 1;
    }
};

/// The stems of the blocks jobs in flight are writing.
pub const Promised = std.AutoHashMapUnmanaged(chain.Stem, void);

pub const Worker = struct {
    dir_fd: c_int,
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

    pub fn open(dir_fd: c_int, limit: u64, eviction_allowance: u64, io: file.IO, payload_alloc: std.mem.Allocator) !*Worker {
        const w = try allocator.create(Worker);
        errdefer allocator.destroy(w);
        const owned = try rowdir.clone(dir_fd);
        errdefer rowdir.close(owned);
        w.* = .{ .dir_fd = owned, .io = io, .payload_alloc = payload_alloc, .limit = limit, .eviction_allowance = eviction_allowance, .thread = undefined };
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

    /// Probe the next producer slot so the engine can advance an earlier sliced gather while it is occupied.
    pub fn tryFreeChunk(w: *Worker, j: *Job) !?*Chunk {
        if (j.failedError()) |err| return err;
        if (!w.valid(j)) return error.Cancelled;
        const c = &j.chunks[j.put % j.chunks.len];
        return if (c.state.load(.acquire) == 0) c else null;
    }

    /// The producer waits for a free fixed slot; neither side can overtake the other or reuse live bytes.
    pub fn freeChunk(w: *Worker, j: *Job) !*Chunk {
        var spins: u8 = 0;
        while (true) {
            if (try w.tryFreeChunk(j)) |c| return c;
            if (spins == 32) {
                std.Thread.yield() catch nap();
                spins = 0;
            } else {
                std.atomic.spinLoopHint();
                spins += 1;
            }
        }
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

    pub fn next(w: *Worker) ?*Job {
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
                j.fail(err);
                abortWriters(j);
            };
            while (!j.producer_done.load(.acquire)) nap();
            j.done.store(true, .release);
        }
        for (w.slots) |s| if (s) |j| {
            while (!j.producer_done.load(.acquire)) nap();
            j.destroy();
        };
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

    pub fn write(w: *Worker, j: *Job) !void {
        if (j.failedError()) |err| return err;
        for (j.files, 0..) |*f, index| {
            if (j.failedError()) |err| return err;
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
            f.writer = file.Writer.openUnique(w.dir_fd, &chain.hex(f.trailer.name), ext, j.id) catch |err| return ioFailure(j, err);
            const out = &f.writer.?;
            out.io = w.io;
            var off: u64 = 0;
            const length = if (j.streamed) f.payload_len else f.payload.len;
            while (off < length) {
                if (!w.valid(j)) return error.Cancelled;
                if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
                if (j.streamed) {
                    const c = try w.takeChunk(j, index, off);
                    const payload = c.bytes[0..c.len];
                    out.append(payload) catch |err| return ioFailure(j, err);
                    if (j.verify) verify.chunk(f, payload, off) catch |err| return ioFailure(j, err);
                    off += c.len;
                    c.state.store(0, .release);
                    j.get += 1;
                } else {
                    const end = @min(length, off + chunk_bytes);
                    const payload = f.payload[@intCast(off)..@intCast(end)];
                    out.append(payload) catch |err| return ioFailure(j, err);
                    if (j.verify) verify.chunk(f, payload, off) catch |err| return ioFailure(j, err);
                    off = end;
                }
            }
            if (!w.valid(j)) return error.Cancelled;
            if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
            f.bytes = out.seal(f.trailer, f.meta, true) catch |err| return ioFailure(j, err);
            if (j.verify) verify.sealed(f, length) catch |err| return ioFailure(j, err);
            if (j.sliced) w.freeFile(j, f);
        }
        if (!w.valid(j)) return error.Cancelled;
        if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
    }

    pub fn takeChunk(w: *Worker, j: *Job, index: usize, offset: u64) !*Chunk {
        const c = &j.chunks[j.get % j.chunks.len];
        var spins: u8 = 0;
        while (c.state.load(.acquire) != 1) {
            if (j.failedError()) |err| return err;
            if (!w.valid(j)) return error.Cancelled;
            if (spins == 32) {
                std.Thread.yield() catch nap();
                spins = 0;
            } else {
                std.atomic.spinLoopHint();
                spins += 1;
            }
        }
        if (j.failedError()) |err| return err;
        std.debug.assert(c.file == index and c.offset == offset and c.len > 0);
        return c;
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
        rowdir.close(w.dir_fd);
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

test {
    _ = @import("rows_io_test.zig");
}
