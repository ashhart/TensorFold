//! Parks and restores off the round: a tier thread runs each job's file I/O until the plan settles it (Store.settle).

const std = @import("std");
const Io = std.Io;
const disk_mod = @import("disk.zig");
const Disk = disk_mod.Disk;
const Pool = @import("pool.zig").Pool;
const Staging = @import("lanes.zig").Staging;

pub const max_read_workers: usize = 4;

pub const Kind = enum { park, restore };
pub const State = enum(u8) { queued, running, done, failed };

pub const Job = struct {
    kind: Kind,
    /// the store's entry
    entry: u32,
    state: std.atomic.Value(State) = .init(.queued),
    err: ?anyerror = null,
    started_ns: i96 = 0,
    elapsed_ns: u64 = 0,
    /// park: the file to write (the buffers and borrowed views below) and its size once written
    src: disk_mod.WriteSrc = undefined,
    size: u64 = 0,
    /// park: projected chain depth once registered; base_pending/holds_base track in-flight vs pinned base refs
    depth: u32 = 1,
    base_pending: bool = false,
    holds_base: bool = false,
    base_failed: std.atomic.Value(bool) = .init(false),
    /// restore: files base first, the sink, the bounded state read
    extents: []disk_mod.Extent = &.{},
    sink: disk_mod.ReadSink = undefined,
    restored: ?disk_mod.Restored = null,
    /// restore: the slot it fills
    slot: u32 = 0,
    /// restore: true once publish() established that every queued store write completed
    writes_drained: bool = false,
    /// pool pages the job holds until settled
    held: []u32 = &.{},
    /// owned buffers; the blob descriptor array is owned and each payload follows Blob.owned
    ids: []i32 = &.{},
    lists: [][]u32 = &.{},
    blobs: []disk_mod.Blob = &.{},

    pub fn done(j: *const Job) bool {
        const s = j.state.load(.acquire);
        return s == .done or s == .failed;
    }

    pub fn deinit(j: *Job, gpa: std.mem.Allocator) void {
        gpa.free(j.held);
        gpa.free(j.ids);
        for (j.lists) |l| gpa.free(l);
        gpa.free(j.lists);
        for (j.blobs) |b| b.deinit(gpa);
        gpa.free(j.blobs);
        gpa.free(j.extents);
        if (j.restored) |*r| r.deinit(gpa);
        gpa.destroy(j);
    }

    pub fn discard(j: *Job, gpa: std.mem.Allocator, pool: *Pool) void {
        if (j.kind == .restore and !j.writes_drained) _ = pool.slots.items[j.slot].quarantine() catch {};
        j.deinit(gpa);
    }

    fn exec(j: *Job, d: *Disk, io: Io) State {
        j.state.store(.running, .release);
        const t0 = Io.Clock.awake.now(io).toNanoseconds();
        j.err = switch (j.kind) {
            .park => if (j.base_failed.load(.acquire))
                error.NoBase
            else if (d.writeFile(&j.src)) |n| blk: {
                j.size = n;
                break :blk null;
            } else |e| e,
            .restore => j.restore(d),
        };
        j.elapsed_ns = @intCast(Io.Clock.awake.now(io).toNanoseconds() - t0);
        return if (j.err == null) .done else .failed;
    }

    fn run(j: *Job, d: *Disk, io: Io) void {
        j.state.store(j.exec(d, io), .release);
    }

    fn restore(j: *Job, d: *Disk) ?anyerror {
        var failed: ?anyerror = null;
        for (j.extents, 0..) |e, i| {
            const last = i + 1 == j.extents.len;
            const r = d.readFile(e, &j.sink, last) catch |err| {
                failed = err;
                break;
            };
            if (last) j.restored = r;
        }
        d.store_mu.lockUncancelable(d.io);
        defer d.store_mu.unlock(d.io);
        j.sink.store.publish() catch |err| {
            j.writes_drained = false;
            return failed orelse err;
        };
        j.writes_drained = true;
        return failed;
    }
};

/// Dedicated write thread + up to `max_read_workers` concurrent restore threads (not started: inline).
pub const Runner = struct {
    /// Optional single-threaded handler (used by the in-memory write bench instead of Disk I/O).
    pub const Handler = struct {
        ctx: *anyopaque,
        run: *const fn (ctx: *anyopaque, j: *Job) ?anyerror,
    };

    gpa: std.mem.Allocator,
    io: Io,
    disk: *Disk,
    handler: ?Handler = null,
    started: bool = false,
    write_thread: ?std.Thread = null,
    read_threads: [max_read_workers]?std.Thread = @splat(null),
    read_workers: usize = 0,
    write_queue: std.ArrayList(*Job) = .empty,
    write_head: usize = 0,
    read_queue: std.ArrayList(*Job) = .empty,
    read_head: usize = 0,
    mutex: Io.Mutex = .init,
    write_work: Io.Condition = .init,
    read_work: Io.Condition = .init,
    finished: Io.Condition = .init, // waiters for a job: broadcast after each one, never waited on with a timeout
    stop: bool = false,

    pub fn init(gpa: std.mem.Allocator, io: Io, d: *Disk) Runner {
        return .{ .gpa = gpa, .io = io, .disk = d };
    }

    /// Starts the write thread and concurrent read pool: restores bypass queued writes up to `read_workers` wide.
    pub fn startThread(r: *Runner) !void {
        if (r.started) return;
        const n_reads: usize = @max(@as(usize, 1), @min(max_read_workers, Staging.readReserve(@max(2, r.disk.opts.staging))));
        errdefer r.stopWorkers();
        r.write_thread = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, writeLoop, .{r});
        for (0..n_reads) |i| {
            r.read_threads[i] = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, readLoop, .{r});
            r.read_workers = i + 1;
        }
        r.started = true;
    }

    /// Starts a single worker thread running `h` for both parks and restores (accounted/in-memory mode).
    pub fn startCustom(r: *Runner, h: Handler) !void {
        if (r.started) return;
        r.handler = h;
        errdefer r.handler = null;
        r.write_thread = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, customLoop, .{r});
        r.started = true;
    }

    fn stopWorkers(r: *Runner) void {
        r.mutex.lockUncancelable(r.io);
        r.stop = true;
        r.write_work.broadcast(r.io);
        r.read_work.broadcast(r.io);
        r.mutex.unlock(r.io);
        if (r.write_thread) |t| t.join();
        for (r.read_threads[0..r.read_workers]) |maybe| if (maybe) |t| t.join();
        r.write_thread = null;
        r.read_threads = @splat(null);
        r.read_workers = 0;
        r.started = false;
        r.stop = false;
    }

    pub fn deinit(r: *Runner) void {
        if (r.started) r.stopWorkers();
        r.write_queue.deinit(r.gpa);
        r.read_queue.deinit(r.gpa);
    }

    pub fn submit(r: *Runner, j: *Job) !void {
        return r.submitAfter(j, null);
    }

    /// Queues `j`, marking it `base_failed` under the queue lock if its in-flight parent park `base_job` failed.
    pub fn submitAfter(r: *Runner, j: *Job, base_job: ?*const Job) !void {
        if (!r.started) {
            if (base_job) |bj| if (bj.state.load(.acquire) == .failed or bj.base_failed.load(.acquire)) {
                j.base_failed.store(true, .release);
            };
            return j.run(r.disk, r.io);
        }
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        if (base_job) |bj| if (bj.state.load(.acquire) == .failed or bj.base_failed.load(.acquire)) {
            j.base_failed.store(true, .release);
        };
        switch (j.kind) {
            .park => {
                if (r.write_head == r.write_queue.items.len) {
                    r.write_queue.clearRetainingCapacity();
                    r.write_head = 0;
                }
                try r.write_queue.append(r.gpa, j);
                r.write_work.signal(r.io);
            },
            .restore => {
                if (r.handler != null) {
                    if (r.write_head == r.write_queue.items.len) {
                        r.write_queue.clearRetainingCapacity();
                        r.write_head = 0;
                    }
                    try r.write_queue.append(r.gpa, j);
                    r.write_work.signal(r.io);
                } else {
                    if (r.read_head == r.read_queue.items.len) {
                        r.read_queue.clearRetainingCapacity();
                        r.read_head = 0;
                    }
                    try r.read_queue.append(r.gpa, j);
                    r.read_work.signal(r.io);
                }
            },
        }
    }

    /// Waits for a job (the plan settles it next): its state is stored before the thread broadcasts under the mutex.
    pub fn wait(r: *Runner, j: *Job) void {
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        while (!j.done()) r.finished.waitUncancelable(r.io, &r.mutex);
    }

    fn customLoop(r: *Runner) void {
        const h = r.handler.?;
        while (true) {
            const j = blk: {
                r.mutex.lockUncancelable(r.io);
                defer r.mutex.unlock(r.io);
                while (r.write_head == r.write_queue.items.len and !r.stop) r.write_work.waitUncancelable(r.io, &r.mutex);
                if (r.write_head == r.write_queue.items.len) return;
                r.write_head += 1;
                break :blk r.write_queue.items[r.write_head - 1];
            };
            j.state.store(.running, .release);
            j.err = if (j.kind == .park and j.base_failed.load(.acquire)) error.NoBase else h.run(h.ctx, j);
            const final: State = if (j.err == null) .done else .failed;
            const failed_key: ?[16]u8 = if (j.kind == .park and j.err != null) j.src.key else null;
            r.mutex.lockUncancelable(r.io);
            if (failed_key) |k| r.failDependentsLocked(k);
            j.state.store(final, .release);
            r.finished.broadcast(r.io);
            r.mutex.unlock(r.io);
        }
    }

    fn writeLoop(r: *Runner) void {
        while (true) {
            const j = blk: {
                r.mutex.lockUncancelable(r.io);
                defer r.mutex.unlock(r.io);
                while (r.write_head == r.write_queue.items.len and !r.stop) r.write_work.waitUncancelable(r.io, &r.mutex);
                if (r.write_head == r.write_queue.items.len) return;
                r.write_head += 1;
                break :blk r.write_queue.items[r.write_head - 1];
            };
            const final = j.exec(r.disk, r.io);
            const failed_key: ?[16]u8 = if (j.kind == .park and j.err != null) j.src.key else null;
            r.mutex.lockUncancelable(r.io);
            if (failed_key) |k| r.failDependentsLocked(k);
            j.state.store(final, .release);
            r.finished.broadcast(r.io);
            r.mutex.unlock(r.io);
        }
    }

    fn readLoop(r: *Runner) void {
        while (true) {
            const j = blk: {
                r.mutex.lockUncancelable(r.io);
                defer r.mutex.unlock(r.io);
                while (r.read_head == r.read_queue.items.len and !r.stop) r.read_work.waitUncancelable(r.io, &r.mutex);
                if (r.read_head == r.read_queue.items.len) return;
                r.read_head += 1;
                break :blk r.read_queue.items[r.read_head - 1];
            };
            const final = j.exec(r.disk, r.io);
            r.mutex.lockUncancelable(r.io);
            j.state.store(final, .release);
            r.finished.broadcast(r.io);
            r.mutex.unlock(r.io);
        }
    }

    fn failDependentsLocked(r: *Runner, failed_key: [16]u8) void {
        // Propagate parent park failure along queued in-flight delta chains so no orphan delta writes to disk.
        var changed = true;
        while (changed) {
            changed = false;
            for (r.write_queue.items[r.write_head..]) |q| {
                if (q.kind != .park or q.base_failed.load(.acquire)) continue;
                const b = q.src.base orelse continue;
                if (std.mem.eql(u8, &b, &failed_key) or r.hasFailedBaseLocked(b)) {
                    q.base_failed.store(true, .release);
                    changed = true;
                }
            }
        }
    }

    fn hasFailedBaseLocked(r: *const Runner, key: [16]u8) bool {
        for (r.write_queue.items[r.write_head..]) |q| {
            if (q.kind == .park and q.base_failed.load(.acquire) and std.mem.eql(u8, &q.src.key, &key)) return true;
        }
        return false;
    }
};

test "runner never touches a failed park job after publishing final state in customLoop or writeLoop" {
    const t = std.testing;
    const linux = std.os.linux;
    const is_linux = @import("builtin").os.tag == .linux;
    const Ctx = struct {
        fn run(_: *anyopaque, _: *Job) ?anyerror {
            return error.WriteFailed;
        }
    };
    var ctx: Ctx = .{};
    var runner = Runner.init(t.allocator, t.io, undefined);
    defer runner.deinit();
    try runner.startCustom(.{ .ctx = &ctx, .run = Ctx.run });
    for (0..64) |iter| {
        const kp: [16]u8 = @splat(@truncate(iter +% 1));
        const kc: [16]u8 = @splat(@truncate(iter +% 0x81));
        const raw: [*]align(4096) u8 = if (is_linux) blk: {
            const addr = linux.mmap(null, 4096, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
            try t.expectEqual(linux.E.SUCCESS, linux.errno(addr));
            break :blk @ptrFromInt(addr);
        } else undefined;
        const jp: *Job = if (is_linux) @ptrCast(raw) else try t.allocator.create(Job);
        jp.* = .{ .kind = .park, .entry = 0, .src = .{ .key = kp, .tag = 1, .page = 64, .pos = 64, .npages = 1, .ids = &.{}, .store = undefined, .families = &.{}, .pages = &.{} } };
        var jc: Job = .{ .kind = .park, .entry = 1, .base_pending = true, .src = .{ .key = kc, .base = kp, .tag = 1, .page = 64, .pos = 64, .npages = 1, .ids = &.{}, .store = undefined, .families = &.{}, .pages = &.{} } };
        try runner.submitAfter(jp, null);
        try runner.submitAfter(&jc, jp);
        if (iter & 1 == 0) {
            while (!jp.done()) std.atomic.spinLoopHint();
        } else {
            runner.wait(jp);
        }
        // Immediately unmap/destroy jp the instant final state is visible; any post-publish dereference segfaults.
        if (is_linux) {
            try t.expectEqual(linux.E.SUCCESS, linux.errno(linux.munmap(raw, 4096)));
        } else {
            t.allocator.destroy(jp);
        }
        runner.wait(&jc);
        try t.expectEqual(@as(?anyerror, error.NoBase), jc.err);
        try t.expect(jc.base_failed.load(.acquire));
    }
    if (!is_linux) return;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const d = try Disk.open(t.allocator, t.io, .{ .root = root, .compat = @splat(5), .chunk = 64 << 10, .staging = 4, .lanes = 1, .min_tokens = 1 });
    defer d.close();
    var w_runner = Runner.init(t.allocator, t.io, d);
    defer w_runner.deinit();
    try w_runner.startThread();
    var pool = try Pool.init(t.allocator, .{ .families = &.{}, .page = 64 }, 64, 1, 0);
    defer pool.deinit();
    var hp = try @import("pagestore.zig").HostPool.init(t.allocator, &pool);
    defer hp.deinit();
    const ids: [64]i32 = @splat(1);
    for (0..32) |iter| {
        const kp: [16]u8 = @splat(@truncate(iter +% 0x41));
        const kc: [16]u8 = @splat(@truncate(iter +% 0xc1));
        var nb: [48]u8 = undefined;
        const nlen = (std.fmt.bufPrint(nb[0..47], "{x}.tfs", .{&kp}) catch unreachable).len;
        nb[nlen] = 0;
        const p_name: [:0]const u8 = nb[0..nlen :0];
        try t.expectEqual(linux.E.SUCCESS, linux.errno(linux.mkdirat(d.dir.handle, p_name, 0o700)));
        defer _ = linux.unlinkat(d.dir.handle, p_name, linux.AT.REMOVEDIR);
        const addr = linux.mmap(null, 4096, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        try t.expectEqual(linux.E.SUCCESS, linux.errno(addr));
        const raw: [*]align(4096) u8 = @ptrFromInt(addr);
        const jp: *Job = @ptrCast(raw);
        jp.* = .{ .kind = .park, .entry = 0, .src = .{ .key = kp, .tag = 1, .page = 64, .pos = 64, .npages = 1, .ids = &ids, .store = hp.store(), .families = &.{}, .pages = &.{} } };
        var jc: Job = .{ .kind = .park, .entry = 1, .base_pending = true, .src = .{ .key = kc, .base = kp, .tag = 1, .page = 64, .pos = 64, .npages = 1, .ids = &ids, .store = hp.store(), .families = &.{}, .pages = &.{} } };
        try w_runner.submitAfter(jp, null);
        try w_runner.submitAfter(&jc, jp);
        if (iter & 1 == 0) {
            while (!jp.done()) std.atomic.spinLoopHint();
        } else {
            w_runner.wait(jp);
        }
        try t.expectEqual(linux.E.SUCCESS, linux.errno(linux.munmap(raw, 4096)));
        w_runner.wait(&jc);
        try t.expectEqual(@as(?anyerror, error.NoBase), jc.err);
        try t.expect(jc.base_failed.load(.acquire));
    }
}
