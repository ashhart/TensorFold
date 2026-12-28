//! Parks and restores off the round: a tier thread runs each job's file I/O until the plan settles it (Store.settle).

const std = @import("std");
const Io = std.Io;
const disk_mod = @import("disk.zig");
const Disk = disk_mod.Disk;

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
    /// restore: files base first, the sink, the bounded state read
    extents: []disk_mod.Extent = &.{},
    sink: disk_mod.ReadSink = undefined,
    restored: ?disk_mod.Restored = null,
    /// restore: the slot it fills
    slot: u32 = 0,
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

    fn run(j: *Job, d: *Disk, io: Io) void {
        j.state.store(.running, .release);
        const t0 = Io.Clock.awake.now(io).toNanoseconds();
        j.err = switch (j.kind) {
            .park => if (d.writeFile(&j.src)) |n| blk: {
                j.size = n;
                break :blk null;
            } else |e| e,
            .restore => j.restore(d),
        };
        j.elapsed_ns = @intCast(Io.Clock.awake.now(io).toNanoseconds() - t0);
        j.state.store(if (j.err == null) .done else .failed, .release);
    }

    fn restore(j: *Job, d: *Disk) ?anyerror {
        for (j.extents, 0..) |e, i| {
            const last = i + 1 == j.extents.len;
            const r = d.readFile(e, &j.sink, last) catch |err| return err;
            if (last) j.restored = r;
        }
        j.sink.store.publish() catch |err| return err;
        return null;
    }
};

/// The tier thread and its queue (null thread: jobs run inline).
pub const Runner = struct {
    gpa: std.mem.Allocator,
    io: Io,
    disk: *Disk,
    thread: ?std.Thread = null,
    queue: std.ArrayList(*Job) = .empty,
    head: usize = 0,
    mutex: Io.Mutex = .init,
    work: Io.Condition = .init, // the tier thread alone waits here: a job queued, or stop
    finished: Io.Condition = .init, // waiters for a job: broadcast after each one, never waited on with a timeout
    stop: bool = false,

    pub fn init(gpa: std.mem.Allocator, io: Io, d: *Disk) Runner {
        return .{ .gpa = gpa, .io = io, .disk = d };
    }

    /// Starts the tier thread: jobs then run off the caller's thread.
    pub fn startThread(r: *Runner) !void {
        if (r.thread != null) return;
        r.thread = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, loop, .{r});
    }

    pub fn deinit(r: *Runner) void {
        if (r.thread) |t| {
            r.mutex.lockUncancelable(r.io);
            r.stop = true;
            r.work.broadcast(r.io);
            r.mutex.unlock(r.io);
            t.join();
        }
        r.queue.deinit(r.gpa);
    }

    pub fn submit(r: *Runner, j: *Job) !void {
        if (r.thread == null) return j.run(r.disk, r.io);
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        if (r.head == r.queue.items.len) {
            r.queue.clearRetainingCapacity();
            r.head = 0;
        }
        try r.queue.append(r.gpa, j);
        r.work.signal(r.io);
    }

    /// Waits for a job (the plan settles it next): its state is stored before the thread broadcasts under the mutex.
    pub fn wait(r: *Runner, j: *Job) void {
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        while (!j.done()) r.finished.waitUncancelable(r.io, &r.mutex);
    }

    /// Whether queued job `prev` must run before queued restore `cand` (same entry or a park writing a key `cand` reads).
    fn blocksRestore(prev: *const Job, cand: *const Job) bool {
        if (prev.entry == cand.entry or (prev.kind == .restore and prev.slot == cand.slot)) return true;
        if (prev.kind == .park) {
            for (cand.extents) |ext| {
                if (std.mem.eql(u8, &ext.key, &prev.src.key)) return true;
            }
        }
        return false;
    }

    /// A foreground read can pass unrelated writes, but its entry, target slot and base files must be ready.
    fn nextIndex(r: *const Runner) usize {
        var i = r.head;
        while (i < r.queue.items.len) : (i += 1) {
            const cand = r.queue.items[i];
            if (cand.kind != .restore) continue;
            var blocked = false;
            for (r.queue.items[r.head..i]) |prev| {
                if (blocksRestore(prev, cand)) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) return i;
        }
        return r.head;
    }

    /// Pops the next job while preserving relative FIFO order of any skipped queued parks. Caller holds `mutex`.
    fn popNext(r: *Runner) *Job {
        const pick = r.nextIndex();
        const picked = r.queue.items[pick];
        if (pick > r.head) {
            std.mem.copyBackwards(*Job, r.queue.items[r.head + 1 .. pick + 1], r.queue.items[r.head..pick]);
        }
        r.head += 1;
        return picked;
    }

    fn loop(r: *Runner) void {
        while (true) {
            const j = blk: {
                r.mutex.lockUncancelable(r.io);
                defer r.mutex.unlock(r.io);
                while (r.head == r.queue.items.len and !r.stop) r.work.waitUncancelable(r.io, &r.mutex);
                if (r.head == r.queue.items.len) return;
                break :blk r.popNext();
            };
            j.run(r.disk, r.io);
            r.mutex.lockUncancelable(r.io);
            r.finished.broadcast(r.io);
            r.mutex.unlock(r.io);
        }
    }
};

test "runner popNext prioritizes non-conflicting restores while preserving park FIFO and key/entry barriers" {
    const testing = std.testing;
    const gpa = testing.allocator;
    var dummy_disk: Disk = undefined;
    var r = Runner.init(gpa, testing.io, &dummy_disk);
    defer r.deinit();

    const k1: @import("prefix.zig").Digest = @splat(1);
    const k2: @import("prefix.zig").Digest = @splat(2);
    const k3: @import("prefix.zig").Digest = @splat(3);
    const k4: @import("prefix.zig").Digest = @splat(4);
    const k9: @import("prefix.zig").Digest = @splat(9);

    var p1: Job = .{ .kind = .park, .entry = 1 };
    p1.src.key = k1;
    var p2: Job = .{ .kind = .park, .entry = 2 };
    p2.src.key = k2;
    var p3: Job = .{ .kind = .park, .entry = 3 };
    p3.src.key = k3;
    var ext9 = [_]disk_mod.Extent{.{ .key = k9, .first_page = 0, .lo = 0, .hi = 1 }};
    var r_free: Job = .{ .kind = .restore, .entry = 9, .slot = 1, .extents = &ext9 };
    var ext_k2 = [_]disk_mod.Extent{.{ .key = k2, .first_page = 0, .lo = 0, .hi = 1 }};
    var r_same_key: Job = .{ .kind = .restore, .entry = 10, .slot = 2, .extents = &ext_k2 };
    var ext4 = [_]disk_mod.Extent{.{ .key = k4, .first_page = 0, .lo = 0, .hi = 1 }};
    var r_same_entry: Job = .{ .kind = .restore, .entry = 3, .slot = 3, .extents = &ext4 };

    var shared_slot = r_free;
    shared_slot.slot = r_same_key.slot;
    try testing.expect(Runner.blocksRestore(&r_same_key, &shared_slot));

    try r.queue.appendSlice(gpa, &.{ &p1, &p2, &p3, &r_same_key, &r_same_entry, &r_free });
    // The last restore alone can run without waiting for either park.
    try testing.expectEqual(&r_free, r.popNext());
    // Remaining queue preserves exact FIFO order: [p1, p2, p3, r_same_key, r_same_entry].
    try testing.expectEqual(&p1, r.popNext());
    try testing.expectEqual(&p2, r.popNext());
    // Now p2 is gone, so r_same_key is unblocked and jumps ahead of p3!
    try testing.expectEqual(&r_same_key, r.popNext());
    // r_same_entry is still blocked by p3, so p3 runs next, then r_same_entry.
    try testing.expectEqual(&p3, r.popNext());
    try testing.expectEqual(&r_same_entry, r.popNext());
    try testing.expectEqual(r.queue.items.len, r.head);
}
