//! Opt-in residency mutation deltas and completed boundary submissions; no GPU work or waits.
const std = @import("std");
const objc = @import("objc.zig");
const darwin = @import("builtin").os.tag.isDarwin();
const Lock = if (darwin) std.c.os_unfair_lock else std.atomic.Mutex;

pub const Kind = enum { restore, release, idle };
pub const Counts = struct { joins: u64 = 0, leaves: u64 = 0, commits: u64 = 0 };
pub const Line = struct { seq: u64, kind: Kind, counts: Counts, commit: f64, gpu: [2]f64, wait: ?f64 };

pub const Trace = struct {
    allocator: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    mutex: Lock = if (darwin) .{} else .unlocked,
    counts: Counts = .{},
    seq: u64 = 0,
    now: *const fn () f64,
    write: *const fn (Line) void,

    pub fn create(a: std.mem.Allocator, now: *const fn () f64) !*Trace {
        const t = try a.create(Trace);
        t.* = .{ .allocator = a, .now = now, .write = log };
        _ = now(); // initialize the clock before the idle ticker can read it
        return t;
    }

    fn lock(t: *Trace) void {
        if (darwin) std.c.os_unfair_lock_lock(&t.mutex) else while (!t.mutex.tryLock()) std.atomic.spinLoopHint();
    }

    fn unlock(t: *Trace) void {
        if (darwin) std.c.os_unfair_lock_unlock(&t.mutex) else t.mutex.unlock();
    }

    pub fn retain(t: *Trace) void {
        _ = t.refs.fetchAdd(1, .monotonic);
    }

    pub fn release(t: *Trace) void {
        if (t.refs.fetchSub(1, .acq_rel) == 1) t.allocator.destroy(t);
    }

    /// Count actual Metal set operations, not duplicate joins or a no-op flush.
    pub fn note(t: *Trace, comptime field: []const u8) void {
        t.lock();
        defer t.unlock();
        @field(t.counts, field) += 1;
    }

    /// Deltas end at emission, so an asynchronous idle completion shares the same ordered line sequence.
    pub fn emit(t: *Trace, kind: Kind, commit: f64, gpu: [2]f64, wait: ?f64) void {
        t.lock();
        defer t.unlock();
        t.seq += 1;
        t.write(.{ .seq = t.seq, .kind = kind, .counts = t.counts, .commit = commit, .gpu = gpu, .wait = wait });
        t.counts = .{};
    }

    /// Metal copies this stack block; its retained trace outlives the engine if the idle buffer finishes later.
    pub fn idle(t: *Trace, buffer: objc.Id, commit: f64) void {
        if (comptime !darwin) return;
        t.retain();
        const block: Completion = .{ .isa = &_NSConcreteStackBlock, .trace = t, .commit = commit };
        objc.msg(void, buffer, "addCompletedHandler:", .{&block});
    }
};

fn log(l: Line) void {
    const wait = if (l.wait) |w| w * 1e3 else 0;
    std.log.info("glm boundary: seq {d} kind {s} joins {d} leaves {d} commits {d} commit_s {d:.6} gpu_start_s {d:.6} gpu_end_s {d:.6} wait_ms {d:.3} waited {}", .{ l.seq, @tagName(l.kind), l.counts.joins, l.counts.leaves, l.counts.commits, l.commit, l.gpu[0], l.gpu[1], wait, l.wait != null });
}

const Descriptor = extern struct { reserved: c_ulong = 0, size: c_ulong, signature: [*:0]const u8 };
const completion_descriptor: Descriptor = .{ .size = @sizeOf(Completion), .signature = "v16@?0@8" };
extern const _NSConcreteStackBlock: anyopaque;
const Completion = extern struct {
    isa: *const anyopaque,
    flags: c_int = 1 << 30,
    reserved: c_int = 0,
    invoke: *const fn (*const Completion, objc.Id) callconv(.c) void = completed,
    descriptor: *const Descriptor = &completion_descriptor,
    trace: *Trace,
    commit: f64,
};

fn completed(block: *const Completion, buffer: objc.Id) callconv(.c) void {
    const t = block.trace;
    defer t.release();
    t.emit(.idle, block.commit, .{ objc.msg(f64, buffer, "GPUStartTime", .{}), objc.msg(f64, buffer, "GPUEndTime", .{}) }, null);
}

const Recorded = struct {
    var lines: [2]Line = undefined;
    var n: usize = 0;
    fn now() f64 {
        return 1;
    }
    fn write(l: Line) void {
        lines[n] = l;
        n += 1;
    }
};

test "residency trace: deltas drain per line and an idle callback owns the trace past engine release" {
    const t = try Trace.create(std.testing.allocator, Recorded.now);
    t.write = Recorded.write;
    Recorded.n = 0;
    t.note("joins");
    t.note("joins");
    t.note("commits");
    t.emit(.restore, 1, .{ 2, 3 }, 0.5);
    t.retain(); // the reference an idle completion holds
    t.release(); // engine closes before that completion
    t.emit(.idle, 4, .{ 5, 6 }, null);
    t.release();
    try std.testing.expectEqual(@as(usize, 2), Recorded.n);
    try std.testing.expectEqual(Counts{ .joins = 2, .commits = 1 }, Recorded.lines[0].counts);
    try std.testing.expectEqual(Counts{}, Recorded.lines[1].counts);
    try std.testing.expectEqual(@as(u64, 2), Recorded.lines[1].seq);
    try std.testing.expectEqual(@as(?f64, null), Recorded.lines[1].wait);
}
