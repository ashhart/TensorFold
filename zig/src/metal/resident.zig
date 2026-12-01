//! A served model's buffers in residency sets on its queue, kept wired by the idle keepalive, inside its load limit.
const std = @import("std");
const runtime = @import("metal.zig");
const cache_fit = runtime.ResidencySet;

/// macOS unwires GPU memory after ~1-2 s idle and a request re-wires it all: keepalive ticks use the sets.
pub const Resident = Owner(runtime);
pub const Fields = @import("resident_fields.zig").Fields;
pub const fields = Fields(runtime);
const tracing = @import("residency_trace.zig");
pub const trace = tracing;

pub fn Owner(comptime Metal: type) type {
    const mtl = Metal;
    return struct {
        const Self = @This();
        const Weights = Held(mtl.ResidencySet, mtl.Buffer);
        held: Weights,
        io: std.Io,
        mutex: std.Io.Mutex = .init,
        work: mtl.Queue,
        scratch: mtl.Buffer, // inside a part: the keepalive's tick copies 16 bytes within it

        /// Optional host hook run after limit admission and before requestResidency() wires allocations.
        pub const PreTouch = struct {
            ctx: *anyopaque,
            run: *const fn (ctx: *anyopaque) void,
        };

        /// Hold the buffers on the queue, or log a refusal when they exceed the 70% limit.
        pub fn hold(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, work: mtl.Queue, buffers: []const mtl.Buffer, name: []const u8) !?Self {
            return holdUnderWithPreTouch(gpa, io, device, work, buffers, name, null, null);
        }

        /// As hold, under a family's validated load limit when supplied, keeping the margin inside it.
        pub fn holdUnder(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, work: mtl.Queue, buffers: []const mtl.Buffer, name: []const u8, limit: ?u64) !?Self {
            return holdUnderWithPreTouch(gpa, io, device, work, buffers, name, limit, null);
        }

        /// As holdUnder, invoking an optional host first-touch hook before requestResidency() wires the set.
        pub fn holdUnderWithPreTouch(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, work: mtl.Queue, buffers: []const mtl.Buffer, name: []const u8, limit: ?u64, pre_touch: ?PreTouch) !?Self {
            var parts: Weights.Split = .{};
            errdefer parts.deinit();
            const want = Weights.Split.countFor(buffers, mtl.ResidencySet.totalRam());
            while (parts.n < want) : (parts.n += 1) parts.sets[parts.n] = try device.residencySet(buffers.len + 1);
            const scratch = try device.buffer(64, mtl.ResourceOptions.shared);
            errdefer scratch.deinit();
            var held = try Weights.initUnder(gpa, io, parts, buffers, scratch, name, mtl.ResidencySet.totalRam(), limit) orelse {
                scratch.deinit();
                parts.deinit();
                return null;
            };
            errdefer held.deinit();
            if (pre_touch) |hook| hook.run(hook.ctx);
            for (held.parts.used()) |set| {
                set.requestResidency();
                work.addResidencySet(set);
            }
            if (limit) |n| {
                std.log.info("{s}: {d:.1} GiB kept wired between requests, inside the {d:.1} GiB load limit", .{ name, mtl.ResidencySet.gibs(held.bytes), mtl.ResidencySet.gibs(@min(n, held.ram.?)) });
            } else std.log.info("{s}: {d:.1} GiB kept wired between requests, inside 70% of {d:.0} GiB of RAM", .{ name, mtl.ResidencySet.gibs(held.bytes), mtl.ResidencySet.gibs(held.ram.?) });
            return .{ .held = held, .io = io, .work = work, .scratch = scratch };
        }

        /// Buffers made later join the sets at the next flush, if they fit beside what they hold; else they stay out.
        pub fn add(r: *Self, buffers: []const mtl.Buffer) void {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            _ = r.held.join(buffers);
        }

        /// `add`, committed now: buffers the next round reads (a stream's slot), so no round mixes them with the sets'.
        pub fn addNow(r: *Self, buffers: []const mtl.Buffer) void {
            _ = r.tryAddNow(buffers);
        }

        /// A bounded join committed before returning; false leaves every new buffer outside the owner.
        pub fn tryAddNow(r: *Self, buffers: []const mtl.Buffer) bool {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            if (!r.held.join(buffers)) return false;
            r.held.flush();
            return true;
        }

        /// A buffer about to be freed leaves its set now: the set holds its own reference until a commit drops it.
        pub fn remove(r: *Self, buffer: mtl.Buffer) void {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            r.held.leave(buffer);
        }

        /// Commit several departures before their buffers change purgeable state or leave wired storage.
        pub fn removeNow(r: *Self, buffers: []const mtl.Buffer) void {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            for (buffers) |buffer| r.held.leave(buffer);
            r.held.flush();
        }

        /// Follow later allocations and frees; the Resident must stay at the same address.
        pub fn follow(r: *Self) mtl.ResidencySet.Follow {
            return .{ .ctx = r, .join = joinOne, .leave = leaveOne };
        }

        fn joinOne(ctx: *anyopaque, buffer: mtl.Buffer) void {
            const r: *Self = @ptrCast(@alignCast(ctx));
            r.add(&.{buffer});
        }

        fn leaveOne(ctx: *anyopaque, buffer: mtl.Buffer) void {
            const r: *Self = @ptrCast(@alignCast(ctx));
            r.remove(buffer);
        }

        fn flushFn(ctx: *anyopaque) void {
            const r: *Self = @ptrCast(@alignCast(ctx));
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            r.held.flush();
        }

        fn lockFn(ctx: *anyopaque) void {
            const r: *Self = @ptrCast(@alignCast(ctx));
            r.mutex.lockUncancelable(r.io);
        }

        fn unlockFn(ctx: *anyopaque) void {
            const r: *Self = @ptrCast(@alignCast(ctx));
            r.mutex.unlock(r.io);
        }

        /// Flush waiting joins and commit a small blit through the sets; the Resident must stay put.
        pub fn target(r: *Self) mtl.keepalive.Target {
            return .{ .queue = r.work, .sets = r.sets(), .scratch = r.scratch, .flush = .{ .ctx = r, .run = flushFn }, .hold = .{ .ctx = r, .lock = lockFn, .unlock = unlockFn } };
        }

        /// The parts the buffers are spread over; the Resident must stay put.
        pub fn sets(r: *const Self) []const mtl.ResidencySet {
            return r.held.parts.used();
        }

        /// Detach the residency set from a faulted queue and attach it to a replacement queue.
        pub fn rebindQueue(r: *Self, new_queue: mtl.Queue) void {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            r.work.removeResidencySet(r.held.set);
            r.work = new_queue;
            r.work.addResidencySet(r.held.set);
        }

        pub fn deinit(r: *Self) void {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            for (r.held.parts.used()) |set| r.work.removeResidencySet(set);
            r.held.deinit();
            r.held.parts.deinit();
            r.scratch.deinit();
        }
    };
}

/// Sets used as one, each buffer in the lightest: one set holding most of RAM stalls requests at submit (#5556).
pub fn Parts(comptime Set: type, comptime Buf: type) type {
    return struct {
        const Self = @This();
        pub const max = 6;
        sets: [max]Set = undefined,
        n: usize = 0,
        bytes: [max]u64 = @splat(0),
        dirty: [max]bool = @splat(false),

        /// One part per eighth of RAM the buffers fill, up to six; later joins spread over the same parts.
        pub fn countFor(buffers: []const Buf, ram: ?u64) usize {
            const part = (ram orelse return 1) / 8;
            if (part == 0) return 1;
            var total: u64 = 0;
            for (buffers) |b| total +|= b.length();
            return std.math.clamp(std.math.divCeil(u64, total, part) catch 1, 1, max);
        }

        /// A single part: tests and owners that do not split.
        pub fn one(set: Set) Self {
            var p: Self = .{ .n = 1 };
            p.sets[0] = set;
            return p;
        }

        pub fn used(p: *const Self) []const Set {
            return p.sets[0..p.n];
        }

        /// `b` into the lightest part, staged until the next commit; the part's index, for its removal.
        pub fn add(p: *Self, b: Buf) u8 {
            var i: usize = 0;
            for (1..p.n) |j| if (p.bytes[j] < p.bytes[i]) {
                i = j;
            };
            p.sets[i].add(b);
            p.bytes[i] += b.length();
            p.dirty[i] = true;
            return @intCast(i);
        }

        /// `b` out of part `i`, where `add` put it.
        pub fn remove(p: *Self, b: Buf, i: u8) void {
            std.debug.assert(i < p.n);
            p.sets[i].remove(b);
            p.bytes[i] -= b.length();
            p.dirty[i] = true;
        }

        /// Commit only the parts whose members changed.
        pub fn commit(p: *Self) void {
            for (p.sets[0..p.n], p.dirty[0..p.n]) |set, *d| if (d.*) {
                set.commit();
                d.* = false;
            };
        }

        pub fn deinit(p: *Self) void {
            for (p.sets[0..p.n]) |set| set.deinit();
            p.n = 0;
        }
    };
}

/// What the parts hold and what waits to join them, inside the load limit (`Set` is a counting fake in tests).
pub fn Held(comptime Set: type, comptime Buf: type) type {
    return struct {
        const Self = @This();
        pub const Split = Parts(Set, Buf);
        const Member = struct { bytes: u64, part: ?u8 }; // null: waiting to join

        gpa: std.mem.Allocator,
        io: std.Io,
        parts: Split,
        trace: ?*tracing.Trace = null,
        name: []const u8,
        ram: ?u64,
        limit: ?u64 = null,
        bytes: u64 = 0, // the parts' buffers and those waiting to join them: what the bound counts
        members: std.AutoHashMapUnmanaged(usize, Member) = .empty,
        joining: std.ArrayList(Buf) = .empty, // added and committed at the next flush, never during a request
        mutex: std.Io.Mutex = .init, // the engine's thread joins and leaves, the keepalive's ticker flushes

        /// `buffers` and `extra` in `parts`, committed, if together they fit; else null and nothing is added.
        pub fn init(gpa: std.mem.Allocator, io: std.Io, parts: Split, buffers: []const Buf, extra: Buf, name: []const u8, ram: ?u64) !?Self {
            return initUnder(gpa, io, parts, buffers, extra, name, ram, null);
        }

        /// A family-selected ceiling applies at creation and to every later join.
        pub fn initUnder(gpa: std.mem.Allocator, io: std.Io, parts: Split, buffers: []const Buf, extra: Buf, name: []const u8, ram: ?u64, limit: ?u64) !?Self {
            var h: Self = .{ .gpa = gpa, .io = io, .parts = parts, .name = name, .ram = ram, .limit = limit };
            errdefer h.members.deinit(gpa);
            try h.members.ensureTotalCapacity(gpa, @intCast(buffers.len + 1));
            for (buffers) |b| h.remember(b);
            h.remember(extra);
            if (!runtime.ResidencySet.fitsUnder(0, h.bytes, ram, limit)) {
                runtime.ResidencySet.refusedUnder(name, 0, h.bytes, ram, limit);
                h.members.deinit(gpa);
                return null;
            }
            for (buffers) |b| h.place(b);
            h.place(extra);
            h.commitParts();
            return h;
        }

        /// Commit the changed parts, counting each real set commit for an opt-in trace.
        fn commitParts(h: *Self) void {
            if (h.trace) |t| for (h.parts.dirty[0..h.parts.n]) |d| if (d) t.note("commits");
            h.parts.commit();
        }

        fn remember(h: *Self, b: Buf) void {
            const gop = h.members.getOrPutAssumeCapacity(key(b));
            if (gop.found_existing) return;
            gop.value_ptr.* = .{ .bytes = b.length(), .part = null };
            h.bytes +|= b.length();
        }

        fn place(h: *Self, b: Buf) void {
            const member = h.members.getPtr(key(b)).?;
            if (member.part != null) return;
            member.part = h.parts.add(b);
            if (h.trace) |t| t.note("joins");
        }

        /// `buffers` (those not yet members) wait to join, if they fit beside the parts; false: refused, logged.
        pub fn join(h: *Self, buffers: []const Buf) bool {
            h.mutex.lockUncancelable(h.io);
            defer h.mutex.unlock(h.io);
            var unique: std.AutoHashMapUnmanaged(usize, void) = .empty;
            defer unique.deinit(h.gpa);
            var more: u64 = 0;
            for (buffers) |b| if (!h.members.contains(key(b))) {
                const entry = unique.getOrPut(h.gpa, key(b)) catch return false;
                if (!entry.found_existing) more +|= b.length();
            };
            if (more == 0) return true;
            if (!runtime.ResidencySet.fitsUnder(h.bytes, more, h.ram, h.limit)) {
                runtime.ResidencySet.refusedUnder(h.name, h.bytes, more, h.ram, h.limit);
                return false;
            }
            h.members.ensureUnusedCapacity(h.gpa, unique.count()) catch return false;
            h.joining.ensureUnusedCapacity(h.gpa, unique.count()) catch return false;
            for (buffers) |b| {
                const gop = h.members.getOrPutAssumeCapacity(key(b));
                if (gop.found_existing) continue;
                gop.value_ptr.* = .{ .bytes = b.length(), .part = null };
                h.joining.appendAssumeCapacity(b);
            }
            h.bytes += more;
            return true;
        }

        /// `b` leaves before its owner frees it: out of its part with a commit of its own, or off the waiting list.
        pub fn leave(h: *Self, b: Buf) void {
            h.mutex.lockUncancelable(h.io);
            defer h.mutex.unlock(h.io);
            const m = h.members.fetchRemove(key(b)) orelse return;
            h.bytes -= m.value.bytes;
            if (m.value.part) |i| {
                h.parts.remove(b, i);
                if (h.trace) |t| t.note("leaves");
                h.commitParts(); // nothing else is staged, so this drops only the part's reference to `b`
                return;
            }
            for (h.joining.items, 0..) |w, i| if (key(w) == key(b)) {
                _ = h.joining.swapRemove(i);
                break;
            };
        }

        /// The waiting buffers added and committed: the keepalive's tick, while no request runs.
        pub fn flush(h: *Self) void {
            h.mutex.lockUncancelable(h.io);
            defer h.mutex.unlock(h.io);
            if (h.joining.items.len == 0) return;
            for (h.joining.items) |b| {
                h.members.getPtr(key(b)).?.part = h.parts.add(b);
                if (h.trace) |t| t.note("joins");
            }
            h.commitParts();
            h.joining.clearRetainingCapacity();
        }

        pub fn deinit(h: *Self) void {
            h.members.deinit(h.gpa);
            h.joining.deinit(h.gpa);
        }

        fn key(b: Buf) usize {
            return @intFromPtr(b.id);
        }
    };
}

/// A residency set that counts what it is asked: the CPU tests' stand-in for Metal's.
const Fake = struct {
    adds: u32 = 0,
    removes: u32 = 0,
    commits: u32 = 0,

    fn add(f: *Fake, _: Buffer) void {
        f.adds += 1;
    }

    fn remove(f: *Fake, _: Buffer) void {
        f.removes += 1;
    }

    fn commit(f: *Fake) void {
        f.commits += 1;
    }

    const Buffer = struct {
        id: *const u8,
        len: u64,

        fn length(b: Buffer) u64 {
            return b.len;
        }
    };
};

const FakeSet = struct {
    f: *Fake,

    pub fn add(s: FakeSet, b: Fake.Buffer) void {
        s.f.add(b);
    }

    pub fn remove(s: FakeSet, b: Fake.Buffer) void {
        s.f.remove(b);
    }

    pub fn commit(s: FakeSet) void {
        s.f.commit();
    }
};

test "a set is built only inside the 70% limit, and never when RAM could not be read" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const GiB = cache_fit.GiB;
    const ids: [4]u8 = .{ 0, 1, 2, 3 };
    const big = [_]Fake.Buffer{ .{ .id = &ids[0], .len = 100 * GiB }, .{ .id = &ids[1], .len = 72 * GiB } };
    const scratch: Fake.Buffer = .{ .id = &ids[3], .len = 64 };
    var f: Fake = .{};
    const H = Held(FakeSet, Fake.Buffer);
    try std.testing.expect((try H.init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &big, scratch, "test", 240 * GiB)) == null);
    try std.testing.expect((try H.init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &big, scratch, "test", null)) == null);
    try std.testing.expectEqual(Fake{}, f); // a refused set adds and commits nothing
    var h = (try H.init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &big, scratch, "test", 256 * GiB)).?;
    defer h.deinit();
    try std.testing.expectEqual(Fake{ .adds = 3, .commits = 1 }, f);
    try std.testing.expectEqual(172 * GiB + 64, h.bytes);
    const huge = [_]Fake.Buffer{ .{ .id = &ids[0], .len = std.math.maxInt(u64) }, .{ .id = &ids[1], .len = std.math.maxInt(u64) } };
    try std.testing.expect((try H.init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &huge, scratch, "test", 256 * GiB)) == null); // counts saturate
}

test "buffers made later wait for a flush inside the limit, and leave at once before they are freed" {
    const GiB = cache_fit.GiB;
    const ids: [8]u8 = @splat(0);
    const weights = [_]Fake.Buffer{.{ .id = &ids[0], .len = 172 * GiB }};
    const scratch: Fake.Buffer = .{ .id = &ids[1], .len = 64 };
    const state: Fake.Buffer = .{ .id = &ids[2], .len = 2 * GiB };
    const partials: Fake.Buffer = .{ .id = &ids[3], .len = 4 * GiB };
    const late: Fake.Buffer = .{ .id = &ids[4], .len = GiB };
    var f: Fake = .{};
    var h = (try Held(FakeSet, Fake.Buffer).init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &weights, scratch, "test", 256 * GiB)).?;
    defer h.deinit();
    f = .{};
    try std.testing.expect(h.join(&.{state})); // 174 GiB with the margin: inside 179.2
    try std.testing.expect(h.join(&.{state})); // a member already: counted once
    try std.testing.expectEqual(172 * GiB + 64 + 2 * GiB, h.bytes);
    try std.testing.expectEqual(Fake{}, f); // nothing touches the set until the flush
    try std.testing.expect(!h.join(&.{partials})); // 4 GiB more passes the limit: refused, not counted
    try std.testing.expectEqual(172 * GiB + 64 + 2 * GiB, h.bytes);
    h.flush();
    try std.testing.expectEqual(Fake{ .adds = 1, .commits = 1 }, f);
    h.flush(); // nothing waits: no commit
    try std.testing.expectEqual(@as(u32, 1), f.commits);
    try std.testing.expect(h.join(&.{late}));
    h.leave(late); // freed before any flush: off the waiting list, the set untouched
    try std.testing.expectEqual(Fake{ .adds = 1, .commits = 1 }, f);
    h.leave(state); // in the set: removed with a commit of its own, so its memory goes when its owner frees it
    try std.testing.expectEqual(Fake{ .adds = 1, .removes = 1, .commits = 2 }, f);
    h.leave(partials); // never a member: nothing
    try std.testing.expectEqual(172 * GiB + 64, h.bytes);
    h.flush();
    try std.testing.expectEqual(Fake{ .adds = 1, .removes = 1, .commits = 2 }, f);
    try std.testing.expect(h.join(&.{partials})); // room again once the state left
    const slot: Fake.Buffer = .{ .id = &ids[5], .len = GiB };
    f = .{};
    if (h.join(&.{slot})) h.flush(); // Resident.addNow: a slot's commit takes what waits with it
    try std.testing.expectEqual(Fake{ .adds = 2, .commits = 1 }, f);
}

test "a join whose bookkeeping cannot grow refuses whole: nothing counted, staged or added, and a later join works" {
    const GiB = cache_fit.GiB;
    const ids: [40]u8 = @splat(0);
    const weights = [_]Fake.Buffer{.{ .id = &ids[0], .len = 100 * GiB }};
    const scratch: Fake.Buffer = .{ .id = &ids[1], .len = 64 };
    var later: [32]Fake.Buffer = undefined; // enough to make both the member map and the waiting list grow
    for (&later, 0..) |*b, i| b.* = .{ .id = &ids[2 + i], .len = 1 << 20 };
    var at: usize = 0;
    while (true) : (at += 1) { // fail each allocation the join makes in turn, until one join needs no more
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
        var f: Fake = .{};
        var h = (try Held(FakeSet, Fake.Buffer).init(failing.allocator(), std.testing.io, .one(.{ .f = &f }), &weights, scratch, "test", 256 * GiB)).?;
        defer h.deinit();
        const before = h.bytes;
        f = .{};
        failing.fail_index = failing.alloc_index + at;
        if (h.join(&later)) {
            try std.testing.expect(at >= 1); // the first allocation failing must have refused the join
            break;
        }
        try std.testing.expectEqual(before, h.bytes);
        try std.testing.expectEqual(@as(usize, 0), h.joining.items.len);
        try std.testing.expectEqual(@as(u32, 2), h.members.count());
        h.flush();
        try std.testing.expectEqual(Fake{}, f); // the set never saw a refused buffer
        failing.fail_index = std.math.maxInt(usize);
        try std.testing.expect(h.join(&later));
        h.flush();
        try std.testing.expectEqual(Fake{ .adds = later.len, .commits = 1 }, f);
        for (later) |b| h.leave(b); // members now: each leaves with a commit of its own before its owner frees it
        try std.testing.expectEqual(Fake{ .adds = later.len, .removes = later.len, .commits = 1 + later.len }, f);
        try std.testing.expectEqual(before, h.bytes);
    }
}

test "an operator load ceiling holds the shared host and stays in force for later buffers" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const GiB = cache_fit.GiB;
    const ids: [4]u8 = @splat(0);
    const buffers = [_]Fake.Buffer{.{ .id = &ids[0], .len = 194 * GiB }};
    const scratch: Fake.Buffer = .{ .id = &ids[1], .len = 64 };
    const state: Fake.Buffer = .{ .id = &ids[2], .len = 3 * GiB };
    const more: Fake.Buffer = .{ .id = &ids[3], .len = GiB };
    const cap: u64 = 214_700_000_000;
    const H = Held(FakeSet, Fake.Buffer);
    var f: Fake = .{};
    try std.testing.expect((try H.init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &buffers, scratch, "test", 256 * GiB)) == null);
    try std.testing.expect((try H.initUnder(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &buffers, scratch, "test", null, cap)) == null);
    try std.testing.expectEqual(Fake{}, f);
    const opened = try H.initUnder(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &buffers, scratch, "test", 256 * GiB, cap);
    try std.testing.expect(opened != null);
    var h = opened.?;
    defer h.deinit();
    try std.testing.expectEqual(Fake{ .adds = 2, .commits = 1 }, f);
    try std.testing.expectEqual(cap, h.limit.?);
    f = .{};
    try std.testing.expect(h.join(&.{state}));
    try std.testing.expect(!h.join(&.{more}));
    try std.testing.expectEqual(197 * GiB + 64, h.bytes);
    try std.testing.expectEqual(Fake{}, f);
    h.flush();
    try std.testing.expectEqual(Fake{ .adds = 1, .commits = 1 }, f);
    h.leave(state);
    try std.testing.expectEqual(Fake{ .adds = 1, .removes = 1, .commits = 2 }, f);
    try std.testing.expect(h.join(&.{more}));
    try std.testing.expectEqual(195 * GiB + 64, h.bytes);
}

test "an explicit residency ceiling keeps the margin, RAM backstop and overflow checks" {
    const gib: u64 = 1 << 30;
    const ram = 256 * gib;
    const cap: u64 = 214_700_000_000;
    for ([_]u64{ 1787, 1798, 1826, 1940 }) |tenths| {
        const bytes = tenths * gib / 10;
        try std.testing.expect(!runtime.ResidencySet.fits(0, bytes, ram));
        try std.testing.expect(runtime.ResidencySet.fitsUnder(0, bytes, ram, cap));
    }
    try std.testing.expect(runtime.ResidencySet.fitsUnder(0, cap - runtime.ResidencySet.margin, ram, cap));
    try std.testing.expect(!runtime.ResidencySet.fitsUnder(0, cap - runtime.ResidencySet.margin + 1, ram, cap));
    try std.testing.expect(!runtime.ResidencySet.fitsUnder(0, 1, null, cap));
    try std.testing.expect(!runtime.ResidencySet.fitsUnder(0, 1, ram, 0));
    try std.testing.expect(runtime.ResidencySet.fitsUnder(0, 8 * gib, ram, 10 * gib));
    try std.testing.expect(!runtime.ResidencySet.fitsUnder(0, 8 * gib + 1, ram, 10 * gib));
    try std.testing.expect(runtime.ResidencySet.fitsUnder(0, 254 * gib, ram, 512 * gib));
    try std.testing.expect(!runtime.ResidencySet.fitsUnder(0, 254 * gib + 1, ram, 512 * gib));
    const most = std.math.maxInt(u64);
    try std.testing.expect(!runtime.ResidencySet.fitsUnder(most - 16, 32, most, most));
}

test "residency allocation: aliased load buffers count once against the initial bound" {
    const gib = cache_fit.GiB;
    const ids: [2]u8 = @splat(0);
    const weights: Fake.Buffer = .{ .id = &ids[0], .len = 100 * gib };
    const scratch: Fake.Buffer = .{ .id = &ids[1], .len = 64 };
    var f: Fake = .{};
    const opened = try Held(FakeSet, Fake.Buffer).init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &.{ weights, weights }, scratch, "alias", 256 * gib);
    try std.testing.expect(opened != null);
    var h = opened.?;
    defer h.deinit();
    try std.testing.expectEqual(100 * gib + 64, h.bytes);
    try std.testing.expectEqual(@as(u32, 2), h.members.count());
    try std.testing.expectEqual(Fake{ .adds = 2, .commits = 1 }, f);
}

test "residency allocation: repeated later aliases consume room only once and release their own bytes" {
    const gib = cache_fit.GiB;
    const ids: [3]u8 = @splat(0);
    const weights: Fake.Buffer = .{ .id = &ids[0], .len = 100 * gib };
    const scratch: Fake.Buffer = .{ .id = &ids[1], .len = 64 };
    const cache: Fake.Buffer = .{ .id = &ids[2], .len = 45 * gib };
    var f: Fake = .{};
    var h = (try Held(FakeSet, Fake.Buffer).init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &.{weights}, scratch, "alias", 256 * gib)).?;
    defer h.deinit();
    try std.testing.expect(h.join(&.{ cache, cache, weights }));
    try std.testing.expectEqual(145 * gib + 64, h.bytes);
    h.flush();
    try std.testing.expectEqual(Fake{ .adds = 3, .commits = 2 }, f);
    h.leave(cache);
    try std.testing.expectEqual(100 * gib + 64, h.bytes);
    try std.testing.expect(h.join(&.{cache}));
    h.leave(cache);
    try std.testing.expectEqual(100 * gib + 64, h.bytes);
}

test "parts: a held model spreads over the lightest parts, and each join, flush or leave commits only its own part" {
    const GiB = cache_fit.GiB;
    var f: [3]Fake = .{ .{}, .{}, .{} };
    var parts: Held(FakeSet, Fake.Buffer).Split = .{ .n = 3 };
    for (parts.sets[0..3], &f) |*s, *x| s.* = .{ .f = x };
    const ids: [8]u8 = @splat(0);
    const weights = [_]Fake.Buffer{ .{ .id = &ids[0], .len = 30 * GiB }, .{ .id = &ids[1], .len = 30 * GiB }, .{ .id = &ids[2], .len = 20 * GiB } };
    const scratch: Fake.Buffer = .{ .id = &ids[3], .len = 64 };
    var h = (try Held(FakeSet, Fake.Buffer).init(std.testing.allocator, std.testing.io, parts, &weights, scratch, "test", 256 * GiB)).?;
    defer h.deinit();
    // one weight per part, the scratch beside the 20 GiB one
    try std.testing.expectEqual([3]Fake{ .{ .adds = 1, .commits = 1 }, .{ .adds = 1, .commits = 1 }, .{ .adds = 2, .commits = 1 } }, f);
    const state: Fake.Buffer = .{ .id = &ids[4], .len = 15 * GiB };
    try std.testing.expect(h.join(&.{state}));
    h.flush(); // into the third part, the lightest
    try std.testing.expectEqual([3]Fake{ .{ .adds = 1, .commits = 1 }, .{ .adds = 1, .commits = 1 }, .{ .adds = 3, .commits = 2 } }, f);
    h.leave(weights[0]); // out of the first part only
    try std.testing.expectEqual([3]Fake{ .{ .adds = 1, .removes = 1, .commits = 2 }, .{ .adds = 1, .commits = 1 }, .{ .adds = 3, .commits = 2 } }, f);
    const late: Fake.Buffer = .{ .id = &ids[5], .len = GiB };
    try std.testing.expect(h.join(&.{late}));
    h.flush(); // the emptied first part is now the lightest
    try std.testing.expectEqual(Fake{ .adds = 2, .removes = 1, .commits = 3 }, f[0]);
    h.leave(state); // from the part it joined at the flush
    try std.testing.expectEqual(Fake{ .adds = 3, .removes = 1, .commits = 3 }, f[2]);
    try std.testing.expectEqual([3]u64{ GiB, 30 * GiB, 20 * GiB + 64 }, h.parts.bytes[0..3].*);
}

test "parts: one part for a model under an eighth of RAM, up to six for the 70% limit" {
    const GiB: u64 = 1 << 30;
    const p = Parts(FakeSet, Fake.Buffer);
    const id: u8 = 0;
    try std.testing.expectEqual(@as(usize, 1), p.countFor(&.{.{ .id = &id, .len = 20 * GiB }}, 256 * GiB));
    try std.testing.expectEqual(@as(usize, 6), p.countFor(&.{ .{ .id = &id, .len = 155 * GiB }, .{ .id = &id, .len = 9 * GiB } }, 256 * GiB));
    try std.testing.expectEqual(@as(usize, 6), p.countFor(&.{.{ .id = &id, .len = 400 * GiB }}, 256 * GiB));
    try std.testing.expectEqual(@as(usize, 1), p.countFor(&.{.{ .id = &id, .len = 400 * GiB }}, null));
    const huge: Fake.Buffer = .{ .id = &id, .len = std.math.maxInt(u64) };
    try std.testing.expectEqual(@as(usize, 6), p.countFor(&.{ huge, huge }, 256 * GiB)); // saturates, never overflows
}

pub const Streams = @import("stream_resident.zig").Streams;
pub const streams = Streams(runtime);

test "residency trace: actual set mutations exclude duplicate, pending and cancelled joins" {
    const a = std.testing.allocator;
    const t = try tracing.Trace.create(a, struct {
        fn now() f64 {
            return 0;
        }
    }.now);
    defer t.release();
    const ids: [4]u8 = @splat(0);
    const scratch: Fake.Buffer = .{ .id = &ids[0], .len = 64 };
    const one: Fake.Buffer = .{ .id = &ids[1], .len = 64 };
    const cancelled: Fake.Buffer = .{ .id = &ids[2], .len = 64 };
    var f: Fake = .{};
    var h = (try Held(FakeSet, Fake.Buffer).init(a, std.testing.io, .one(.{ .f = &f }), &.{}, scratch, "test", 256 * cache_fit.GiB)).?;
    defer h.deinit();
    h.trace = t;
    try std.testing.expect(h.join(&.{ one, one, cancelled }));
    h.leave(cancelled);
    try std.testing.expectEqual(tracing.Counts{}, t.counts);
    h.flush();
    h.flush();
    try std.testing.expect(h.join(&.{one}));
    try std.testing.expectEqual(tracing.Counts{ .joins = 1, .commits = 1 }, t.counts);
    h.leave(one);
    h.leave(one);
    try std.testing.expectEqual(tracing.Counts{ .joins = 1, .leaves = 1, .commits = 2 }, t.counts);
}
