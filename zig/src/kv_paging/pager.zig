//! Online VRAM-to-host KV paging: lanes' pages in device frames or pinned host slots, spills fenced and confirmed.
const std = @import("std");
const cuda = @import("cuda");
const budget = @import("budget.zig");
const Store = @import("host_store.zig").Store;
const walker = @import("walker.zig");
const abi = cuda.abi;
const Allocator = std.mem.Allocator;

pub const Error = error{ HostKvStepOpen, HostKvFenceLost, HostKvNoFrame, HostKvNoLane, HostKvLaneClosed, HostKvNoPage, OutOfMemory };

/// Where a page's rows are: a device frame, a frame being copied to a host slot, or the host slot alone.
pub const Place = union(enum) {
    device: u32,
    spilling: Move,
    host: u32,
};

/// A spill in flight: the frame it reads, the slot it writes and the ticket whose event proves it landed.
pub const Move = struct { frame: u32, slot: u32, ticket: u32 };

pub const Page = struct { place: Place, pins: u32 = 0, born: u64 };

const Lane = struct { pages: std.ArrayList(Page) = .empty, active: bool = true, open: bool = false };

/// One copy's proof: its event, and what returns when it lands (a closed lane's frame and slot both go back).
const Ticket = struct { event: ?cuda.Event = null, live: bool = false, recorded: bool = false, lane: u32 = 0, index: u32 = 0, orphan: bool = false, frame: u32 = 0, slot: u32 = 0 };

pub const Census = struct { free_frames: usize, free_slots: usize, device: usize, spilling: usize, host: usize };

pub const Pager = struct {
    gpa: Allocator,
    d: *const cuda.Driver,
    plan: budget.Budget,
    arena: abi.DevicePtr, // `plan.frames` pages, borrowed from the family's pool
    compute: cuda.Stream, // borrowed: the stream attention runs on
    copy: cuda.Stream, // owned: spills and prefetches, in one order
    store: Store,
    ring: cuda.DeviceBuffer,
    writes: cuda.Event, // recorded on compute before a spill batch: the copies read rows already written
    copied: []cuda.Event, // per ring group: its prefetch landed
    read: []cuda.Event, // per ring group: attention finished reading it
    free_frames: std.ArrayList(u32),
    lanes: std.ArrayList(Lane) = .empty,
    tickets: std.ArrayList(Ticket) = .empty,
    clock: u64 = 0,
    step: ?walker.Step = null,
    lost: bool = false, // a fence could not be placed: nothing is reused until both streams drain

    /// Paging over a borrowed `arena` and `compute`, kept by the caller past `deinit` (for good, if its drain failed).
    pub fn init(gpa: Allocator, d: *const cuda.Driver, plan: budget.Budget, arena: abi.DevicePtr, compute: cuda.Stream) !*Pager {
        try plan.check(arena);
        const p = try gpa.create(Pager);
        errdefer gpa.destroy(p);
        var free: std.ArrayList(u32) = .empty;
        try free.ensureTotalCapacity(gpa, plan.frames);
        errdefer free.deinit(gpa);
        var i = plan.frames;
        while (i > 0) : (i -= 1) free.appendAssumeCapacity(@intCast(i - 1));
        var store = try Store.init(gpa, d, plan.host_pages, plan.geometry.page_bytes);
        errdefer store.deinit();
        var ring = cuda.DeviceBuffer.alloc(d, try plan.ringBytes()) catch return error.HostKvRingMemory;
        errdefer ring.free();
        var copy = try cuda.Stream.init(d, true);
        errdefer copy.deinit();
        const count = std.math.add(usize, budget.product(&.{ 2, plan.groups() }) orelse return error.HostKvTooLarge, 1) catch return error.HostKvTooLarge;
        const events = try gpa.alloc(cuda.Event, count);
        defer gpa.free(events);
        var made: usize = 0;
        errdefer for (events[0..made]) |*e| e.deinit();
        while (made < events.len) : (made += 1) events[made] = try cuda.Event.init(d, false);
        const copied = try gpa.dupe(cuda.Event, events[1..][0..plan.groups()]);
        errdefer gpa.free(copied);
        const read = try gpa.dupe(cuda.Event, events[1 + plan.groups() ..]);
        p.* = .{ .gpa = gpa, .d = d, .plan = plan, .arena = arena, .compute = compute, .copy = copy, .store = store, .ring = ring, .writes = events[0], .copied = copied, .read = read, .free_frames = free };
        return p;
    }

    /// Both streams drain before anything is freed; failing that, it warns and keeps device and pinned memory for good.
    pub fn deinit(p: *Pager) void {
        p.drain() catch {
            std.log.warn("kv paging: the streams did not drain; the ring, host slots and copy stream are left allocated", .{});
            p.store.abandon();
            p.freeTables();
            return;
        };
        p.ring.free();
        p.store.deinit();
        p.copy.deinit();
        p.writes.deinit();
        for (p.copied) |*e| e.deinit();
        for (p.read) |*e| e.deinit();
        for (p.tickets.items) |*tk| if (tk.event) |*e| e.deinit();
        p.freeTables();
    }

    fn freeTables(p: *Pager) void {
        const gpa = p.gpa;
        if (p.step) |*s| s.deinit(gpa);
        p.tickets.deinit(gpa);
        for (p.lanes.items) |*l| l.pages.deinit(gpa);
        p.lanes.deinit(gpa);
        p.free_frames.deinit(gpa);
        gpa.free(p.copied);
        gpa.free(p.read);
        gpa.destroy(p);
    }

    /// Every copy and every read of the ring proved finished, then every ticket completed.
    pub fn drain(p: *Pager) !void {
        try p.copy.synchronize();
        try p.compute.synchronize();
        for (p.tickets.items, 0..) |tk, i| if (tk.live) p.complete(@intCast(i));
        p.lost = false;
    }

    pub fn openLane(p: *Pager) Error!u32 {
        for (p.lanes.items, 0..) |*l, i| if (!l.open) {
            l.open = true;
            l.active = true;
            return @intCast(i);
        };
        try p.lanes.append(p.gpa, .{ .open = true });
        return @intCast(p.lanes.items.len - 1);
    }

    fn lane(p: *Pager, id: u32) Error!*Lane {
        if (id >= p.lanes.items.len) return error.HostKvNoLane;
        const l = &p.lanes.items[id];
        if (!l.open) return error.HostKvLaneClosed;
        return l;
    }

    /// A new tail page for `id` in a free frame (its device address returned); the old tail is now a full page.
    pub fn append(p: *Pager, id: u32) Error!abi.DevicePtr {
        if (p.step != null) return error.HostKvStepOpen;
        const l = try p.lane(id);
        try l.pages.ensureUnusedCapacity(p.gpa, 1);
        const f = p.free_frames.pop() orelse return error.HostKvNoFrame;
        p.clock += 1;
        l.pages.appendAssumeCapacity(.{ .place = .{ .device = f }, .born = p.clock });
        return p.frameAddress(f);
    }

    /// The device address of `id`'s tail page: the only page a forward writes.
    pub fn tail(p: *Pager, id: u32) Error!abi.DevicePtr {
        const l = try p.lane(id);
        if (l.pages.items.len == 0) return error.HostKvNoFrame;
        return switch (l.pages.items[l.pages.items.len - 1].place) {
            .device => |f| p.frameAddress(f),
            else => unreachable, // a tail is never spilled
        };
    }

    /// Whether `id` is decoding (idle lanes' pages spill first).
    pub fn setActive(p: *Pager, id: u32, active: bool) Error!void {
        (try p.lane(id)).active = active;
    }

    /// Keep `index` of `id` on the device (a page another stream shares, say) until as many unpins.
    pub fn pin(p: *Pager, id: u32, index: usize, on: bool) Error!void {
        const l = try p.lane(id);
        if (index >= l.pages.items.len) return error.HostKvNoPage;
        const pg = &l.pages.items[index];
        if (on) pg.pins += 1 else pg.pins = std.math.sub(u32, pg.pins, 1) catch return error.HostKvNoPage;
    }

    pub fn place(p: *Pager, id: u32, index: usize) Place {
        return p.lanes.items[id].pages.items[index].place;
    }

    pub fn pages(p: *Pager, id: u32) []const Page {
        return p.lanes.items[id].pages.items;
    }

    /// In bounds by `Budget.check` at init: f < frames, and arena plus every frame's bytes fits.
    pub fn frameAddress(p: *const Pager, f: u32) abi.DevicePtr {
        std.debug.assert(f < p.plan.frames);
        return p.arena + @as(u64, f) * p.plan.geometry.page_bytes;
    }

    /// A spill candidate: a full page (not the tail) on the device, unpinned and not moving.
    fn eligible(l: *const Lane, i: usize) bool {
        if (i + 1 >= l.pages.items.len) return false;
        const pg = l.pages.items[i];
        return pg.pins == 0 and pg.place == .device;
    }

    const Victim = struct { lane: u32, index: u32, idle: bool, born: u64 };

    fn older(_: void, a: Victim, b: Victim) bool {
        if (a.idle != b.idle) return a.idle;
        if (a.born != b.born) return a.born < b.born;
        if (a.lane != b.lane) return a.lane < b.lane;
        return a.index < b.index;
    }

    /// Start copying up to `n` cold pages to host slots, oldest full pages of idle lanes first; the count started.
    pub fn spill(p: *Pager, n: usize) !usize {
        if (p.step != null) return error.HostKvStepOpen;
        if (p.lost) return error.HostKvFenceLost;
        var all: std.ArrayList(Victim) = .empty;
        defer all.deinit(p.gpa);
        for (p.lanes.items, 0..) |*l, li| if (l.open) for (0..l.pages.items.len) |i| if (eligible(l, i))
            try all.append(p.gpa, .{ .lane = @intCast(li), .index = @intCast(i), .idle = !l.active, .born = l.pages.items[i].born });
        std.mem.sort(Victim, all.items, {}, older);
        const want = @min(n, all.items.len, p.store.available());
        if (want == 0) return 0;
        try p.tickets.ensureUnusedCapacity(p.gpa, want);
        try p.fence(p.writes, p.compute, p.copy);
        var started: usize = 0;
        for (all.items[0..want]) |v| {
            try p.start(v);
            started += 1;
        }
        return started;
    }

    /// `event` recorded on `after` and waited on by `then`; a failure leaves the pager lost (drain to recover).
    pub fn fence(p: *Pager, event: cuda.Event, after: cuda.Stream, then: cuda.Stream) !void {
        event.record(after) catch |e| return p.loseFence(e);
        then.wait(event) catch |e| return p.loseFence(e);
    }

    fn loseFence(p: *Pager, e: anyerror) anyerror {
        p.lost = true;
        std.log.warn("kv paging: a fence could not be placed ({s}); reuse stops until both streams drain", .{@errorName(e)});
        return error.HostKvFenceLost;
    }

    fn start(p: *Pager, v: Victim) !void {
        const pg = &p.lanes.items[v.lane].pages.items[v.index];
        const f = pg.place.device;
        const slot = try p.store.take();
        const ticket = p.newTicket() catch |e| {
            p.store.give(slot);
            return e;
        };
        const tk = &p.tickets.items[ticket];
        const host = p.store.page(slot);
        p.d.check(p.d.api.cuMemcpyDtoHAsync_v2(host.ptr, p.frameAddress(f), host.len, p.copy.handle), "cuMemcpyDtoHAsync") catch |e| {
            tk.live = false;
            p.store.give(slot);
            return e;
        };
        tk.* = .{ .event = tk.event, .live = true, .lane = v.lane, .index = v.index, .frame = f, .slot = slot };
        pg.place = .{ .spilling = .{ .frame = f, .slot = slot, .ticket = ticket } };
        tk.event.?.record(p.copy) catch |e| return p.loseFence(e); // unrecorded: only a drain completes it
        tk.recorded = true;
    }

    fn newTicket(p: *Pager) !u32 {
        for (p.tickets.items, 0..) |*tk, i| if (!tk.live and tk.event != null) {
            tk.live = true;
            return @intCast(i);
        };
        const e = try cuda.Event.init(p.d, false);
        p.tickets.appendAssumeCapacity(.{ .event = e, .live = true });
        return @intCast(p.tickets.items.len - 1);
    }

    /// Complete the spills whose copies have landed (`wait`: block until every recorded one has); the count.
    pub fn reap(p: *Pager, wait: bool) !usize {
        if (p.step != null) return error.HostKvStepOpen;
        var n: usize = 0;
        for (p.tickets.items, 0..) |*tk, i| {
            if (!tk.live or !tk.recorded) continue;
            if (wait) try tk.event.?.synchronize() else if (!try tk.event.?.done()) continue;
            p.complete(@intCast(i));
            n += 1;
        }
        return n;
    }

    /// The copy landed: the frame is free, the slot holds the page (or goes back too when its lane closed).
    fn complete(p: *Pager, i: u32) void {
        const tk = &p.tickets.items[i];
        p.free_frames.appendAssumeCapacity(tk.frame);
        if (tk.orphan) p.store.give(tk.slot) else p.lanes.items[tk.lane].pages.items[tk.index].place = .{ .host = tk.slot };
        tk.live = false;
        tk.recorded = false;
        tk.orphan = false;
    }

    /// `id` ends: resident frames and host slots go back now, moving pages' when their copies land.
    pub fn close(p: *Pager, id: u32) Error!void {
        if (p.step != null) return error.HostKvStepOpen;
        const l = try p.lane(id);
        for (l.pages.items) |pg| switch (pg.place) {
            .device => |f| p.free_frames.appendAssumeCapacity(f),
            .host => |s| p.store.give(s),
            .spilling => |m| p.tickets.items[m.ticket].orphan = true,
        };
        l.pages.clearRetainingCapacity();
        l.open = false;
    }

    pub fn census(p: *const Pager) Census {
        var c: Census = .{ .free_frames = p.free_frames.items.len, .free_slots = p.store.available(), .device = 0, .spilling = 0, .host = 0 };
        for (p.lanes.items) |l| for (l.pages.items) |pg| switch (pg.place) {
            .device => c.device += 1,
            .spilling => c.spilling += 1,
            .host => c.host += 1,
        };
        return c;
    }

    pub const begin = walker.begin;
    pub const layer = walker.layer;
    pub const done = walker.done;
    pub const end = walker.end;
    pub const abort = walker.abort;
};

test {
    _ = @import("pager_test.zig");
    _ = @import("walker_test.zig");
    _ = @import("lanes_test.zig");
    _ = @import("unwind_test.zig");
}
