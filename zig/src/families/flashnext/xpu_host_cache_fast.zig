//! Fast-only ownership stays outside the default Runner and Dev allocation layouts.
const std = @import("std");
const ze = @import("ze");
const store = @import("xpu_store.zig");
const hc = @import("xpu_host_cache.zig");

pub const Slot = struct {
    device: ?*store.Dev = null,
    second: []u8 = &.{},
    events: [2]ze.H = .{ null, null },

    pub fn pipeline(s: *Slot, d: *store.Dev) !void {
        std.debug.assert(s.device == null or s.device == d);
        s.device = d;
        const staging = try hc.snapStaging(d);
        if (s.second.len == 0) s.second = @as([*]u8, @ptrCast(try d.g.hostAlloc(staging.len)))[0..staging.len];
        if (s.events[0] == null) s.events = try d.g.eventsHost(2);
    }
};

pub const Context = struct {
    key: *const anyopaque,
    allocator: std.mem.Allocator,
    next: ?*Context = null,
    users: std.atomic.Value(usize) = .init(0),
    closing: bool = false,
    transfer: std.atomic.Mutex = .unlocked,
    slots: [store.max_tp]Slot = @splat(.{}),

    pub fn release(c: *Context) void {
        c.transfer.unlock();
        const previous = c.users.fetchSub(1, .release);
        std.debug.assert(previous > 0);
    }
};

var mutex: std.atomic.Mutex = .unlocked;
var first: ?*Context = null;

fn lock() void {
    while (!mutex.tryLock()) std.atomic.spinLoopHint();
}
fn find(key: *const anyopaque) ?*Context {
    var it = first;
    while (it) |c| : (it = c.next) if (c.key == key) return c;
    return null;
}

/// Configure once after runner construction; a disabled or VRAM cache creates no registry entry.
pub fn enable(r: anytype, on: bool) !void {
    if (!on or !r.host_cache) return;
    lock();
    if (find(r)) |c| {
        const closing = c.closing;
        mutex.unlock();
        return if (closing) error.HostCacheClosing else {};
    }
    mutex.unlock();
    const candidate = try r.gpa.create(Context);
    candidate.* = .{ .key = r, .allocator = r.gpa };
    lock();
    if (find(r)) |c| {
        const closing = c.closing;
        mutex.unlock();
        r.gpa.destroy(candidate);
        return if (closing) error.HostCacheClosing else {};
    }
    candidate.next = first;
    first = candidate;
    mutex.unlock();
}

pub fn enabled(r: anytype) bool {
    lock();
    defer mutex.unlock();
    const c = find(r) orelse return false;
    return !c.closing;
}

/// A transfer owns this reference until all its rank workers have joined.
pub fn acquire(r: anytype) !?*Context {
    lock();
    const c = find(r) orelse {
        mutex.unlock();
        return null;
    };
    if (c.closing) {
        mutex.unlock();
        return error.HostCacheClosing;
    }
    _ = c.users.fetchAdd(1, .monotonic);
    mutex.unlock();
    while (!c.transfer.tryLock()) std.atomic.spinLoopHint();
    return c;
}

/// Drain active transfers before freeing fast storage; ordinary Dev teardown retains the first slab and events.
pub fn deinit(r: anytype) void {
    lock();
    const c = find(r) orelse {
        mutex.unlock();
        return;
    };
    if (c.closing) {
        mutex.unlock();
        return;
    }
    c.closing = true;
    mutex.unlock();
    while (c.users.load(.acquire) != 0) std.atomic.spinLoopHint();
    for (&c.slots) |*s| if (s.second.len > 0) {
        const d = s.device.?;
        d.sync() catch {};
        d.g.free(s.second.ptr);
        s.second = &.{};
    };
    lock();
    var link = &first;
    while (link.* != c) link = &link.*.?.next;
    link.* = c.next;
    mutex.unlock();
    c.allocator.destroy(c);
}
