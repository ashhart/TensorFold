//! #2349: each scope's own RAM prompt store, carved from the shared one. Engine thread only; a job holds a reference.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Allocator = std.mem.Allocator;

/// Scopes at once, each with this many of the shared store's states and this share of its bytes.
pub const max_scopes = 4;
pub const states_each = 2;
pub const budget_share = 8;

pub const Slot = struct {
    scope: u64,
    store: *pc.Store,
    refs: u32 = 0,
    dropped: bool = false,
    imported: bool = false, // its state came from a bundle: an empty store means the handover is gone, not a new session
    lost: bool = false, // a restore of its state failed: every later request fails, none prefills in its place

    /// Whether a request in this scope must fail rather than prefill: its handed-over state is gone.
    pub fn gone(x: *const Slot) bool {
        return x.lost or (x.imported and x.store.entries.items.len == 0);
    }
};

pub const Stores = struct {
    slots: std.ArrayList(*Slot) = .empty,

    /// The live store of `scope`, if it has one.
    pub fn find(s: *const Stores, scope: u64) ?*Slot {
        for (s.slots.items) |x| if (x.scope == scope and !x.dropped) return x;
        return null;
    }

    /// `scope`'s store, made the first time: shared family and rules, no disk; states and bytes taken from `shared`.
    pub fn open(s: *Stores, gpa: Allocator, shared: *pc.Store, scope: u64) !*Slot {
        if (scope == 0) return error.HandoverScope;
        if (s.find(scope)) |x| return x;
        var live: usize = 0;
        for (s.slots.items) |x| live += @intFromBool(!x.dropped);
        if (live >= max_scopes) return error.HandoverScopes;
        const bounded = shared.most != std.math.maxInt(usize);
        if (bounded and shared.most <= states_each) return error.HandoverScopes;
        const bytes = shared.budget / budget_share;
        const store = try gpa.create(pc.Store);
        errdefer gpa.destroy(store);
        store.* = pc.Store.init(gpa, shared.family, shared.rules, bytes);
        if (bounded) store.most = states_each;
        const slot = try gpa.create(Slot);
        errdefer gpa.destroy(slot);
        slot.* = .{ .scope = scope, .store = store };
        try s.slots.append(gpa, slot);
        shared.budget -= bytes;
        if (bounded) shared.most -= states_each;
        fit(shared);
        return slot;
    }

    pub fn acquire(x: *Slot) void {
        x.refs += 1;
    }

    /// A job done with `x`: a dropped scope's store goes with its last job.
    pub fn release(s: *Stores, gpa: Allocator, shared: *pc.Store, x: *Slot) void {
        x.refs -= 1;
        if (x.refs == 0 and x.dropped) s.free(gpa, shared, x);
    }

    /// Forget `scope` (expired or deleted): its store now, or when its last job ends.
    pub fn drop(s: *Stores, gpa: Allocator, shared: *pc.Store, scope: u64) void {
        const x = s.find(scope) orelse return;
        x.dropped = true;
        if (x.refs == 0) s.free(gpa, shared, x);
    }

    pub fn deinit(s: *Stores, gpa: Allocator, shared: ?*pc.Store) void {
        while (s.slots.items.len > 0) {
            const x = s.slots.items[s.slots.items.len - 1];
            if (shared) |sh| s.free(gpa, sh, x) else {
                x.store.deinit();
                gpa.destroy(x.store);
                gpa.destroy(x);
                _ = s.slots.pop();
            }
        }
        s.slots.deinit(gpa);
        s.* = .{}; // a second deinit (a stop after the engine thread's flush) finds nothing
    }

    fn free(s: *Stores, gpa: Allocator, shared: *pc.Store, x: *Slot) void {
        const bytes = x.store.budget;
        const bounded = x.store.most != std.math.maxInt(usize);
        x.store.deinit();
        gpa.destroy(x.store);
        for (s.slots.items, 0..) |y, i| if (y == x) {
            _ = s.slots.orderedRemove(i);
            break;
        };
        gpa.destroy(x);
        shared.budget += bytes;
        if (bounded) shared.most += states_each;
    }
};

/// The shared store's own entries evicted until they fit its shrunken states and bytes.
fn fit(shared: *pc.Store) void {
    while (shared.held > shared.budget or shared.entries.items.len > shared.most) {
        const i = shared.victimBut(null, &.{}, 0) orelse return;
        shared.remove(i);
        shared.counts.evicted += 1;
    }
}

const testing = std.testing;

fn noBytes(_: *anyopaque, _: u32) u64 {
    return 0;
}
fn noSave(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
    return error.Unused;
}
fn noRestore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
    return error.Unused;
}
fn noDrop(_: *anyopaque, _: pc.Saved) void {}

const vt: pc.Snapshots.VTable = .{ .bytes = noBytes, .save = noSave, .restore = noRestore, .drop = noDrop };

test "scopes carve their states and bytes out of the shared store and give them back" {
    const gpa = testing.allocator;
    var dummy: u8 = 0;
    var shared = pc.Store.init(gpa, .{ .ptr = &dummy, .vtable = &vt }, .{}, 800);
    defer shared.deinit();
    shared.most = 16;
    var s: Stores = .{};
    defer s.deinit(gpa, &shared);
    try testing.expectError(error.HandoverScope, s.open(gpa, &shared, 0));
    const a = try s.open(gpa, &shared, 7);
    try testing.expectEqual(@as(u64, 100), a.store.budget);
    try testing.expectEqual(@as(usize, states_each), a.store.most);
    try testing.expect(a.store.disk == null);
    try testing.expectEqual(@as(u64, 700), shared.budget);
    try testing.expectEqual(@as(usize, 16 - states_each), shared.most);
    try testing.expectEqual(a, try s.open(gpa, &shared, 7));
    try testing.expect(s.find(8) == null);
    Stores.acquire(a);
    s.drop(gpa, &shared, 7);
    try testing.expect(s.find(7) == null);
    try testing.expectEqual(@as(u64, 700), shared.budget); // still held by its job
    s.release(gpa, &shared, a);
    try testing.expectEqual(@as(u64, 800), shared.budget);
    try testing.expectEqual(@as(usize, 16), shared.most);
}

test "scopes are bounded" {
    const gpa = testing.allocator;
    var dummy: u8 = 0;
    var shared = pc.Store.init(gpa, .{ .ptr = &dummy, .vtable = &vt }, .{}, 1 << 20);
    defer shared.deinit();
    shared.most = 64;
    var s: Stores = .{};
    defer s.deinit(gpa, &shared);
    for (1..max_scopes + 1) |i| _ = try s.open(gpa, &shared, i);
    try testing.expectError(error.HandoverScopes, s.open(gpa, &shared, 99));
    s.drop(gpa, &shared, 1);
    _ = try s.open(gpa, &shared, 99);
    var small = pc.Store.init(gpa, .{ .ptr = &dummy, .vtable = &vt }, .{}, 1000);
    defer small.deinit();
    small.most = states_each;
    var t: Stores = .{};
    defer t.deinit(gpa, &small);
    try testing.expectError(error.HandoverScopes, t.open(gpa, &small, 1));
}

test "a lost scope is gone even while a shorter state remains" {
    const gpa = testing.allocator;
    var dummy: u8 = 0;
    var shared = pc.Store.init(gpa, .{ .ptr = &dummy, .vtable = &vt }, .{}, 800);
    defer shared.deinit();
    shared.most = 16;
    var s: Stores = .{};
    defer s.deinit(gpa, &shared);
    const a = try s.open(gpa, &shared, 7);
    try testing.expect(!a.gone());
    a.lost = true;
    try testing.expect(a.gone());
}
