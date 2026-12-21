//! Persistent armed QP pool and refcounted MR lifetime guard preventing deregistration while views live.
const std = @import("std");
const rdma = @import("rdma.zig");

const Allocator = std.mem.Allocator;

pub const Error = error{
    PoolFull,
    InvalidRange,
    InvalidMtu,
    UnknownMr,
    MrRetired,
    ViewsStillLive,
    BackendFailed,
    OutOfMemory,
};

pub const QpHandle = u64;
pub const MrId = u64;

pub const QpKey = struct {
    peer: u32,
    link_kind: rdma.LinkKind,
    lane: u8 = 0,

    pub fn eql(a: QpKey, b: QpKey) bool {
        return a.peer == b.peer and a.link_kind == b.link_kind and a.lane == b.lane;
    }
};

pub const QpState = enum { empty, armed, in_use };

pub const MrKeys = struct {
    handle: u64,
    lkey: u32,
    rkey: u32,
};

pub const RetireStatus = enum {
    deregistered_now,
    deferred_while_views_live,
};

/// Provider callbacks for opening/closing QPs and registering/deregistering MRs.
pub const BackendOps = struct {
    ptr: *anyopaque,
    open_qp: *const fn (ptr: *anyopaque, key: QpKey, mtu: u32) Error!QpHandle,
    close_qp: *const fn (ptr: *anyopaque, handle: QpHandle) void,
    reg_mr: *const fn (ptr: *anyopaque, addr: usize, len: usize, access: rdma.Access) Error!MrKeys,
    dereg_mr: *const fn (ptr: *anyopaque, handle: u64) void,
};

pub const Stats = struct {
    qp_opens: u64 = 0,
    qp_reuses: u64 = 0,
    qp_closes: u64 = 0,
    mr_registers: u64 = 0,
    mr_reuses: u64 = 0,
    mr_deregisters: u64 = 0,
    deferred_retires: u64 = 0,
};

const QpSlot = struct {
    state: QpState = .empty,
    key: QpKey = .{ .peer = 0, .link_kind = .cx5, .lane = 0 },
    mtu: u32 = 0,
    handle: QpHandle = 0,
    generation: u64 = 0,
};

const MrEntry = struct {
    id: MrId,
    addr: usize,
    len: usize,
    access: rdma.Access,
    keys: MrKeys,
    refs: std.atomic.Value(u32),
    retire_pending: std.atomic.Value(bool),
    deregistered: std.atomic.Value(bool),
};

/// Active lease on a pooled QP; releasing returns the armed QP to the pool for reuse on subsequent steps.
pub const QpLease = struct {
    pool: *Pool,
    slot_index: usize,
    handle: QpHandle,
    key: QpKey,
    mtu: u32,
    generation: u64,
    reused: bool,
    active: bool = true,

    /// Return the QP to armed standby in the pool without tearing down the hardware queue pair.
    pub fn release(self: *QpLease) void {
        if (!self.active) return;
        self.active = false;
        self.pool.returnQp(self.slot_index, self.generation, false);
    }

    /// Tear down a faulted QP so the next acquisition opens a fresh queue pair.
    pub fn fault(self: *QpLease) void {
        if (!self.active) return;
        self.active = false;
        self.pool.returnQp(self.slot_index, self.generation, true);
    }
};

/// Checked slice view into a registered MR; keeps the MR pinned until `release` drops the refcount to zero.
pub const BufferView = struct {
    pool: *Pool,
    mr_id: MrId,
    addr: usize,
    offset: usize,
    len: usize,
    lkey: u32,
    rkey: u32,
    active: bool = true,

    /// Release this view; triggers deferred MR deregistration if retired and this was the final live view.
    pub fn release(self: *BufferView) void {
        if (!self.active) return;
        self.active = false;
        self.pool.releaseView(self.mr_id);
    }
};

/// Persistent QP and refcounted MR pool with lock-protected registry and atomic view reference tracking.
pub const Pool = struct {
    gpa: Allocator,
    ops: BackendOps,
    max_qps: usize,
    lock: std.atomic.Mutex = .unlocked,
    qps: []QpSlot,
    mrs: std.ArrayList(*MrEntry) = .empty,
    next_mr_id: MrId = 1,
    next_gen: u64 = 1,
    stats: Stats = .{},

    pub fn init(gpa: Allocator, ops: BackendOps, max_qps: usize) Error!*Pool {
        if (max_qps == 0) return error.PoolFull;
        const p = try gpa.create(Pool);
        errdefer gpa.destroy(p);
        const qps = try gpa.alloc(QpSlot, max_qps);
        @memset(qps, .{});
        p.* = .{ .gpa = gpa, .ops = ops, .max_qps = max_qps, .qps = qps };
        return p;
    }

    /// Fails closed with `ViewsStillLive` if any buffer view still pins a registered MR.
    pub fn tryDeinit(self: *Pool) Error!void {
        self.acquireLock();
        for (self.mrs.items) |entry| {
            if (entry.refs.load(.acquire) > 0) {
                self.lock.unlock();
                return error.ViewsStillLive;
            }
        }
        for (self.qps) |*slot| {
            if (slot.state != .empty) {
                self.ops.close_qp(self.ops.ptr, slot.handle);
                self.stats.qp_closes += 1;
                slot.state = .empty;
            }
        }
        for (self.mrs.items) |entry| {
            if (!entry.deregistered.swap(true, .acq_rel)) {
                self.ops.dereg_mr(self.ops.ptr, entry.keys.handle);
                self.stats.mr_deregisters += 1;
            }
            self.gpa.destroy(entry);
        }
        self.mrs.deinit(self.gpa);
        self.lock.unlock();
        self.gpa.free(self.qps);
        self.gpa.destroy(self);
    }

    /// Acquire an armed QP matching `(key, mtu)`, reusing an existing idle QP when available.
    pub fn acquireQp(self: *Pool, key: QpKey, mtu: u32) Error!QpLease {
        if (mtu != 1024 and mtu != 2048 and mtu != 4096) return error.InvalidMtu;
        self.acquireLock();
        defer self.lock.unlock();
        var empty_idx: ?usize = null;
        for (self.qps, 0..) |*slot, i| {
            if (slot.state == .armed and slot.key.eql(key) and slot.mtu == mtu) {
                slot.state = .in_use;
                self.stats.qp_reuses += 1;
                return .{
                    .pool = self,
                    .slot_index = i,
                    .handle = slot.handle,
                    .key = key,
                    .mtu = mtu,
                    .generation = slot.generation,
                    .reused = true,
                };
            }
            if (slot.state == .empty and empty_idx == null) empty_idx = i;
        }
        const idx = empty_idx orelse return error.PoolFull;
        const handle = try self.ops.open_qp(self.ops.ptr, key, mtu);
        const gen = self.next_gen;
        self.next_gen += 1;
        self.qps[idx] = .{
            .state = .in_use,
            .key = key,
            .mtu = mtu,
            .handle = handle,
            .generation = gen,
        };
        self.stats.qp_opens += 1;
        return .{
            .pool = self,
            .slot_index = idx,
            .handle = handle,
            .key = key,
            .mtu = mtu,
            .generation = gen,
            .reused = false,
        };
    }

    fn returnQp(self: *Pool, slot_index: usize, generation: u64, faulted: bool) void {
        self.acquireLock();
        defer self.lock.unlock();
        if (slot_index >= self.qps.len) return;
        const slot = &self.qps[slot_index];
        if (slot.state != .in_use or slot.generation != generation) return;
        if (faulted) {
            self.ops.close_qp(self.ops.ptr, slot.handle);
            self.stats.qp_closes += 1;
            slot.* = .{};
        } else {
            slot.state = .armed;
        }
    }

    /// Register `[addr, addr + len)` or reuse an active identical non-retired MR in the pool.
    pub fn registerMr(self: *Pool, addr: usize, len: usize, access: rdma.Access) Error!MrId {
        if (addr == 0 or len == 0) return error.InvalidRange;
        _ = std.math.add(usize, addr, len) catch return error.InvalidRange;
        self.acquireLock();
        defer self.lock.unlock();
        for (self.mrs.items) |entry| {
            if (!entry.retire_pending.load(.acquire) and !entry.deregistered.load(.acquire) and
                entry.addr == addr and entry.len == len and entry.access == access)
            {
                self.stats.mr_reuses += 1;
                return entry.id;
            }
        }
        const keys = try self.ops.reg_mr(self.ops.ptr, addr, len, access);
        var owned = false;
        errdefer if (!owned) self.ops.dereg_mr(self.ops.ptr, keys.handle);
        const entry = try self.gpa.create(MrEntry);
        errdefer if (!owned) self.gpa.destroy(entry);
        const id = self.next_mr_id;
        entry.* = .{
            .id = id,
            .addr = addr,
            .len = len,
            .access = access,
            .keys = keys,
            .refs = .init(0),
            .retire_pending = .init(false),
            .deregistered = .init(false),
        };
        try self.mrs.append(self.gpa, entry);
        owned = true;
        self.next_mr_id += 1;
        self.stats.mr_registers += 1;
        return id;
    }

    /// Pin a checked sub-range `[offset, offset + len)` of an active MR; rejected once retired.
    pub fn retainView(self: *Pool, mr_id: MrId, offset: usize, len: usize) Error!BufferView {
        if (len == 0) return error.InvalidRange;
        const end = std.math.add(usize, offset, len) catch return error.InvalidRange;
        self.acquireLock();
        defer self.lock.unlock();
        const entry = self.findMrLocked(mr_id) orelse return error.UnknownMr;
        if (entry.retire_pending.load(.acquire) or entry.deregistered.load(.acquire)) return error.MrRetired;
        if (end > entry.len) return error.InvalidRange;
        _ = entry.refs.fetchAdd(1, .acq_rel);
        return .{
            .pool = self,
            .mr_id = mr_id,
            .addr = entry.addr + offset,
            .offset = offset,
            .len = len,
            .lkey = entry.keys.lkey,
            .rkey = entry.keys.rkey,
        };
    }

    /// Mark an MR for deregistration; never deregisters while views live, deferring until last release.
    pub fn retireMr(self: *Pool, mr_id: MrId) Error!RetireStatus {
        self.acquireLock();
        defer self.lock.unlock();
        const entry = self.findMrLocked(mr_id) orelse return error.UnknownMr;
        if (entry.deregistered.load(.acquire)) return .deregistered_now;
        entry.retire_pending.store(true, .release);
        if (entry.refs.load(.acquire) == 0) {
            self.deregisterEntryLocked(entry);
            return .deregistered_now;
        }
        self.stats.deferred_retires += 1;
        return .deferred_while_views_live;
    }

    fn releaseView(self: *Pool, mr_id: MrId) void {
        self.acquireLock();
        defer self.lock.unlock();
        const entry = self.findMrLocked(mr_id) orelse return;
        const prev = entry.refs.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        if (prev == 1 and entry.retire_pending.load(.acquire)) {
            self.deregisterEntryLocked(entry);
        }
    }

    fn deregisterEntryLocked(self: *Pool, entry: *MrEntry) void {
        if (!entry.deregistered.swap(true, .acq_rel)) {
            self.ops.dereg_mr(self.ops.ptr, entry.keys.handle);
            self.stats.mr_deregisters += 1;
        }
    }

    fn findMrLocked(self: *const Pool, mr_id: MrId) ?*MrEntry {
        for (self.mrs.items) |entry| if (entry.id == mr_id) return entry;
        return null;
    }

    pub fn activeViews(self: *Pool) u32 {
        self.acquireLock();
        defer self.lock.unlock();
        var total: u32 = 0;
        for (self.mrs.items) |entry| total += entry.refs.load(.acquire);
        return total;
    }

    pub fn isMrRegistered(self: *Pool, mr_id: MrId) bool {
        self.acquireLock();
        defer self.lock.unlock();
        const entry = self.findMrLocked(mr_id) orelse return false;
        return !entry.deregistered.load(.acquire);
    }

    pub fn snapshotStats(self: *Pool) Stats {
        self.acquireLock();
        defer self.lock.unlock();
        return self.stats;
    }

    fn acquireLock(self: *Pool) void {
        while (!self.lock.tryLock()) std.atomic.spinLoopHint();
    }
};

const FakeBackend = struct {
    next_qp: QpHandle = 100,
    next_mr: u64 = 500,
    opened: u64 = 0,
    closed: u64 = 0,
    registered: u64 = 0,
    deregistered: u64 = 0,
    last_dereg_handle: u64 = 0,

    fn ops(self: *FakeBackend) BackendOps {
        return .{
            .ptr = self,
            .open_qp = openQp,
            .close_qp = closeQp,
            .reg_mr = regMr,
            .dereg_mr = deregMr,
        };
    }

    fn from(ptr: *anyopaque) *FakeBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn openQp(ptr: *anyopaque, _: QpKey, _: u32) Error!QpHandle {
        const b = from(ptr);
        const h = b.next_qp;
        b.next_qp += 1;
        b.opened += 1;
        return h;
    }

    fn closeQp(ptr: *anyopaque, _: QpHandle) void {
        from(ptr).closed += 1;
    }

    fn regMr(ptr: *anyopaque, _: usize, _: usize, _: rdma.Access) Error!MrKeys {
        const b = from(ptr);
        const h = b.next_mr;
        b.next_mr += 1;
        b.registered += 1;
        return .{ .handle = h, .lkey = @intCast(h), .rkey = @intCast(h ^ 0x55AA) };
    }

    fn deregMr(ptr: *anyopaque, handle: u64) void {
        const b = from(ptr);
        b.deregistered += 1;
        b.last_dereg_handle = handle;
    }
};

test "persistent QP pool reuses armed queue pairs across steps and evicts faulted QPs" {
    var backend: FakeBackend = .{};
    const pool = try Pool.init(std.testing.allocator, backend.ops(), 4);
    defer pool.tryDeinit() catch unreachable;

    const key: QpKey = .{ .peer = 1, .link_kind = .cx5, .lane = 0 };
    var first = try pool.acquireQp(key, 1024);
    try std.testing.expect(!first.reused);
    const first_handle = first.handle;
    first.release();

    for (0..8) |_| {
        var next = try pool.acquireQp(key, 1024);
        try std.testing.expect(next.reused);
        try std.testing.expectEqual(first_handle, next.handle);
        next.release();
    }
    try std.testing.expectEqual(@as(u64, 1), backend.opened);
    try std.testing.expectEqual(@as(u64, 0), backend.closed);

    var bad = try pool.acquireQp(key, 1024);
    bad.fault();
    try std.testing.expectEqual(@as(u64, 1), backend.closed);

    var reopened = try pool.acquireQp(key, 1024);
    try std.testing.expect(!reopened.reused);
    try std.testing.expect(reopened.handle != first_handle);
    reopened.release();

    try std.testing.expectError(error.InvalidMtu, pool.acquireQp(key, 1500));
    const stats = pool.snapshotStats();
    try std.testing.expectEqual(@as(u64, 2), stats.qp_opens);
    try std.testing.expectEqual(@as(u64, 9), stats.qp_reuses);
}

test "refcounted MR never deregisters while buffer views live and refuses teardown until released" {
    var backend: FakeBackend = .{};
    const pool = try Pool.init(std.testing.allocator, backend.ops(), 4);

    var backing: [4096]u8 align(64) = @splat(0);
    const addr = @intFromPtr(&backing);
    const mr = try pool.registerMr(addr, backing.len, .{});
    const mr_dup = try pool.registerMr(addr, backing.len, .{});
    try std.testing.expectEqual(mr, mr_dup);
    try std.testing.expectEqual(@as(u64, 1), backend.registered);

    var v1 = try pool.retainView(mr, 0, 1024);
    var v2 = try pool.retainView(mr, 1024, 2048);
    try std.testing.expectError(error.InvalidRange, pool.retainView(mr, 3072, 2048));
    try std.testing.expectEqual(@as(u32, 2), pool.activeViews());

    const status = try pool.retireMr(mr);
    try std.testing.expectEqual(RetireStatus.deferred_while_views_live, status);
    try std.testing.expect(pool.isMrRegistered(mr));
    try std.testing.expectEqual(@as(u64, 0), backend.deregistered);
    try std.testing.expectError(error.MrRetired, pool.retainView(mr, 0, 64));
    try std.testing.expectError(error.ViewsStillLive, pool.tryDeinit());

    v1.release();
    v1.release();
    try std.testing.expect(pool.isMrRegistered(mr));
    try std.testing.expectEqual(@as(u64, 0), backend.deregistered);
    try std.testing.expectEqual(@as(u32, 1), pool.activeViews());

    v2.release();
    try std.testing.expect(!pool.isMrRegistered(mr));
    try std.testing.expectEqual(@as(u64, 1), backend.deregistered);
    try std.testing.expectEqual(@as(u32, 0), pool.activeViews());

    try pool.tryDeinit();
    try std.testing.expectEqual(@as(u64, 1), backend.deregistered);
}

test "registerMr deregisters MR cleanly when MrEntry allocation fails after reg_mr" {
    var backend: FakeBackend = .{};
    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const pool = try Pool.init(fa.allocator(), backend.ops(), 2);
    defer pool.tryDeinit() catch unreachable;

    var backing: [4096]u8 align(64) = @splat(0);
    fa.fail_index = fa.alloc_index;
    try std.testing.expectError(error.OutOfMemory, pool.registerMr(@intFromPtr(&backing), backing.len, .{}));
    try std.testing.expectEqual(@as(u64, 1), backend.registered);
    try std.testing.expectEqual(@as(u64, 1), backend.deregistered);
    try std.testing.expectEqual(@as(u64, 0), pool.snapshotStats().mr_registers);
}

test "registerMr deregisters MR and frees entry when mrs list append fails after reg_mr" {
    var backend: FakeBackend = .{};
    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const pool = try Pool.init(fa.allocator(), backend.ops(), 2);
    defer pool.tryDeinit() catch unreachable;

    var backing: [4096]u8 align(64) = @splat(0);
    // Allow MrEntry create (alloc_index) and fail the mrs ArrayList backing growth (alloc_index + 1).
    fa.fail_index = fa.alloc_index + 1;
    try std.testing.expectError(error.OutOfMemory, pool.registerMr(@intFromPtr(&backing), backing.len, .{}));
    try std.testing.expectEqual(@as(u64, 1), backend.registered);
    try std.testing.expectEqual(@as(u64, 1), backend.deregistered);
    try std.testing.expectEqual(@as(u64, 0), pool.snapshotStats().mr_registers);
}
