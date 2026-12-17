const std = @import("std");
pub const streaming = @import("shard_plan.zig");
pub const Digest = streaming.Digest;
pub const State = enum { active, sleeping_pinned, evicted };
pub const Location = enum { host, gpu };
pub const Identity = struct { model: Digest, revision: Digest };
pub const Budget = struct { host: u64, gpu: u64 };
pub const Buffer = union(Location) {
    host: []const u8,
    gpu: struct { handle: u64, bytes: u64 },

    pub fn size(self: Buffer) u64 {
        return switch (self) {
            .host => |bytes| bytes.len,
            .gpu => |buffer| buffer.bytes,
        };
    }
};
pub const Entry = struct {
    identity: Identity,
    state: State,
    buffer: ?Buffer,
    leases: u64,
    last_used: u64,
};
pub const Error = error{ InvalidSize, InvalidHandle, Overflow, RevisionMismatch, AlreadyResident, NotFound, Evicted, InvalidTransition, BudgetExceeded, AliasedBuffer };

fn equal(a: Digest, b: Digest) bool {
    return std.mem.eql(u8, &a, &b);
}

/// A single-owner contract; the adapter pins buffers before install and releases them through this hook.
pub const Release = struct {
    context: ?*anyopaque = null,
    call: ?*const fn (?*anyopaque, Buffer) void = null,
};

pub const Pool = struct {
    allocator: std.mem.Allocator,
    budget: Budget,
    release: Release,
    entries: std.ArrayList(Entry) = .empty,
    host_pinned: u64 = 0,
    gpu_pinned: u64 = 0,
    clock: u64 = 0,
    hits: u64 = 0,
    evictions: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, budget: Budget, release: Release) Pool {
        return .{ .allocator = allocator, .budget = budget, .release = release };
    }

    /// The owner must finish all leases before teardown; release hooks must not reenter the pool.
    pub fn deinit(self: *Pool) void {
        for (self.entries.items) |*entry| self.discard(entry);
        self.entries.deinit(self.allocator);
        self.* = undefined;
    }

    fn find(self: *const Pool, model: Digest) ?usize {
        for (self.entries.items, 0..) |entry, i| if (equal(entry.identity.model, model)) return i;
        return null;
    }

    fn exact(self: *Pool, id: Identity) Error!*Entry {
        const index = self.find(id.model) orelse return error.NotFound;
        const entry = &self.entries.items[index];
        if (!equal(entry.identity.revision, id.revision)) return error.RevisionMismatch;
        return entry;
    }

    pub fn state(self: *Pool, id: Identity) Error!State {
        return (try self.exact(id)).state;
    }

    fn pinned(self: *const Pool, location: Location) u64 {
        return if (location == .host) self.host_pinned else self.gpu_pinned;
    }

    fn limit(budget: Budget, location: Location) u64 {
        return if (location == .host) budget.host else budget.gpu;
    }

    fn activeBytes(self: *const Pool, location: Location) u64 {
        var total: u64 = 0;
        for (self.entries.items) |entry| {
            if (entry.state == .active and std.meta.activeTag(entry.buffer.?) == location) total += entry.buffer.?.size();
        }
        return total;
    }

    fn discard(self: *Pool, entry: *Entry) void {
        if (entry.buffer) |buffer| {
            if (std.meta.activeTag(buffer) == .host) self.host_pinned -= buffer.size() else self.gpu_pinned -= buffer.size();
            entry.buffer = null;
            entry.state = .evicted;
            entry.leases = 0;
            self.evictions +|= 1;
            if (self.release.call) |call| call(self.release.context, buffer);
        }
    }

    fn trim(self: *Pool, location: Location, ceiling: u64) void {
        while (self.pinned(location) > ceiling) {
            var victim: ?usize = null;
            for (self.entries.items, 0..) |entry, i| {
                if (entry.state != .sleeping_pinned or std.meta.activeTag(entry.buffer.?) != location) continue;
                if (victim == null or entry.last_used < self.entries.items[victim.?].last_used) victim = i;
            }
            self.discard(&self.entries.items[victim.?]);
        }
    }

    pub fn setBudget(self: *Pool, budget: Budget) Error!void {
        if (self.activeBytes(.host) > budget.host or self.activeBytes(.gpu) > budget.gpu) return error.BudgetExceeded;
        self.trim(.host, budget.host);
        self.trim(.gpu, budget.gpu);
        self.budget = budget;
    }

    fn validateBuffer(self: *const Pool, buffer: Buffer) Error!void {
        if (buffer.size() == 0) return error.InvalidSize;
        if (buffer == .gpu and buffer.gpu.handle == 0) return error.InvalidHandle;
        const end = if (buffer == .host)
            std.math.add(usize, @intFromPtr(buffer.host.ptr), buffer.host.len) catch return error.Overflow
        else
            0;
        for (self.entries.items) |entry| {
            const other = entry.buffer orelse continue;
            if (buffer == .gpu and other == .gpu and buffer.gpu.handle == other.gpu.handle) return error.AliasedBuffer;
            if (buffer == .host and other == .host) {
                const other_end = std.math.add(usize, @intFromPtr(other.host.ptr), other.host.len) catch return error.Overflow;
                if (@intFromPtr(buffer.host.ptr) < other_end and @intFromPtr(other.host.ptr) < end) return error.AliasedBuffer;
            }
        }
    }

    /// Successful install transfers the pin lifetime, never the weight bytes; failures retain caller ownership.
    pub fn install(self: *Pool, id: Identity, buffer: Buffer) (Error || std.mem.Allocator.Error)!void {
        const existing = self.find(id.model);
        if (existing) |i| {
            const entry = self.entries.items[i];
            if (entry.state != .evicted) {
                if (!equal(entry.identity.revision, id.revision)) return error.RevisionMismatch;
                return error.AlreadyResident;
            }
        }
        try self.validateBuffer(buffer);
        const location = std.meta.activeTag(buffer);
        const size = buffer.size();
        const ceiling = limit(self.budget, location);
        _ = std.math.add(u64, self.pinned(location), size) catch return error.Overflow;
        if (size > ceiling or self.activeBytes(location) > ceiling - size) return error.BudgetExceeded;
        const tick = std.math.add(u64, self.clock, 1) catch return error.Overflow;
        if (existing == null) try self.entries.ensureUnusedCapacity(self.allocator, 1);
        self.trim(location, ceiling - size);
        const entry: Entry = .{ .identity = id, .state = .active, .buffer = buffer, .leases = 1, .last_used = tick };
        if (existing) |i| self.entries.items[i] = entry else self.entries.appendAssumeCapacity(entry);
        if (location == .host) self.host_pinned += size else self.gpu_pinned += size;
        self.clock = tick;
    }

    /// A hit returns the identical borrowed slice or device handle and adds one active lease.
    pub fn wake(self: *Pool, id: Identity) Error!Buffer {
        const entry = try self.exact(id);
        if (entry.state == .evicted) return error.Evicted;
        const leases = std.math.add(u64, entry.leases, 1) catch return error.Overflow;
        const tick = std.math.add(u64, self.clock, 1) catch return error.Overflow;
        entry.leases = leases;
        entry.state = .active;
        entry.last_used = tick;
        self.clock = tick;
        self.hits +|= 1;
        return entry.buffer.?;
    }

    pub fn sleep(self: *Pool, id: Identity) Error!void {
        const entry = try self.exact(id);
        if (entry.state != .active or entry.leases == 0) return error.InvalidTransition;
        const tick = std.math.add(u64, self.clock, 1) catch return error.Overflow;
        entry.leases -= 1;
        if (entry.leases == 0) entry.state = .sleeping_pinned;
        entry.last_used = tick;
        self.clock = tick;
    }

    pub fn evict(self: *Pool, id: Identity) Error!void {
        const entry = try self.exact(id);
        if (entry.state != .sleeping_pinned) return error.InvalidTransition;
        self.discard(entry);
    }

    /// Stable field order and integers only; counters saturate and JSON never exposes buffers or identities.
    pub fn telemetry(self: *const Pool, out: []u8) error{NoSpaceLeft}![]const u8 {
        var active: usize = 0;
        var sleeping: usize = 0;
        var evicted: usize = 0;
        var leases: u64 = 0;
        for (self.entries.items) |entry| {
            switch (entry.state) {
                .active => active += 1,
                .sleeping_pinned => sleeping += 1,
                .evicted => evicted += 1,
            }
            leases +|= entry.leases;
        }
        return std.fmt.bufPrint(out, "{{\"active\":{d},\"sleeping_pinned\":{d},\"evicted\":{d},\"host_pinned_bytes\":{d}," ++
            "\"gpu_pinned_bytes\":{d},\"host_budget_bytes\":{d},\"gpu_budget_bytes\":{d}," ++
            "\"active_leases\":{d},\"hits\":{d},\"evictions\":{d}}}", .{ active, sleeping, evicted, self.host_pinned, self.gpu_pinned, self.budget.host, self.budget.gpu, leases, self.hits, self.evictions });
    }
};
