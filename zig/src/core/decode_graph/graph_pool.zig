const std = @import("std");
const keys = @import("graph_key.zig");
const replay = @import("replay_plan.zig");

var incarnation_counter = std.atomic.Value(u64).init(1);

fn nextIncarnation(counter: *std.atomic.Value(u64)) !u64 {
    var value = counter.load(.monotonic);
    while (true) {
        if (value == std.math.maxInt(u64)) return error.PoolIncarnationExhausted;
        value = counter.cmpxchgWeak(value, value + 1, .monotonic, .monotonic) orelse return value;
    }
}

pub const Fence = struct { incarnation: u64, timeline: u64, value: u64 };
pub const Destroy = *const fn (context: *anyopaque, executable: usize) void;

const Entry = struct {
    plan: replay.Plan,
    hash: u64,
    executable: usize,
    generation: u64,
    used: u64,
};
const Retired = struct { executable: usize, generation: u64 };
const Flight = struct { generation: u64, serial: u64, fence: ?u64 = null };

pub const Lease = struct {
    owner: *const Pool,
    incarnation: u64,
    slot: usize,
    serial: u64,
    generation: u64,
    executable: usize,
};
pub const Prepared = union(enum) {
    eager: replay.Reason,
    replay: struct { lease: Lease, patches: []const replay.Patch },
};

// Caller serializes access and keeps all captured buffers alive through completion on this ordered timeline.
pub const Pool = struct {
    allocator: std.mem.Allocator,
    entries: []?Entry,
    retired: []?Retired,
    flights: []?Flight,
    context: *anyopaque,
    destroy: Destroy,
    incarnation: u64,
    timeline: u64,
    serial: u64 = 0,
    last_submitted: u64 = 0,
    completed: u64 = 0,
    closing: bool = false,

    pub fn init(allocator: std.mem.Allocator, cap: usize, max_flights: usize, timeline: u64, context: *anyopaque, destroy: Destroy) !Pool {
        if (cap == 0 or max_flights == 0 or timeline == 0) return error.InvalidCapacity;
        const incarnation = try nextIncarnation(&incarnation_counter);
        const entries = try allocator.alloc(?Entry, cap);
        errdefer allocator.free(entries);
        const retired = try allocator.alloc(?Retired, max_flights);
        errdefer allocator.free(retired);
        const flights = try allocator.alloc(?Flight, max_flights);
        @memset(entries, null);
        @memset(retired, null);
        @memset(flights, null);
        return .{
            .allocator = allocator,
            .entries = entries,
            .retired = retired,
            .flights = flights,
            .context = context,
            .destroy = destroy,
            .incarnation = incarnation,
            .timeline = timeline,
        };
    }

    // Capture and proof runs finish before ownership transfers on success; each new entry starts unqualified.
    pub fn install(self: *Pool, plan: replay.Plan, executable: usize) !void {
        if (self.closing) return error.Closed;
        try plan.validate();
        if (executable == 0) return error.InvalidExecutable;
        if (self.find(plan.key) != null) return error.AlreadyPresent;
        for (self.entries) |entry| {
            if (entry) |e| if (e.executable == executable) return error.DuplicateExecutable;
        }
        for (self.retired) |entry| {
            if (entry) |e| if (e.executable == executable) return error.DuplicateExecutable;
        }
        const generation = try self.next();
        var selected: usize = 0;
        for (self.entries, 0..) |entry, index| {
            if (entry == null) {
                selected = index;
                break;
            }
            if (entry.?.used < self.entries[selected].?.used) selected = index;
        }
        try self.retire(selected);
        self.entries[selected] = .{
            .plan = plan,
            .hash = plan.key.hash(),
            .executable = executable,
            .generation = generation,
            .used = generation,
        };
        self.entries[selected].?.plan.qualified = false;
    }

    pub fn qualify(self: *Pool, key: keys.Key, eager: replay.StateBits, captured: replay.StateBits) !void {
        if (self.closing) return error.Closed;
        const index = self.find(key) orelse return error.Miss;
        if (self.pinned(self.entries[index].?.generation)) return error.InFlight;
        try self.entries[index].?.plan.qualify(eager, captured);
    }

    // Validation finishes before output is written or a generation is pinned; the hit path never allocates.
    pub fn prepare(self: *Pool, key: keys.Key, values: replay.Values, output: []replay.Patch) Prepared {
        if (self.closing) return .{ .eager = .closed };
        const index = self.find(key) orelse return .{ .eager = .miss };
        var flight_slot: ?usize = null;
        for (self.flights, 0..) |flight, slot| {
            if (flight == null) {
                flight_slot = slot;
                break;
            }
        }
        const slot = flight_slot orelse return .{ .eager = .busy };
        if (self.serial == std.math.maxInt(u64)) return .{ .eager = .busy };
        const entry = &self.entries[index].?;
        switch (entry.plan.prepare(key, values, output)) {
            .eager => |why| return .{ .eager = why },
            .replay => |patches| {
                const serial = self.next() catch return .{ .eager = .busy };
                self.flights[slot] = .{ .generation = entry.generation, .serial = serial };
                entry.used = serial;
                return .{ .replay = .{
                    .lease = .{ .owner = self, .incarnation = self.incarnation, .slot = slot, .serial = serial, .generation = entry.generation, .executable = entry.executable },
                    .patches = patches,
                } };
            },
        }
    }

    pub fn makeFence(self: *const Pool, value: u64) Fence {
        return .{ .incarnation = self.incarnation, .timeline = self.timeline, .value = value };
    }

    // Reserve a strictly increasing fence before enqueue; only verified backend completion releases this pin.
    pub fn submit(self: *Pool, lease: Lease, fence: Fence) !void {
        const flight = try self.validateLease(lease);
        if (fence.incarnation != self.incarnation) return error.StalePoolIncarnation;
        if (flight.fence != null) return error.AlreadySubmitted;
        var resident = false;
        for (self.entries) |entry| {
            if (entry) |e| if (e.generation == lease.generation) {
                resident = true;
                break;
            };
        }
        if (!resident) return error.InvalidatedLease;
        if (fence.timeline != self.timeline or fence.value <= self.last_submitted) return error.InvalidFence;
        flight.fence = fence.value;
        self.last_submitted = fence.value;
    }

    pub fn cancel(self: *Pool, lease: Lease) !void {
        const active = try self.validateLease(lease);
        if (active.fence != null) return error.InFlight;
        self.flights[lease.slot] = null;
        self.collect();
    }

    pub fn complete(self: *Pool, fence: Fence) !void {
        if (fence.incarnation != self.incarnation) return error.StalePoolIncarnation;
        if (fence.timeline != self.timeline or fence.value > self.last_submitted) return error.InvalidFence;
        self.completed = @max(self.completed, fence.value);
        for (self.flights) |*slot| {
            if (slot.*) |active| {
                if (active.fence) |value| if (value <= self.completed) {
                    slot.* = null;
                };
            }
        }
        self.collect();
    }

    pub fn invalidate(self: *Pool, key: keys.Key) !bool {
        const index = self.find(key) orelse return false;
        try self.retire(index);
        return true;
    }

    pub fn close(self: *Pool) !void {
        self.closing = true;
        for (self.entries, 0..) |_, index| try self.retire(index);
    }

    // A failed deinit preserves all storage and handles so completion can safely drain outstanding work.
    pub fn deinit(self: *Pool) !void {
        for (self.flights) |active| if (active != null) return error.InFlight;
        try self.close();
        self.collect();
        self.allocator.free(self.flights);
        self.allocator.free(self.retired);
        self.allocator.free(self.entries);
        self.* = undefined;
    }

    fn next(self: *Pool) !u64 {
        if (self.serial == std.math.maxInt(u64)) return error.GenerationExhausted;
        self.serial += 1;
        return self.serial;
    }

    fn find(self: *const Pool, key: keys.Key) ?usize {
        key.validate() catch return null;
        const hash = key.hash();
        for (self.entries, 0..) |entry, index| {
            if (entry) |e| if (e.hash == hash and e.plan.key.eql(key)) return index;
        }
        return null;
    }

    fn validateLease(self: *Pool, lease: Lease) !*Flight {
        if (lease.owner != self) return error.StaleLease;
        if (lease.incarnation != self.incarnation) return error.StalePoolIncarnation;
        if (lease.slot >= self.flights.len) return error.StaleLease;
        const active = &(self.flights[lease.slot] orelse return error.StaleLease);
        if (active.serial != lease.serial or active.generation != lease.generation) return error.StaleLease;
        return &self.flights[lease.slot].?;
    }

    fn pinned(self: *const Pool, generation: u64) bool {
        for (self.flights) |active| {
            if (active) |f| if (f.generation == generation) return true;
        }
        return false;
    }

    fn retire(self: *Pool, index: usize) !void {
        const entry = self.entries[index] orelse return;
        if (!self.pinned(entry.generation)) {
            self.destroy(self.context, entry.executable);
            self.entries[index] = null;
            return;
        }
        for (self.retired) |*slot| {
            if (slot.* == null) {
                slot.* = .{ .executable = entry.executable, .generation = entry.generation };
                self.entries[index] = null;
                return;
            }
        }
        return error.DeferredFull;
    }

    fn collect(self: *Pool) void {
        for (self.retired) |*slot| {
            if (slot.*) |entry| if (!self.pinned(entry.generation)) {
                self.destroy(self.context, entry.executable);
                slot.* = null;
            };
        }
    }
};

test "decode graph pool: incarnation counter never wraps or reuses an identity" {
    var counter = std.atomic.Value(u64).init(std.math.maxInt(u64) - 1);
    try std.testing.expectEqual(std.math.maxInt(u64) - 1, try nextIncarnation(&counter));
    try std.testing.expectError(error.PoolIncarnationExhausted, nextIncarnation(&counter));
    try std.testing.expectError(error.PoolIncarnationExhausted, nextIncarnation(&counter));
    try std.testing.expectEqual(std.math.maxInt(u64), counter.load(.monotonic));
}
