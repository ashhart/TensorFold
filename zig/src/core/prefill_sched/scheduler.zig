const std = @import("std");
const preemption = @import("preemption.zig");
const Telemetry = @import("telemetry.zig").Telemetry;

pub const Error = preemption.Error || error{
    InvalidCapacity,
    InvalidParallel,
    InvalidAging,
    DuplicateRequest,
    QueueFull,
    SequenceExhausted,
    UnknownRequest,
    NotRunning,
    PrefillIncomplete,
};

pub const State = enum { free, waiting, running };

pub const Slot = struct {
    state: State = .free,
    id: u64 = 0,
    progress: preemption.Progress = .{},
    arrival: u64 = 0,
    wait_ticks: u64 = 0,
};

pub const Config = struct {
    hard_cap: usize,
    max_running: usize,
    aging_ticks: u64 = 64,
};

pub const Admission = struct {
    id: u64,
    next_token: u64,
    remaining_tokens: u64,
};

// Single-owner bookkeeping with caller-owned storage; serialize calls with the serving loop.
pub const Scheduler = struct {
    slots: []Slot,
    hard_cap: usize,
    max_running: usize,
    aging_ticks: u64,
    running_count: usize = 0,
    next_arrival: u64 = 0,
    telemetry: Telemetry = .{},

    pub fn init(slots: []Slot, config: Config) Error!Scheduler {
        if (config.hard_cap == 0 or config.hard_cap > slots.len) return error.InvalidCapacity;
        if (config.max_running == 0 or config.max_running > config.hard_cap) return error.InvalidParallel;
        if (config.aging_ticks == 0) return error.InvalidAging;
        @memset(slots, Slot{});
        return .{
            .slots = slots,
            .hard_cap = config.hard_cap,
            .max_running = config.max_running,
            .aging_ticks = config.aging_ticks,
        };
    }

    pub fn setMaxParallel(self: *Scheduler, max_running: usize) Error!void {
        if (max_running == 0 or max_running > self.hard_cap) return error.InvalidParallel;
        self.max_running = max_running;
    }

    pub fn enqueue(self: *Scheduler, id: u64, prompt: u64, cached: u64, block: u64) Error!void {
        if (self.find(id) != null) return error.DuplicateRequest;
        const progress = try preemption.Progress.init(prompt, cached, block);
        if (self.next_arrival == std.math.maxInt(u64)) return error.SequenceExhausted;
        for (self.slots) |*slot| {
            if (slot.state != .free) continue;
            slot.* = .{ .state = .waiting, .id = id, .progress = progress, .arrival = self.next_arrival };
            self.next_arrival += 1;
            return;
        }
        return error.QueueFull;
    }

    // Waiting age saturates independently per request, so clock wrap cannot strand old requests.
    pub fn tick(self: *Scheduler, elapsed: u64) void {
        for (self.slots) |*slot| {
            if (slot.state == .waiting) slot.wait_ticks +|= elapsed;
        }
    }

    // Each available admission attempt adds one wait tick; aged requests precede SPF in arrival order.
    pub fn admit(self: *Scheduler) ?Admission {
        if (self.running_count >= self.max_running) return null;
        self.tick(1);
        var fifo: ?usize = null;
        var shortest: ?usize = null;
        var aged: ?usize = null;
        for (self.slots, 0..) |slot, i| {
            if (slot.state != .waiting) continue;
            if (fifo == null or slot.arrival < self.slots[fifo.?].arrival) fifo = i;
            if (shortest == null or shorter(slot, self.slots[shortest.?])) shortest = i;
            if (slot.wait_ticks >= self.aging_ticks and
                (aged == null or slot.arrival < self.slots[aged.?].arrival)) aged = i;
        }
        const index = aged orelse shortest orelse return null;
        if (index != shortest.?) {
            self.telemetry.aging_promotions +|= 1;
        } else if (index != fifo.?) {
            self.telemetry.spf_reorders +|= 1;
        }
        const slot = &self.slots[index];
        slot.state = .running;
        slot.wait_ticks = 0;
        self.running_count += 1;
        return .{
            .id = slot.id,
            .next_token = slot.progress.done_tokens,
            .remaining_tokens = slot.progress.remaining(),
        };
    }

    pub fn recordDone(self: *Scheduler, id: u64, done_tokens: u64) Error!void {
        const slot = try self.running(id);
        try slot.progress.recordDone(done_tokens);
    }

    // Requeue the same request and retained prefix; a preemption begins a fresh waiting interval.
    pub fn preempt(self: *Scheduler, id: u64) Error!preemption.Resume {
        const slot = try self.running(id);
        const retained = slot.progress.preempt(&self.telemetry);
        slot.state = .waiting;
        slot.wait_ticks = 0;
        self.running_count -= 1;
        return retained;
    }

    pub fn complete(self: *Scheduler, id: u64) Error!void {
        const slot = try self.running(id);
        if (slot.progress.remaining() != 0) return error.PrefillIncomplete;
        slot.* = .{};
        self.running_count -= 1;
    }

    pub fn cancel(self: *Scheduler, id: u64) Error!void {
        const index = self.find(id) orelse return error.UnknownRequest;
        if (self.slots[index].state == .running) self.running_count -= 1;
        self.slots[index] = .{};
    }

    pub fn snapshot(self: Scheduler, id: u64) ?Slot {
        return self.slots[self.find(id) orelse return null];
    }

    pub fn waitingCount(self: Scheduler) usize {
        var count: usize = 0;
        for (self.slots) |slot| {
            if (slot.state == .waiting) count += 1;
        }
        return count;
    }

    fn find(self: Scheduler, id: u64) ?usize {
        for (self.slots, 0..) |slot, i| {
            if (slot.state != .free and slot.id == id) return i;
        }
        return null;
    }

    fn running(self: *Scheduler, id: u64) Error!*Slot {
        const index = self.find(id) orelse return error.UnknownRequest;
        const slot = &self.slots[index];
        if (slot.state != .running) return error.NotRunning;
        return slot;
    }
};

fn shorter(a: Slot, b: Slot) bool {
    const left = a.progress.remaining();
    const right = b.progress.remaining();
    return left < right or (left == right and a.arrival < b.arrival);
}
