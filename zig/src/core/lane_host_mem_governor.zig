//! The opt-in governor acts at existing engine-thread boundaries; backend allocations remain with their owners.
const std = @import("std");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const mg = @import("mem_governor");
const config = @import("mem_governor_config.zig");
const admission = @import("mem_governor_admission.zig");

pub inline fn state(h: *const LaneHost) ?*const mg.Governor {
    if (comptime !config.available) return null;
    const p = if (h.pressure) |*p| p else return null;
    return if (p.managed.governor) |*g| g else null;
}

fn measure(h: *const LaneHost, budget: u64) mg.MemoryTelemetry {
    if (h.memory) |source| if (source.read(source.ctx, false)) |memory|
        return admission.telemetry(memory, budget);
    // An unavailable allocator census cannot authorize another allocation.
    return .{ .total_budget_bytes = budget, .other_reserved_bytes = budget };
}

/// Returns true when this hook owns pressure policy; synchronous drops are followed by fresh allocator counts.
pub inline fn step(h: *LaneHost) bool {
    if (comptime !config.available) return false;
    if (state(h) == null) return false;
    h.lock();
    const g = &h.pressure.?.managed.governor.?;
    var telemetry = measure(h, g.config.total_budget_bytes);
    _ = g.machine.sample(telemetry);
    const stage = g.currentStage();
    h.unlock();
    const target = if (stage == .shed) g.config.hysteresis.shed_exit_bps else g.config.hysteresis.warn_exit_bps;
    if (h.cache) |store| shedStore(h, store, stage, target, &telemetry);
    for (h.scoped.slots.items) |slot| shedStore(h, slot.store, stage, target, &telemetry);
    // At a returned chunk boundary the backend owns committed KV; pausing never releases that stream.
    const hold = stage.isAtLeast(.shed);
    for (h.filling.items) |job| job.governed.paused = hold;
    return true;
}

fn shedStore(h: *LaneHost, store: *@import("prompt_cache.zig").Store, stage: mg.PressureStage, target: u16, telemetry: *mg.MemoryTelemetry) void {
    store.hold = stage != .normal;
    if (!store.hold) return;
    while (telemetry.pressureBps() > target) {
        const removed = @import("prompt_cache_shed.zig").shedOne(store, 0);
        telemetry.* = measure(h, telemetry.total_budget_bytes);
        if (!removed) break;
    }
}

pub inline fn holds(h: *const LaneHost) bool {
    const g = state(h) orelse return false;
    return g.currentStage().isAtLeast(.shed);
}

/// Held with no decoder left, the engine waits up to 100 ms: a cancel, submission or close wakes it sooner.
pub inline fn held(h: *LaneHost) bool {
    if (comptime !config.available) return false;
    if (!holds(h)) return false;
    h.lock();
    defer h.unlock();
    const quiet = h.core.activeCount() == 0 and !@import("lane_host_end.zig").hasPendingCancels(h) and !@import("lane_host_memory.zig").runnable(h);
    if (quiet and !h.closing.load(.acquire))
        h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
    return true;
}

pub inline fn queued(h: *LaneHost, job: *const Job) bool {
    const g = state(h) orelse return true;
    if (holds(h)) return false;
    // takeJob promises this job's lease under the same lock hold, before any backend call.
    admission.checkHeld(h.engine(), job.request, g.config.total_budget_bytes, if (h.kv) |*l| l else null) catch return false;
    return true;
}

/// The caller holds the ledger lock; only additional bytes are priced against the current commitments.
pub inline fn growing(h: *LaneHost, job: *const Job, bytes: u64) bool {
    if (comptime !config.available) return true;
    const g = state(h) orelse return true;
    admission.checkGrowthHeld(h.engine(), g.config.total_budget_bytes, &h.kv.?, job.lease, bytes) catch return false;
    return true;
}

pub inline fn paused(h: *const LaneHost, job: *const Job) bool {
    if (comptime !config.available) return false;
    return state(h) != null and job.governed.paused;
}

pub inline fn beforeChunk(h: *LaneHost, job: *Job) bool {
    if (comptime !config.available) return false;
    if (state(h) == null) return false;
    _ = step(h);
    return job.governed.paused;
}

pub inline fn opened(h: *const LaneHost, job: *Job) void {
    if (comptime !config.available) return;
    if (state(h) == null) return;
    job.governed = .{};
}

/// Only a successfully returned backend call publishes its cursor; failures retain the previous commit.
pub inline fn committed(h: *const LaneHost, job: *Job, done: bool) void {
    if (comptime !config.available) return;
    if (state(h) == null) return;
    const rows: u32 = if (done) @intCast(job.stream.prompt_len) else job.stream.fill_at.load(.monotonic);
    job.governed.committed.store(rows, .release);
}

pub inline fn progress(h: *const LaneHost, job: *const Job) u32 {
    if (comptime config.available) if (state(h) != null) return job.governed.committed.load(.acquire);
    return job.stream.fill_at.load(.monotonic);
}
