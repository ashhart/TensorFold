//! An engine thread that fails initialization closes admission and ends all queued work.
pub fn start(h: anytype) bool {
    @import("lane_host_status.zig").engineStart(h);
    if (comptime @import("mem_governor_config.zig").budget > 0) {
        if (h.rounds != null or !h.core.fills() or !h.core.backend.vtable.reports_fill or h.memory == null) {
            h.lock();
            h.closing.store(true, .release);
            h.halt_reason = "memory governor requires allocator telemetry and chunked lane prefill";
            h.wake.broadcast(h.io);
            h.unlock();
            @import("lane_halt.zig").haltAll(h, h.halt_reason.?);
            return false;
        }
    } // the engine thread's id, for its counted lock waits
    if (h.on_thread) |t| t.run(t.ctx) catch |e| {
        h.lock();
        h.closing.store(true, .release);
        h.halt_reason = @errorName(e);
        h.wake.broadcast(h.io);
        h.unlock();
        @import("lane_halt.zig").haltAll(h, @errorName(e));
        return false;
    };
    return true;
}
