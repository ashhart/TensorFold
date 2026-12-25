//! Admission checks are repeated only when weight restoration let other callers take the host lock.
const api = @import("engine_api.zig");
const LaneHost = api.LaneHost;
const activity = @import("lane_activity.zig");
const admit = @import("lane_host_admit.zig");
const ends = @import("lane_host_end.zig");
const pressure = @import("lane_host_pressure.zig");

fn check(h: *LaneHost) api.SubmitError!void {
    const unavailable = h.closing.load(.acquire) or h.stall.unhealthy.load(.acquire) or (if (h.health) |source| !source.read(source.ctx) else false);
    if (admit.queueFull(h.queued.items.len)) return error.Busy;
    if (unavailable) return error.Closed;
    if (h.stale.load(.acquire)) return error.Stale;
    if (pressure.refuses(h)) return error.MemoryPressure;
}

pub fn enqueue(h: *LaneHost, job: *LaneHost.Job) api.SubmitError!void {
    errdefer h.gpa.destroy(job);
    try check(h);
    const unlocked = try activity.restoreWork(h, job.id);
    if (unlocked) try check(h);
    var at = h.queued.items.len; // foreground before background, each in arrival order
    while (!job.request.background and at > 0 and h.queued.items[at - 1].request.background) at -= 1;
    h.queued.insert(h.gpa, at, job) catch return error.Busy;
    if (unlocked and h.restoration.cancelled) ends.queueCancelLocked(h, job.id);
}
