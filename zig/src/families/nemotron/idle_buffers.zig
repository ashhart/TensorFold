//! Native Metal owns these workspaces under the lane lock; retained snapshots own separate buffers/pages.
pub const Parking = @import("../../metal/idle_buffers.zig").Parking(@import("metal"));

pub fn reclaim(b: anytype, slots: bool) !void {
    if (b.caches.count() != 0 or b.pending != null) return error.MetalLiveCaches;
    try b.drain();
    if (!b.idle_transient.parked) {
        const p = &b.idle_transient;
        p.entries.clearRetainingCapacity();
        errdefer p.entries.clearRetainingCapacity();
        try p.fields(b.gpa, &b.scratch);
        if (b.wide) |*w| try p.fields(b.gpa, &w.s);
        if (b.head) |*h| {
            try p.fields(b.gpa, h);
            try p.fields(b.gpa, &h.scratch);
        }
        p.releaseDrained(b.residency);
    }
    if (!slots or b.idle_slots.parked) return;
    if (b.pool.free.items.len != b.pool.slots - 1 or b.pool.rids.items.len != b.o.streams + 2) return error.MetalLiveSlots;
    const p = &b.idle_slots;
    p.entries.clearRetainingCapacity();
    errdefer p.entries.clearRetainingCapacity();
    for (0..b.pool.layers) |i| {
        inline for (.{ "conv", "ssm", "raw", "dtraw" }) |name| try p.add(b.gpa, &@field(b.pool, name)[i], false);
    }
    try p.add(b.gpa, &b.pool.tree, false);
    p.releaseDrained(b.residency);
}

pub fn restore(b: anytype) !void {
    try b.idle_slots.restore(b.m.device, b.residency);
    try b.idle_transient.restore(b.m.device, b.residency);
}

pub fn dropTransient(b: anytype) void {
    if (b.head) |*h| if (!b.idle_transient.parked) h.deinit();
    if (b.wide) |*w| {
        if (!b.idle_transient.parked) w.s.deinit();
        w.ones.deinit();
        w.a.deinit();
    }
    if (!b.idle_transient.parked) b.scratch.deinit();
    b.idle_transient.deinit(b.gpa);
}

pub fn dropSlots(b: anytype) void {
    if (b.idle_slots.parked) {
        b.pool.free.deinit(b.gpa);
        b.pool.rids.deinit(b.gpa);
    } else b.pool.deinit();
    b.idle_slots.deinit(b.gpa);
}
