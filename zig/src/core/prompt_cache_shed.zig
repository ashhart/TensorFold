//! Memory pressure drops idle states incrementally or down to a fixed watermark.
const pc = @import("prompt_cache.zig");

fn dropOne(s: *pc.Store, mark: u64) bool {
    if (s.held <= mark) return false;
    const i = @import("prompt_cache_policy.zig").victimBut(s, null, &.{}, 0) orelse return false;
    s.entries.items[i].removed_as = .shed;
    s.entries.items[i].gone = .shed;
    s.remove(i);
    s.counts.evicted += 1;
    return true;
}

fn trim(s: *pc.Store, mark: u64) void {
    const room = mark -| s.held;
    if (s.family.vtable.trim) |f| if (s.spare() > room) f(s.family.ptr, room);
}

/// Drop at most one idle victim, then let an adaptive caller sample allocator pressure again.
pub fn shedOne(s: *pc.Store, mark: u64) bool {
    s.collectExpired();
    const went = dropOne(s, mark);
    trim(s, mark);
    return went;
}

/// Idle states yield to active borrowers up to the watermark; pressure never fences a pinned disk gather.
pub fn shed(s: *pc.Store, mark: u64) bool {
    s.collectExpired();
    var went = false;
    while (dropOne(s, mark)) went = true;
    trim(s, mark);
    return went;
}
