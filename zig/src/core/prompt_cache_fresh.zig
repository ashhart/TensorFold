//! An idle warm pass evicts no state used since it queued, beyond its own conversation's (#10947).
const pc = @import("prompt_cache.zig");
const policy = @import("prompt_cache_policy.zig");

/// Whether `e` stays out of the victim order: used after the scoped warm pass queued and off its token path.
pub fn spares(s: *const pc.Store, e: *const pc.Entry, skip: ?*pc.Entry, prompt: []const u32) bool {
    const since = s.fresh orelse return false;
    return e.used > since and !policy.own(e, skip, prompt);
}

/// A warm pass's state kept out, counted as refused: it fits only by evicting a fresher state or one in use.
pub fn refuse(s: *pc.Store, at: u32, bytes: u64) bool {
    s.counts.refused += 1;
    pc.note("idle warm pass kept nothing at {d} tokens: {d} MiB needs a state used since it queued", .{ at, bytes >> 20 });
    return false;
}
