//! Failed prompt-cache lookups: each counted once, the first of a run named, the run's end noted with its length.
const pc = @import("prompt_cache.zig");

/// A lookup that failed: the request runs cold, from zero, and the next request looks up again as usual.
pub fn failed(s: *pc.Store, err: anyerror) void {
    s.counts.lookup_failed += 1;
    s.lookup_failing += 1;
    if (s.lookup_failing == 1) pc.note("lookup failed ({s}): this request runs from zero; the next looks up again", .{@errorName(err)});
}

/// A lookup that succeeded: a run of failures before it ends, noted once with how many there were.
pub fn succeeded(s: *pc.Store) void {
    if (s.lookup_failing == 0) return;
    pc.note("lookups succeed again after {d} failed", .{s.lookup_failing});
    s.lookup_failing = 0;
}
