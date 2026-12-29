//! A single-slot backend may start its next draft after the host publishes this round's tokens.
const std = @import("std");
const be = @import("backend.zig");
const Stream = @import("stream.zig").Stream;

pub const State = struct {
    request: ?be.DraftRequest = null,
    begun: bool = false, // the request's pass runs already (`hold`): Engine.settle drafts it before any other work
    follow: [128]u32 = undefined,
    rows: [128]u32 = undefined,

    pub fn put(l: *State, enabled: bool, r: be.DraftRequest) bool {
        if (!enabled or r.stream.sampling != null or r.stream.grammar != null or r.stream.logprobs != null or
            r.early or r.first != null or r.lanes != null or r.plan != null or r.ranks or !l.fits(r)) return false;
        std.debug.assert(l.request == null);
        if (!r.stream.finished) l.own(r);
        return true;
    }

    pub fn deferRequest(l: *State, backend: be.Backend, alone: bool, timed: bool, r: be.DraftRequest) !bool {
        if (l.put(backend.defer_lone_draft and alone, r)) return true;
        if (!alone or !l.fits(r)) return false;
        const begun = backend.vtable.draft_begun orelse return false;
        if (!try begun(backend.ptr, r, timed)) return false;
        l.hold(r);
        return true;
    }

    pub fn fits(l: *const State, r: be.DraftRequest) bool {
        const rows = r.rows orelse return false;
        return rows.len > 0 and rows.len <= l.rows.len and rows.len == r.follow.len;
    }

    /// Keeps `r`, which `fits` and whose pass runs (Backend.draft_begun), until the next round or other work.
    pub fn hold(l: *State, r: be.DraftRequest) void {
        std.debug.assert(l.request == null);
        l.own(r);
        l.begun = true;
    }

    fn own(l: *State, r: be.DraftRequest) void {
        @memcpy(l.rows[0..r.rows.?.len], r.rows.?);
        @memcpy(l.follow[0..r.follow.len], r.follow);
        l.request = r;
    }

    pub fn cancel(l: *State, s: *const Stream) void {
        if (l.request) |r| if (r.stream == s) {
            l.request = null;
            l.begun = false;
        };
    }

    pub fn flush(l: *State, e: anytype, ask: anytype) !void {
        return l.flushAt(e, ask, false);
    }

    pub fn flushEarly(l: *State, e: anytype, ask: anytype) !void {
        return l.flushAt(e, ask, true);
    }

    fn flushAt(l: *State, e: anytype, ask: anytype, early: bool) !void {
        var r = l.request orelse return;
        l.request = null;
        l.begun = false;
        // Release/detach cancels ownership; also reject a request no longer in the live list before dereferencing it.
        if (std.mem.indexOfScalar(*Stream, e.live.items, r.stream) == null or r.stream.finished) return;
        r.follow = l.follow[0..r.follow.len];
        r.rows = l.rows[0..r.rows.?.len];
        r.early_flush = early;
        try ask(e, &.{r});
    }
};
