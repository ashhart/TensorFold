//! Deferred DeltaNet bookkeeping beside a stream's frames: State keeps main's frozen shape, so its owner holds this.

/// Rows a deferred DeltaNet verify records (metal_gdn_replay.zig's max_rows).
pub const max_rows = 16;

/// Kept rows whose recurrent states a replay writes from frame slot `src` into `dst` (State's base and current).
pub const Replay = struct { src: usize, dst: usize, rows: usize };

/// One stream's deferral: armed for a working run, turned by keep into one owed replay, taken once before any begin.
pub const Defer = struct {
    armed: bool = false,
    owed: ?Replay = null,

    /// The working run on `s` records its DeltaNet rows instead of storing each row's state: all rows, at most 16.
    pub fn arm(d: *Defer, s: anytype) !void {
        if (s.phase != .working or s.last_only_run or s.rows > max_rows or d.owed != null) return error.Qwen4StatePhase;
        d.armed = true;
    }

    /// State.beginMode, refused while a replay is owed: the base copy would read the frame the replay rewrites.
    pub fn begin(d: *Defer, s: anytype, rows: usize, last_only: bool) !void {
        if (d.owed != null) return error.Qwen4StateReplayPending;
        try s.beginMode(rows, last_only);
        // Only a begun run drops the deferral: a refused begin left the run in progress, and its record, unchanged.
        d.armed = false;
    }

    /// State.keep; an armed run then owes a replay of the kept rows from the base frame into the current one.
    pub fn keep(d: *Defer, s: anytype, count: usize) !void {
        try s.keep(count);
        // Disarm only once State.keep succeeds: a refused keep stays armed for a retry; abort or reset ends it.
        if (d.armed and count != 0) d.owed = .{ .src = 1, .dst = 0, .rows = count };
        d.armed = false;
    }

    /// State.abort: the base frame comes back whole, so nothing is owed.
    pub fn abort(d: *Defer, s: anytype) !void {
        d.armed = false;
        try s.abort();
    }

    /// State.reset: zeroed frames owe nothing.
    pub fn reset(d: *Defer, s: anytype) !void {
        d.* = .{};
        try s.reset();
    }

    /// The replay keep owes, once: the caller queues it before any later read of the current frame.
    pub fn take(d: *Defer) ?Replay {
        defer d.owed = null;
        return d.owed;
    }
};
