//! Backend.prefill_step over a target's begin / piece / finish (Options.steps): the lane host's rounds between steps.
const lanes = @import("lanes");
const ln = @import("lanes.zig");
const Stream = lanes.Stream;

/// A prompt step: begun on the first call, a piece of the step's rows while more are left, else `finish` on the rest.
pub fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
    const x: *ln.Lanes = @ptrCast(@alignCast(ptr));
    if (s.prompt_logprobs != null and x.state(s) == null) return whole(x, s);
    const st = x.state(s) orelse try begin(x, s);
    // a failed step frees the slot here: the target abandons the prompt, the lane goes back to the free list
    errdefer ln.Lanes.release(x, s);
    if (s.isCancelled()) return error.Cancelled;
    const ids = s.prompt();
    const step = if (x.streams.count() <= 1 and x.opts.solo_step_rows > x.opts.step_rows) x.opts.solo_step_rows else x.opts.step_rows;
    const rows: u64 = @max(1, if (max_rows > 0) max_rows else step);
    try x.settle();
    const end = spanEnd(s, st.len + rows);
    if (ids.len > end) {
        try x.target.piece(st.slot, ids, st.len, end, false);
        st.len = end;
        s.fill_at.store(@intCast(st.len), .monotonic);
        return false;
    }
    try x.finished(st, ids, try x.target.finish(st.slot, ids, s.sampling, ids.len));
    s.fill_at.store(@intCast(ids.len), .monotonic);
    return true;
}

/// A prompt that asks for its rows runs whole, as without steps: the target scores them over a whole prompt only.
fn whole(x: *ln.Lanes, s: *Stream) !bool {
    try ln.Lanes.prefill(x, s);
    s.fill_at.store(@intCast(s.prompt().len), .monotonic);
    return true;
}

/// A step's end, moved past an image span it would cut: the encoder takes a span's rows in one piece.
fn spanEnd(s: *const Stream, end: u64) u64 {
    var e = end;
    for (s.images) |im| if (e > im.at and e < @as(u64, im.at) + im.tokens) {
        e = @as(u64, im.at) + im.tokens;
    };
    return e;
}

/// The stream's slot and target prompt begun: its rows held so far are the kept ones the target restored.
fn begin(x: *ln.Lanes, s: *Stream) !*ln.St {
    const b = try ln.Lanes.begin(x, s);
    s.cached = @intCast(b.cached);
    s.cache_why = b.why;
    const st = x.state(s).?;
    st.len = b.cached;
    s.fill_at.store(@intCast(b.cached), .monotonic);
    return st;
}
