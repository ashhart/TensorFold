//! Backend.grow: relieve KV pressure via lane preemption before cutting a stream with `length`.
const be = @import("backend.zig");
const Engine = @import("engine.zig").Engine;
const Plan = @import("windows.zig").Plan;
const preempt = @import("preempt.zig");
const Stream = @import("stream.zig").Stream;

/// End `s` with `length` when no memory can be made for its next rows.
fn cut(s: *Stream) void {
    s.finished = true;
    s.reason = .length;
    s.problem = "the server had no KV memory left for this reply's next rows";
}

/// A lone stream's verify; false when its rows found no memory or it was paused and no forward ran.
pub fn one(e: *Engine, s: *Stream, plan: Plan, windows: []const be.Window, out: []be.Verified) !bool {
    const b = e.backend;
    if (b.vtable.grow) |grow| {
        if (!grow(b.ptr, windows[0])) {
            switch (try preempt.relieveOne(e, s, plan, windows[0])) {
                .ok => {},
                .paused_self => return false,
                .cut => {
                    cut(s);
                    return false;
                },
            }
        }
    }
    if (comptime @import("profile").round_attribution.enabled) if (e.clock.vtable.policy != null) e.clock.policy(.verify, @import("policy_clock.zig").verifyKey(windows));
    try b.verify(windows, out);
    return true;
}

/// A shared round's verify over windows that fit (preempting victims when supported); false when none run.
pub fn shared(e: *Engine, plans: *[]Plan, windows: *[]be.Window, out: *[]be.Verified, total: *u64) !bool {
    const b = e.backend;
    const grow = b.vtable.grow orelse {
        if (plans.*.len == 0) return false;
        if (comptime @import("profile").round_attribution.enabled) if (e.clock.vtable.policy != null) e.clock.policy(.verify, @import("policy_clock.zig").verifyKey(windows.*));
        try b.verify(windows.*, out.*);
        return true;
    };
    var n: usize = 0;
    const len = plans.*.len;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        const p = plans.*[i];
        const w = windows.*[i];
        const o = out.*[i];
        if (p.stream.paused or p.stream.finished) {
            total.* -= w.rows();
            continue;
        }
        if (!grow(b.ptr, w)) {
            const rem = if (i + 1 < len) plans.*[i + 1 .. len] else &.{};
            switch (try preempt.relieveShared(e, p.stream, p, w, plans.*, windows.*, out.*, &n, rem, total)) {
                .ok => {},
                .paused_self => {
                    total.* -= w.rows();
                    continue;
                },
                .cut => {
                    cut(p.stream);
                    total.* -= w.rows();
                    continue;
                },
            }
        }
        plans.*[n] = p;
        windows.*[n] = w;
        out.*[n] = o;
        n += 1;
    }
    plans.* = plans.*[0..n];
    windows.* = windows.*[0..n];
    out.* = out.*[0..n];
    if (n == 0) return false;
    if (comptime @import("profile").round_attribution.enabled) if (e.clock.vtable.policy != null) e.clock.policy(.verify, @import("policy_clock.zig").verifyKey(windows.*));
    try b.verify(windows.*, out.*);
    return true;
}
