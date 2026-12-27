//! Backend.ready and Backend.grow: end one stream, not the round, when its next rows cannot be held.
const std = @import("std");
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

/// False when `ready` failed for `w`'s stream: that stream ends with `error`, the others run on.
fn readied(b: be.Backend, s: *Stream, w: be.Window) bool {
    const ready = b.vtable.ready orelse return true;
    ready(b.ptr, w) catch |err| {
        std.log.warn("lanes: a stream's next rows failed ({s}): that stream ends", .{@errorName(err)});
        s.finished = true;
        s.reason = .@"error";
        s.problem = @errorName(err);
        return false;
    };
    return true;
}

/// Takes every stream `ready` fails out of a shared round.
fn dropUnready(b: be.Backend, plans: *[]Plan, windows: *[]be.Window, out: *[]be.Verified, total: *u64) void {
    var n: usize = 0;
    for (0..plans.*.len) |i| {
        const s = plans.*[i].stream;
        if (!s.paused and !s.finished and !readied(b, s, windows.*[i])) {
            total.* -= windows.*[i].rows();
            continue;
        }
        plans.*[n] = plans.*[i];
        windows.*[n] = windows.*[i];
        out.*[n] = out.*[i];
        n += 1;
    }
    plans.* = plans.*[0..n];
    windows.* = windows.*[0..n];
    out.* = out.*[0..n];
}

/// A lone stream's verify; false when no forward ran: it failed, found no memory or was paused.
pub fn one(e: *Engine, s: *Stream, plan: Plan, windows: []const be.Window, out: []be.Verified) !bool {
    const b = e.backend;
    if (!readied(b, s, windows[0])) return false;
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
    mark(e, windows);
    try b.verify(windows, out);
    return true;
}

/// The policy clock's verify mark (attribution builds), right before a verify (or its issue).
pub fn mark(e: *Engine, windows: []const be.Window) void {
    if (comptime @import("profile").round_attribution.enabled) if (e.clock.vtable.policy != null) e.clock.policy(.verify, @import("policy_clock.zig").verifyKey(windows));
}

/// A shared round's windows that fit (preempting victims when supported), ready to verify; false when none run.
pub fn shared(e: *Engine, plans: *[]Plan, windows: *[]be.Window, out: *[]be.Verified, total: *u64) !bool {
    const b = e.backend;
    if (b.vtable.ready != null) dropUnready(b, plans, windows, out, total);
    const grow = b.vtable.grow orelse return plans.*.len > 0;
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
    return n > 0;
}
