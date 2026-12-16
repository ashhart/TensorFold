//! A stream's opt-in thinking landing (adaptive_effort.zig): a forced cue, then the close; "auto" lands early.
const std = @import("std");
const ae = @import("adaptive_effort.zig");
const Row = @import("logprob.zig").Row;

/// What a request arms: its plan under the budget, the cue's tokens and, for "auto", the signal to land early.
pub const Spec = struct { plan: ae.Plan, cue: []const u32, auto: ?ae.Auto = null };

pub const State = struct {
    plan: ae.Plan,
    cue: []const u32,
    auto: ?ae.Auto,
    cued: bool = false,
    due: bool = false, // "auto" settled within the tokens a commit is landing: the landing moves after them

    pub fn init(spec: Spec) State {
        return .{ .plan = spec.plan, .cue = spec.cue, .auto = spec.auto };
    }

    /// Whether "auto" reads each thinking token's chosen-token row.
    pub fn wantsRows(spec: ?Spec) bool {
        const s = spec orelse return false;
        return s.auto != null;
    }

    pub fn stage(l: *const State, t: ae.Think, n: usize) ae.Step {
        return ae.step(t, l.plan, n, l.cued);
    }

    pub fn room(l: *const State, t: ae.Think, n: usize) i64 {
        return ae.room(t, l.plan, n, l.cued) orelse 0;
    }

    /// The next stage falls within the next `rows` tokens (the budget active).
    pub fn within(l: *const State, t: ae.Think, n: usize, rows: usize) bool {
        const r = l.room(t, n);
        return r <= 0 or @as(u64, @intCast(r)) <= rows;
    }

    /// The cue's first token now, the rest forced after it; the thinking block stays open.
    pub fn startCue(l: *State, gpa: std.mem.Allocator, force: *std.ArrayList(u32)) !u32 {
        try force.ensureTotalCapacity(gpa, l.cue.len - 1);
        force.clearRetainingCapacity();
        force.appendSliceAssumeCapacity(l.cue[1..]);
        l.cued = true;
        l.auto = null;
        return l.cue[0];
    }

    /// One committed thinking token's row, before the cue: "auto" settles on its chosen-token NLL.
    pub fn observe(l: *State, row: Row) void {
        if (l.cued) return;
        if (l.auto) |*a| if (a.observe(-row.logprob)) {
            l.due = true;
        };
    }

    /// After a commit that ends at emitted index `n`: a settled "auto" starts its landing there, once.
    pub fn land(l: *State, n: usize) void {
        if (!l.due) return;
        l.due = false;
        l.auto = null;
        l.plan = ae.settle(l.plan, n);
    }
};
