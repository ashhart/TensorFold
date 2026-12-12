const Plan = @import("windows.zig").Plan;

pub const Budget = struct {
    extra: usize = 0,

    pub fn init(e: anytype, plans: []const Plan, calibration: bool) Budget {
        const cfg = e.cfg;
        if (!cfg.shared_grammar or calibration or e.alone or !cfg.family_streams or cfg.family_width < 2) return .{};
        if (cfg.plain_streams > 0 and plans.len >= cfg.plain_streams) return .{};
        for (plans) |p| if (unconstrained(p)) return .{}; // no peer slack is priced: extra rows delay text
        var free: usize = cfg.batch_rows;
        var active: usize = 0;
        for (plans) |p| {
            free -|= 1 + p.count();
            if (eligible(p)) active += 1;
        }
        if (active == 0) return .{};
        return .{ .extra = @min(cfg.family_width - 1, free / active) };
    }

    pub fn allow(b: Budget, p: Plan) usize {
        if (b.extra == 0 or !eligible(p)) return 0;
        return @min(b.extra, @as(usize, @intCast(@max(0, p.stream.draftRoom() - 1))));
    }

    /// A peer served this round without an active grammar, which optional grammar or history rows never help.
    fn unconstrained(p: Plan) bool {
        const c = p.stream.grammar orelse return true;
        return !c.active;
    }

    fn eligible(p: Plan) bool {
        const s = p.stream;
        const c = s.grammar orelse return false;
        return s.drafts and s.sampling == null and c.active and !c.finished() and
            p.kind == .none and p.count() == 0 and p.parents == null and s.draftRoom() > 1;
    }
};
