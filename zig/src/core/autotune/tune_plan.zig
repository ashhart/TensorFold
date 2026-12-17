//! The tune argument and presentation contract; callers own dispatch and serving admission.

const std = @import("std");
const fp = @import("fingerprint.zig");
const knobs = @import("knobs.zig");
const gov = @import("governor.zig");
const idle = @import("idle_scheduler.zig");
const store = @import("profile.zig");

pub const Action = enum { run, inspect, reset };
pub const Verify = enum { exact };
pub const ParseError = error{ UnknownArgument, MissingValue, DuplicateArgument, BadModel, BadWorkload, BadVerify, BadBudget, Conflict, MissingTarget };

pub const Plan = struct {
    model_sha: fp.Hex,
    workload: knobs.TrafficDomain,
    action: Action = .run,
    dry_run: bool = false,
    verify: Verify = .exact,
    budget: gov.Budget = .{},

    pub fn validate(self: Plan) ParseError!void {
        fp.checkHex(&self.model_sha) catch return error.BadModel;
        try self.budget.validate();
        if (self.action != .run and self.dry_run) return error.Conflict;
    }

    pub fn executesTrials(self: Plan) bool {
        self.validate() catch return false;
        return self.action == .run and !self.dry_run;
    }

    /// Validate target identity before inspect, reset or dry-run can access a profile.
    pub fn matches(self: Plan, key: store.StoreKey) bool {
        self.validate() catch return false;
        key.validate() catch return false;
        return std.mem.eql(u8, &self.model_sha, &key.model);
    }
};

const Flag = enum { model, workload, verify, dry_run, inspect, reset, trials, wall, trial, cooldown };

fn flagOf(arg: []const u8) ParseError!Flag {
    const names = [_][]const u8{
        "--model-sha", "--workload",  "--verify",   "--dry-run",     "--inspect", "--reset",
        "--trials",    "--budget-ms", "--trial-us", "--cooldown-ms",
    };
    for (names, 0..) |name, i| if (std.mem.eql(u8, arg, name)) return @fromBackingInt(@intCast(i));
    return error.UnknownArgument;
}

fn number(value: []const u8, scale: u64) ParseError!u64 {
    if (value.len == 0) return error.BadBudget;
    for (value) |c| if (!std.ascii.isDigit(c)) return error.BadBudget;
    const n = std.fmt.parseInt(u64, value, 10) catch return error.BadBudget;
    if (n == 0) return error.BadBudget;
    return std.math.mul(u64, n, scale) catch error.BadBudget;
}

/// Arguments after `tensorfold tune`; model digest and workload are always explicit, even for inspection.
pub fn parse(args: []const []const u8) ParseError!Plan {
    var plan: Plan = .{ .model_sha = undefined, .workload = undefined };
    var seen: std.EnumSet(Flag) = .empty;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = try flagOf(args[i]);
        if (seen.contains(flag)) return error.DuplicateArgument;
        seen.insert(flag);
        switch (flag) {
            .dry_run => plan.dry_run = true,
            .inspect => plan.action = .inspect,
            .reset => plan.action = .reset,
            else => {
                i += 1;
                if (i == args.len) return error.MissingValue;
                const value = args[i];
                switch (flag) {
                    .model => plan.model_sha = fp.hexFromSlice(value) catch return error.BadModel,
                    .workload => plan.workload = std.meta.stringToEnum(knobs.TrafficDomain, value) orelse return error.BadWorkload,
                    .verify => if (!std.mem.eql(u8, value, "exact")) return error.BadVerify,
                    .trials => plan.budget.max_trials = std.math.cast(u32, try number(value, 1)) orelse return error.BadBudget,
                    .wall => plan.budget.wall_ns = try number(value, std.time.ns_per_ms),
                    .trial => plan.budget.trial_ns = try number(value, std.time.ns_per_us),
                    .cooldown => plan.budget.cooldown_ns = try number(value, std.time.ns_per_ms),
                    else => unreachable,
                }
            },
        }
    }
    if (!seen.contains(.model) or !seen.contains(.workload)) return error.MissingTarget;
    if (seen.contains(.inspect) and seen.contains(.reset)) return error.Conflict;
    if (plan.action != .run and (seen.contains(.trials) or seen.contains(.wall) or
        seen.contains(.trial) or seen.contains(.cooldown))) return error.Conflict;
    try plan.validate();
    return plan;
}

pub const Snapshot = struct {
    state: idle.State,
    active_requests: u32,
    counts: idle.Counters,
    winner: ?store.Winner,

    /// Capture on the scheduler owner; only the active request counter is read across threads.
    pub fn capture(scheduler: *const gov.Scheduler) Snapshot {
        const active = scheduler.signals.active_requests.load(.acquire);
        return .{
            .state = if (active > 0 and scheduler.state != .yielding) .active else scheduler.state,
            .active_requests = active,
            .counts = scheduler.counts,
            .winner = scheduler.profile.winnerFor(scheduler.domain),
        };
    }

    fn verified(self: Snapshot) ?store.Winner {
        if (self.winner) |w| if (w.sealed() and w.gain_bps > 0 and w.gain_bps <= 10_000) return w;
        return null;
    }

    /// Integer hundredths keep JSON and banners stable across platforms and locale settings.
    pub fn json(self: Snapshot, buf: []u8) error{NoSpaceLeft}![]const u8 {
        const winner = self.verified();
        const bps = if (winner) |w| w.gain_bps else 0;
        var seal_buf: [66]u8 = undefined;
        const seal: []const u8 = if (winner) |w| blk: {
            seal_buf[0] = '"';
            seal_buf[65] = '"';
            seal_buf[1..65].* = std.fmt.bytesToHex(w.reference, .lower);
            break :blk &seal_buf;
        } else "null";
        return std.fmt.bufPrint(
            buf,
            "{{\"state\":\"{t}\",\"active_requests\":{d},\"verified_speedup_percent\":{d}.{d:0>2}," ++
                "\"candidates_tested\":{d},\"candidates_blacklisted\":{d},\"candidates_promoted\":{d}," ++
                "\"exactness_seal_sha256\":{s}}}",
            .{ self.state, self.active_requests, bps / 100, bps % 100, self.counts.tested, self.counts.blacklisted, self.counts.promoted, seal },
        );
    }

    pub fn banner(self: Snapshot, buf: []u8) error{NoSpaceLeft}![]const u8 {
        if (self.verified()) |w| return std.fmt.bufPrint(
            buf,
            "TF Autopilot: measured latency speedup {d}.{d:0>2}% | SHA-256 exact seal {s}",
            .{ w.gain_bps / 100, w.gain_bps % 100, &std.fmt.bytesToHex(w.reference, .lower) },
        );
        return std.fmt.bufPrint(buf, "TF Autopilot: {t} | no verified speedup", .{self.state});
    }
};
