//! TF_VERIFY_SINK_AUDIT at startup: the registry row checks its text; this refuses `1` where no engine runs the audit.
const std = @import("std");
const environment = @import("environment.zig");

pub const name: [:0]const u8 = "TF_VERIFY_SINK_AUDIT";

/// The refusal a start returns for exact `1` when its engine's verify rounds do not run the audit, else null.
pub fn unwired(a: std.mem.Allocator, env: anytype, wired: bool) !?[]const u8 {
    const raw = lookup(env, name) orelse return null;
    if (wired or !std.mem.eql(u8, raw, "1")) return null;
    return try std.fmt.allocPrint(a, "{s}=1: this engine's verify rounds do not run the sink audit; unset it or set 0", .{name});
}

/// `env`'s text for `key`: the generic startup read, registered in tools/zig/env_lookups.py so discovery sees it.
fn lookup(env: anytype, key: [:0]const u8) ?[]const u8 {
    return env.get(key);
}

/// Every engine start's environment admission: the registry's refusal for `flags`, then `unwired` for an unwired audit.
pub fn startup(a: std.mem.Allocator, env: anytype, flags: environment.Flags) !?[]const u8 {
    if (try environment.refusal(a, env, flags)) |why| return why;
    return unwired(a, env, false);
}
