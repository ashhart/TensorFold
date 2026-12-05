//! The planner's verdict as the lane host's (sched_host.zig): which hold a wait met, its one skip, a refusal's words.
const std = @import("std");
const api = @import("engine_api");
const sched = @import("kv").sched;

/// The lane host's verdict for one not admitted; `before`/`after`: its counts; `said`: this pass's word arena.
pub fn held(v: sched.Verdict, before: sched.Counts, after: sched.Counts, said: std.mem.Allocator, words: *[]const u8) api.Rounds.Verdict {
    return switch (v) {
        .admit => .admit, // sched_host records the admission first
        // the planner's own counters say which hold it met: the KV pool's pages or the memory floor
        .wait => .{ .wait = if (after.pool_waits > before.pool_waits) .kv_pool else .memory_floor },
        .skip => .{ .skip = .prefill_concurrent }, // its one skip: a long prompt past the concurrent bound
        .refuse => |r| blk: {
            words.* = switch (r) {
                .too_large => "the request needs more KV pool pages than the pool has",
                .memory => |m| short(said, m),
            };
            break :blk .refuse;
        },
    };
}

/// A memory refusal's words: the priced need against usable above the hard floor, each in GiB with two decimals.
pub fn short(said: std.mem.Allocator, m: sched.Short) []const u8 {
    const gib = 1024.0 * 1024.0 * 1024.0;
    const floor: i64 = @intFromFloat(m.floor_gib * gib);
    const above = @max(0, m.usable - floor); // usable less the floor; never below 0 GiB
    const need = @as(f64, @floatFromInt(m.need)) / gib;
    const have = @as(f64, @floatFromInt(above)) / gib;
    return std.fmt.allocPrint(said, "the prompt's prefill needs {d:.2} GiB but {d:.2} GiB is usable above the {d:.2} GiB floor (TF_DSV41_FLOOR_HARD_GIB)", .{ need, have, m.floor_gib }) catch
        "the prompt's prefill cannot fit in this server's memory now (TF_DSV41_FLOOR_HARD_GIB)";
}
