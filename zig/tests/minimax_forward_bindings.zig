//! Compiles minimax_m3's shared forward schedule over a backend's real binding.
const family = @import("family");

fn check(bd: *const family.forward.Bind) !void {
    return family.schedule.run(bd);
}

comptime {
    _ = &check;
}
