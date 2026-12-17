//! Host-only autotune governor and presentation tests, also compilable for other targets.

test {
    _ = @import("governor_test.zig");
    _ = @import("idle_scheduler_test.zig");
    _ = @import("tune_plan_test.zig");
}
