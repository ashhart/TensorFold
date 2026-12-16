//! The paged KV schedule fuzzer and guard on the host: schedules, solo parity, planted faults, the switch.
test {
    _ = @import("core/kv_sched_guard_test.zig");
    _ = @import("kv_sched_fuzz_guard_startup_test.zig");
}
