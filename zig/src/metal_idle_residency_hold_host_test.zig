//! Metal idle residency hold on the host: the controller, its Metal residency-set side, the switch and its refusals.
test {
    _ = @import("core/idle_residency_hold_test.zig");
    _ = @import("metal_idle_hold_adapter_test.zig");
    _ = @import("metal_idle_residency_hold_startup_test.zig");
}
