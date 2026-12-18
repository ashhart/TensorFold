//! Execute the planner and readiness corpus within one module, separately from the engine-owner import contract.
test {
    _ = @import("families/inkling2/metal/prefill_rows.zig");
    _ = @import("families/inkling2/metal/prefill_ready.zig");
}
