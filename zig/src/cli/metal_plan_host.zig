//! Shader-free tests use the existing recording engine with Metal admission.
pub const metal_prefill_widths = true;
test {
    _ = @import("plan.zig");
}
