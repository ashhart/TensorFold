//! Recording storage runs the actual native host with Metal admission arithmetic.
pub const metal_prefill_widths = true;
test {
    _ = @import("src/families/qwen4/metal_plan_test.zig");
    _ = @import("src/families/qwen4/ple_ssd_test.zig");
}
