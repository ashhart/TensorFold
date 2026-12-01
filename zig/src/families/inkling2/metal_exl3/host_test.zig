//! Host-only Inkling 2 Mini EXL3 Metal launch plans and scalar arithmetic references.

test {
    _ = @import("attention_test.zig");
    _ = @import("dense_units.zig");
    _ = @import("fp8_matmul.zig");
    _ = @import("fp8_prefill.zig");
    _ = @import("router_prefill.zig");
    _ = @import("dflash2_q8.zig");
    _ = @import("dflash2_q8_test.zig");
    _ = @import("experts_test.zig");
    _ = @import("profile.zig");
    _ = @import("dspark_weights.zig");
    _ = @import("dspark_state.zig");
    _ = @import("dspark.zig");
    _ = @import("backend.zig");
    _ = @import("small_fuse.zig");
    _ = @import("upstream_v137_test.zig");
    _ = @import("vision.zig");
    _ = @import("model_weights.zig");
}
