//! The small-row qualification's production loader and byte oracle, without Metal execution.
test {
    _ = @import("src/families/qwen4/metal_tfq6_pipelines.zig");
    _ = @import("src/families/qwen4/metal_tfq6_qualification.zig");
    _ = @import("weight_only_metal_off_host.zig");
}
