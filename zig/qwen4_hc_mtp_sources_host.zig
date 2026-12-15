//! Fused HC/MTP Metal sources: host contract and inventory registration without a device or shader compiler.
test {
    _ = @import("src/families/qwen4/metal_hc_mtp_sources_test.zig");
    _ = @import("src/families/qwen4/metal_source_inventory.zig");
}
