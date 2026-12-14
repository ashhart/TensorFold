//! Test build-time source generation in one module, separate from the runtime family's module imports.
test {
    _ = @import("src/families/qwen4/metal_source_inventory.zig");
}
