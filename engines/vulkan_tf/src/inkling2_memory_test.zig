//! Inkling 2's device-memory checks in one host step: the driver's free bytes, the load count, the OOM reply,
//! KV growth and warm-cache placement.
test {
    _ = @import("memory_status.zig");
    _ = @import("memory_budget_test.zig");
    _ = @import("vram.zig");
    _ = @import("inkling2_alloc_test.zig");
    _ = @import("kv_grow.zig");
    _ = @import("pack_cache_placement_test.zig");
}
