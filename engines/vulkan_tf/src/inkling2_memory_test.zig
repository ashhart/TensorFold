//! Focused memory and prompt checks use CPU storage and fake Vulkan dispatch only.
test {
    _ = @import("memory_status.zig");
    _ = @import("memory_budget_test.zig");
    _ = @import("inkling2_effort.zig");
    _ = @import("inkling2_kv_growth_test.zig");
    _ = @import("inkling2_alloc_test.zig");
    _ = @import("pack_cache_placement_test.zig");
    _ = @import("inkling2_request_test.zig");
    _ = @import("think_budget.zig");
}
