test {
    _ = @import("roce_suite_policy.zig");
    _ = @import("roce_relay_ceiling_test.zig");
    _ = @import("config.zig");
    _ = @import("roce_relay_test.zig");
    _ = @import("roce_legacy_posts_test.zig");
    _ = @import("roce_multi_guard.zig");
    _ = @import("roce_multi_pairs.zig");
    _ = @import("roce_verbs_test.zig");
    _ = @import("roce_multi_wire_test.zig");
    _ = @import("roce_multi_route_test.zig");
    _ = @import("roce_multi_wait_test.zig");
    _ = @import("roce_multi_session.zig");
    _ = @import("roce_multi.zig");
    _ = @import("nccl.zig");
}
