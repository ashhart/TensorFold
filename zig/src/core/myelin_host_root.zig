//! Myelin's host checks from the core root, so myelin/ files that reach ../lane_projection.zig resolve.
test {
    _ = @import("myelin/host_test.zig");
    _ = @import("myelin/large_config_test.zig");
    _ = @import("myelin/observe_rows_test.zig");
    _ = @import("myelin/hive_store_test.zig");
}
