//! Pull-host integration tests and same-revision repair coverage.
test {
    _ = @import("pull_tree.zig");
    _ = @import("pull_parts.zig");
    _ = @import("pull_runs.zig");
    _ = @import("hub.zig");
    _ = @import("pull_test.zig");
    _ = @import("pull_repair_test.zig");
    _ = @import("pull_cache_dir_test.zig");
    _ = @import("pull_path_security_test.zig");
    _ = @import("pull_credential_containment_test.zig");
    _ = @import("sys").credential;
}
