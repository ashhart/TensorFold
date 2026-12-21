//! Focused host tests for the RAIDFLASH port (no model/GPU): packer via real server + HTTP; skips root.zig test.
test {
    _ = @import("raidflash_engine_test.zig");
    _ = @import("raidflash_http_test.zig");
    _ = @import("inject_queue.zig");
    _ = @import("raidflash.zig");
    _ = @import("raidflash_lanes_test.zig");
    _ = @import("raidflash_reason.zig");
}
