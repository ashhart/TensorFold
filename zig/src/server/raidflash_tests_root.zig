//! Focused host tests for the RAIDFLASH port (no model, no GPU): the occupancy packer
//! through the real server module plus the HTTP envelope. Kept apart from root.zig so an
//! unrelated upstream test that Zig 0.17 cannot compile on aarch64 (speech_encode opus
//! variadic) does not block this port's suite.
test {
    _ = @import("raidflash_engine_test.zig");
    _ = @import("raidflash_http_test.zig");
    _ = @import("inject_queue.zig");
    _ = @import("raidflash.zig");
}
