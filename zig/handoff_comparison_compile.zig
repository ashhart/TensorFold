//! Compile the real comparison executable without running device code.
const std = @import("std");
export fn handoffComparisonCompile(init: *std.process.Init) u8 {
    @import("tests/qwen27/import.zig").main(init.*) catch return 1;
    return 0;
}
