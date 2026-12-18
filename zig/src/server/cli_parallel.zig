//! Parsing for --parallel, shared by argument validation and engine requests.
const std = @import("std");
const typed = @import("core").parallel;

/// ``--parallel``: auto, unlimited or 0 pre-size `typed.presize` for the engine's memory fit; a number is exact.
pub fn parallel(text: []const u8) ?u32 {
    return (typed.parse(text) orelse return null).lanes();
}

/// ``--parallel`` named a number (an engine that fits fewer refuses), not auto (it serves what fits).
pub fn parallelFixed(text: []const u8) bool {
    return (typed.parse(text) orelse return false).isFixed();
}

test {
    _ = @import("cli_parallel_test.zig");
}
