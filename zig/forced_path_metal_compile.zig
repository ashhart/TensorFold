//! Compile actual standalone Metal entry points without a framework link or device.
const std = @import("std");
export fn forcedInkling(init: *std.process.Init) void {
    _ = @import("inkling2_forced_path_device.zig").main(init.*) catch return;
}
export fn forcedQwen(init: *std.process.Init) void {
    _ = @import("qwen35_forced_path_device.zig").main(init.*) catch return;
}
