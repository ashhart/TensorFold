//! Taking a real entry's call emits every device-fixture body; no framework link or GPU execution.
const std = @import("std");
export fn qwen4NgramFixture(init: *std.process.Init) void {
    @import("qwen4_metal_device.zig").main(init.*) catch {};
}
