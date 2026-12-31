//! The token ring's worst opening burst, its handles pushed from the host: every queued step is still readable.
const std = @import("std");
const mtl = @import("metal");
const gpu_ring = @import("qwen27_gpu_ring.zig");
const max_streams = @import("qwen27_lanes.zig").max_streams;
const t = std.testing;

test "qwen27 ring: every stream's queued step is readable after the most streams open before a round" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    var ring = try gpu_ring.State.init(device, 1);
    defer ring.deinit();
    const vocab = 3 * max_streams;
    var queued: [max_streams]u64 = undefined;
    for (&queued, 0..) |*h, i| {
        const token: u32 = @intCast(3 * i);
        _ = ring.pushHost(token); // the first token's draw
        _ = ring.pushHost(token + 1); // the token forced in its place
        h.* = ring.pushHost(token + 2); // the step queued behind it
    }
    for (queued, 0..) |h, i| try t.expectEqual(@as(u32, @intCast(3 * i + 2)), try ring.readHandle(h, vocab));
}
