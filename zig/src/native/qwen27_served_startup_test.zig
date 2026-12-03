const std = @import("std");
const lb = @import("qwen27_lanes.zig");

test "qwen27 startup: the adaptive block hooks are analyzed" {
    _ = &lb.Metal.init;
    _ = &lb.Metal.backend;
    _ = &lb.Metal.lone;
}

test "qwen27 startup: the SenseNova wrapper survives to the backend choice on one Mac" {
    // #1434 regression: a clear between the wrapper's birth and the choice bypassed the drafter; the pin is the order
    const src = @embedFile("qwen27_served.zig");
    const born = std.mem.indexOf(u8, src, "sensenova_mtp_drafter.zig") orelse @panic("the SenseNova wrapper is gone from startup");
    const chosen = std.mem.indexOf(u8, src, "if (h.wrap) |*w| w.backend()") orelse @panic("the backend choice no longer consults the wrapper");
    try std.testing.expect(born < chosen);
    try std.testing.expect(std.mem.indexOf(u8, src[born..chosen], "h.wrap = null") == null);
}

test {
    _ = @import("qwen27_startup_line.zig");
}
