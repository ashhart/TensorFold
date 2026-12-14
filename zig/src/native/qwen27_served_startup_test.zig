const std = @import("std");
const lb = @import("qwen27_lanes.zig");

test "qwen27 startup: the adaptive block hooks are analyzed" {
    _ = &lb.Metal.init;
    _ = &lb.Metal.backend;
    _ = &lb.Metal.lone;
}

test "qwen27 startup: the SenseNova wrapper survives to the backend choice on one Mac" {
    // #1434: the clear after the measure bypassed an available SenseNova drafter; a host build needs weights and a GPU
    const src = @embedFile("qwen27_served.zig");
    const guard = std.mem.indexOf(u8, src, "if (h.sn_mtp) |m| {") orelse @panic("the wrapper's source guard is gone");
    const born = std.mem.indexOf(u8, src, "sensenova_mtp_drafter.zig") orelse @panic("the SenseNova wrapper is gone from startup");
    const facts = std.mem.indexOf(u8, src, "if (h.wrap) |*w| w.facts(h.back.facts())") orelse @panic("the lane facts no longer come from the wrapper");
    const chosen = std.mem.indexOf(u8, src, "if (h.wrap) |*w| w.backend()") orelse @panic("the backend choice no longer consults the wrapper");
    try std.testing.expect(guard < born and born - guard < 300); // the wrapper is born in the SenseNova branch, not as dead code elsewhere
    try std.testing.expect(born < facts and facts < chosen); // birth, then the facts, then the backend: the choice order the drafter needs
    try std.testing.expect(std.mem.indexOf(u8, src[born..chosen], "h.wrap = null") == null); // no clear between birth and choice: that clear was the bug
}

test {
    _ = @import("qwen27_startup_line.zig");
}
