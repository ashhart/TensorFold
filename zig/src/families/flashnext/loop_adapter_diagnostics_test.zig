//! Malformed LoopCD sidecar fields retain their key in the startup error.
const std = @import("std");
const la = @import("loop_adapter.zig");

test "LoopCD sidecar diagnostics name the malformed key, including f32 overflow" {
    const Case = struct { text: []const u8, err: anyerror };
    for ([_]Case{
        .{ .text = "{\"loop_cd_omega\":\"bad\"}", .err = error.BadLoopCdOmega },
        .{ .text = "{\"loop_cd_omega\":1e100}", .err = error.BadLoopCdOmega },
        .{ .text = "{\"loop_cd_ref\":\"last\"}", .err = error.BadLoopCdRef },
        .{ .text = "{\"loop_cd_ref\":1}", .err = error.BadLoopCdRef },
        .{ .text = "{\"loop_cd_rms_match\":1}", .err = error.BadLoopCdRmsMatch },
        .{ .text = "{\"loop_config\":{\"loop_cd_thinking\":\"yes\"}}", .err = error.BadLoopCdThinking },
    }) |c| {
        const doc = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, c.text, .{});
        defer doc.deinit();
        try std.testing.expectError(c.err, la.parseConfig(doc.value));
    }
}
