//! TF_CUDA_HOST_KV_PAGING (off by default): online VRAM-to-host KV paging, refused by name until a family pages.
const std = @import("std");

pub const refused = "TF_CUDA_HOST_KV_PAGING=1: no CUDA family streams KV pages from host memory yet; serve without it";

/// The refusal when the switch is 1; unset or 0 serves as without it (startup already refused any other text).
pub fn refusal() !?[]const u8 {
    return refusalFor(try @import("sys").environment.read(bool, "TF_CUDA_HOST_KV_PAGING", false));
}

/// What `on` refuses: a family that pages would admit host-backed pages here (zig/src/kv_paging).
pub fn refusalFor(on: bool) ?[]const u8 {
    return if (on) refused else null;
}

test "the host KV paging switch is off by default and refused by name when on" {
    try std.testing.expect(refusalFor(false) == null);
    try std.testing.expectEqualStrings(refused, refusalFor(true).?);
}
