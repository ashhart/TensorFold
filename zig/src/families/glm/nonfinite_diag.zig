//! TF_GLM_AM_NONFINITE_DIAG, a timing tool for #5633 (not a fix): which GLM Metal matmul sources drop the exact define.
const std = @import("std");

/// Unset keeps TF_AM_EXACT_NONFINITE everywhere, as today; `mm` drops it from the column groups, `all` everywhere.
pub const Diag = enum { off, mm, all };

/// TF_GLM_AM_NONFINITE_DIAG (`mm` or `all`); the startup check refuses any other text by name.
pub fn read() Diag {
    const word = @import("sys").environment.read(u64, "TF_GLM_AM_NONFINITE_DIAG", 2) catch 2;
    return switch (word) {
        0 => .mm,
        1 => .all,
        else => .off,
    };
}

/// Each source's `exact_nonfinite`: mm_groups.zig's column groups, kernels.zig's m32 source and its m3-fast one.
pub const Exact = struct { mm_groups: bool, m32: bool, m3_fast: bool };

pub fn exact(d: Diag) Exact {
    return .{ .mm_groups = d == .off, .m32 = d != .all, .m3_fast = d != .all };
}

test "GLM nonfinite diag: unset keeps every source's exact define as today; mm drops the column groups', all every one" {
    try std.testing.expectEqual(Exact{ .mm_groups = true, .m32 = true, .m3_fast = true }, exact(.off));
    try std.testing.expectEqual(Exact{ .mm_groups = false, .m32 = true, .m3_fast = true }, exact(.mm));
    try std.testing.expectEqual(Exact{ .mm_groups = false, .m32 = false, .m3_fast = false }, exact(.all));
    try std.testing.expectEqual(Diag.off, read()); // unset in the test's environment
}
