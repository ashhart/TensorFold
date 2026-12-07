//! Which dense prompt kernel a window takes: main's BF16-staged kernel unless the half/BF16-MMA kernels were compiled.
const std = @import("std");

/// The optional prompt kernels a library holds; they exist only when `compiled` was true for it.
pub const Have = struct { fast32: bool = false, fast64: bool = false, bf16_32: bool = false };
pub const Kernel = enum { main, fast32, fast64, bf16_32 };

/// The fast kernels are compiled only on an explicit opt-in, and only for devices without tensor units.
pub fn compiled(opt_in: bool, tensor_units: bool) bool {
    return opt_in and !tensor_units;
}

/// The kernels a library compiled with `compiled(opt_in, tensor_units)` holds.
pub fn have(opt_in: bool, tensor_units: bool) Have {
    const on = compiled(opt_in, tensor_units);
    return .{ .fast32 = on, .fast64 = on, .bf16_32 = on };
}

/// The kernel `encodeDenseFast` dispatches for `rows`; `router` is `encodeDenseBf16Fast`.
pub fn dense(h: Have, rows: usize, router: bool) Kernel {
    if (router and rows >= 64 and h.bf16_32) return .bf16_32;
    if (rows >= 64 and h.fast64) return .fast64;
    if (h.fast32) return .fast32;
    return .main;
}

test "dense prompt pick: unset and 0 keep main's kernel at every window size on both device classes" {
    const sizes = [_]usize{ 1, 31, 32, 33, 63, 64, 65, 128, 512 };
    for ([_]bool{ false, true }) |units| for (sizes) |rows| for ([_]bool{ false, true }) |router| {
        try std.testing.expectEqual(Kernel.main, dense(have(false, units), rows, router));
        try std.testing.expectEqual(Kernel.main, dense(.{}, rows, router));
    };
}

test "dense prompt pick: the opt-in selects the half kernels only without tensor units" {
    for ([_]usize{ 31, 32, 33, 63, 64, 65, 128 }) |rows| for ([_]bool{ false, true }) |router| {
        try std.testing.expectEqual(Kernel.main, dense(have(true, true), rows, router));
        const want: Kernel = if (rows < 64) .fast32 else if (router) .bf16_32 else .fast64;
        try std.testing.expectEqual(want, dense(have(true, false), rows, router));
    };
    try std.testing.expect(!compiled(false, false) and !compiled(false, true));
    try std.testing.expect(!compiled(true, true) and compiled(true, false));
}
