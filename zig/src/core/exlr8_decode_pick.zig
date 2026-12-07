//! Which dense decode kernel a projection takes: main's narrow and project kernels unless the fast ones were compiled.
const std = @import("std");

/// Prepended to the dense library's source only when the fast decode kernels are wanted.
pub const define = "#define TF_EXLR8_FAST_DENSE 1\n";

/// The rows a narrow table (groups of 8 rows a threadgroup) serves: main's 1-4, or 1-6 with the fast kernels.
pub fn narrowRows(fast: bool) usize {
    return if (fast) 6 else 4;
}

pub const Kernel = enum { project, narrow, q2_1, tg2, tg2_q2 };

/// The kernel family `encodeProject` dispatches for `rows` of a table (`narrow`, `q2` as the table says).
pub fn dense(fast: bool, narrow: bool, q2: bool, rows: usize) Kernel {
    if (!narrow or rows > narrowRows(fast)) return .project;
    if (!fast) return .narrow;
    if (rows == 1) return .q2_1;
    return if (rows >= 4 and q2) .tg2_q2 else .tg2;
}

/// Whether a table for `rows` is narrow, and whether it takes 16-row groups (only the fast kernels read those).
pub fn table(fast: bool, rows: usize, count16: usize) struct { narrow: bool, q2: bool } {
    if (rows > narrowRows(fast)) return .{ .narrow = false, .q2 = false };
    return .{ .narrow = true, .q2 = fast and (rows == 2 or rows == 3 or (rows >= 4 and count16 >= 128)) };
}

/// GLM's direct FP8 GEMVs, peer-packing projections and fused UV attention: only with the fast decode kernels.
pub fn fastPaths(fast: bool) bool {
    return fast;
}

/// Threads a GLM add-and-RMS-norm row takes: main's 256 unless the fast library may widen an aligned wide row.
pub fn addRmsThreads(fast: bool, aligned: bool, width: usize, max_threads: usize) usize {
    return if (fast and aligned and width >= 4096 and max_threads >= 1024) 1024 else 256;
}

test "dense decode pick: the default keeps main's narrow kernel for 1-4 rows and its project kernels past them" {
    for (1..17) |rows| for ([_]usize{ 0, 127, 128, 4096 }) |count16| {
        const t = table(false, rows, count16);
        try std.testing.expectEqual(rows <= 4, t.narrow);
        try std.testing.expect(!t.q2);
        const want: Kernel = if (rows <= 4) .narrow else .project;
        try std.testing.expectEqual(want, dense(false, t.narrow, t.q2, rows));
        try std.testing.expectEqual(Kernel.project, dense(false, false, false, rows));
    };
    try std.testing.expect(!fastPaths(false));
    for ([_]bool{ false, true }) |aligned| for ([_]usize{ 1024, 4096, 6144 }) |width|
        try std.testing.expectEqual(@as(usize, 256), addRmsThreads(false, aligned, width, 1024));
}

test "dense decode pick: the opt-in selects the fast kernels for 1-6 rows" {
    try std.testing.expectEqual(Kernel.q2_1, dense(true, true, false, 1));
    for ([_]usize{ 2, 3 }) |rows| try std.testing.expectEqual(Kernel.tg2, dense(true, true, table(true, rows, 0).q2, rows));
    for ([_]usize{ 4, 5, 6 }) |rows| {
        try std.testing.expectEqual(Kernel.tg2, dense(true, true, table(true, rows, 127).q2, rows));
        try std.testing.expectEqual(Kernel.tg2_q2, dense(true, true, table(true, rows, 128).q2, rows));
    }
    try std.testing.expectEqual(Kernel.project, dense(true, table(true, 7, 128).narrow, false, 7));
    try std.testing.expect(fastPaths(true));
    try std.testing.expectEqual(@as(usize, 1024), addRmsThreads(true, true, 6144, 1024));
    try std.testing.expectEqual(@as(usize, 256), addRmsThreads(true, false, 6144, 1024));
}
