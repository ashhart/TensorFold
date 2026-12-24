//! The split-K walk over 2 to 16 unrouted rows: each trellis tile decoded once, each row the one-row walk's bytes.
const std = @import("std");
const mtl = @import("metal");

/// Rows one lane keeps a launch: 2, 3-4, and 5-16 rows in groups of eight (`tf_exl3_matmul_rows_walk{rp}`).
pub const tiles = [_]u32{ 2, 4, 8 };
/// The most rows a walk launch takes; longer launches keep the kernels they had.
pub const max_rows: u32 = 16;

pub const Pipes = [tiles.len]mtl.Pipeline;

/// All three kernels at 64 threads or more, or none: a partial set would split the rows between two arithmetics.
pub fn load(device: mtl.Device, lib: mtl.Library) ?Pipes {
    var pipes: Pipes = undefined;
    for (&pipes, tiles, 0..) |*p, rp, made| {
        var buf: [32]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "tf_exl3_matmul_rows_walk{d}", .{rp}) catch unreachable;
        p.* = mtl.Pipeline.init(device, lib, name, false) catch {
            deinit(pipes[0..made]);
            return null;
        };
        if (p.simdWidth() != 32 or p.maxThreads() < 64) {
            deinit(pipes[0 .. made + 1]);
            return null;
        }
    }
    return pipes;
}

pub fn deinit(pipes: []const mtl.Pipeline) void {
    for (pipes) |p| p.deinit();
}

/// The index in `tiles` of the kernel that takes `count` rows.
pub fn tile(count: usize) usize {
    return if (count <= 2) 0 else if (count <= 4) 1 else 2;
}

/// The kernel for `count` rows at `split_k` slices of an N-column matrix, or null where the launch keeps its path.
pub fn pipeline(pipes: ?Pipes, split_k: u32, n: usize, count: usize) ?mtl.Pipeline {
    const set = pipes orelse return null;
    if (count < 2 or count > max_rows or split_k <= 1 or split_k > 32 or n % 16 != 0) return null;
    const p = set[tile(count)];
    return if (@as(usize, split_k) * 32 <= p.maxThreads()) p else null;
}

/// Threadgroups of a launch: one a 16-column tile and a tile of rows.
pub fn groups(n: usize, count: usize) mtl.Size {
    const rp = tiles[tile(count)];
    return .{ .width = n / 16, .height = (count + rp - 1) / rp };
}

test "walk rows take the least tile of 2, 4 or 8 rows and eight-row groups past it" {
    const want = [_]usize{ 0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 };
    for (want, 2..) |w, count| try std.testing.expectEqual(w, tile(count));
    try std.testing.expectEqual(@as(usize, 1), groups(512, 2).height);
    try std.testing.expectEqual(@as(usize, 1), groups(512, 3).height);
    try std.testing.expectEqual(@as(usize, 1), groups(512, 8).height);
    try std.testing.expectEqual(@as(usize, 2), groups(512, 9).height);
    try std.testing.expectEqual(@as(usize, 2), groups(512, 16).height);
    try std.testing.expectEqual(@as(usize, 32), groups(512, 16).width);
}
