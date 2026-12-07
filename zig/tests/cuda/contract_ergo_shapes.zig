//! Decode, draft-sized, prompt-tile and tail row counts shared by the Ergo operator checks.
const c = @import("core").contract.spec;
pub fn widths(comptime n: usize, comptime k: usize) []const c.Shape {
    const S = struct {
        const rows = [_]usize{ 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129 };
        const shapes = blk: {
            var all: [rows.len]c.Shape = undefined;
            for (rows, &all) |r, *s| s.* = .{ .rows = r, .n = n, .k = k };
            break :blk all;
        };
    };
    return &S.shapes;
}
