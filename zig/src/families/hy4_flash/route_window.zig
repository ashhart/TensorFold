//! The rows one Metal routed block takes, with no Metal here, so host tests check the rule serve's frame meets.
const std = @import("std");

/// A decode or verify pass's core-select window; a prompt chunk past it takes the row-wise selects, on every GPU.
pub const max_rows = 16;
/// A prompt chunk's rows at most: serve_metal's and the tensor QKV's prompt_rows.
pub const prompt_rows = 1024;

/// Whether a routed scratch of `rows` serves: the row-wise selects and the per-pair portable experts take any chunk.
pub fn fits(rows: u32) bool {
    return rows != 0 and rows <= prompt_rows;
}

test "Hy4 routed rows: serve's widest prompt frame fits on a GPU without tensor units, and no frame past a chunk does" {
    const serve = @embedFile("serve_metal.zig");
    const decl = "pub const prompt_rows: u32 = ";
    const at = (std.mem.indexOf(u8, serve, decl) orelse return error.TestUnexpectedResult) + decl.len;
    const frame = try std.fmt.parseInt(u32, serve[at..std.mem.indexOfScalarPos(u8, serve, at, ';').?], 10);
    try std.testing.expect(std.mem.indexOf(u8, serve, "target.Frame.init(gpa, device, &out.model, out.chunk,") != null);
    try std.testing.expect(fits(frame) and fits(max_rows) and fits(1));
    try std.testing.expect(!fits(0) and !fits(prompt_rows + 1));
}
