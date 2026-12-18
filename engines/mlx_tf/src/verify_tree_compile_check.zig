//! Instantiate the actual Model.verifyTree caller and staging path for macOS without framework linking.
const model = @import("model.zig");

export fn checkVerifyTreeMacos(m: *model.Model, tokens: [*]const u32, parents: [*]const i32, rows: usize) void {
    _ = m.verifyTree(tokens[0..rows], parents[0..rows], true) catch return;
    _ = m.verifyTree(tokens[0..rows], parents[0..rows], false) catch return;
}
