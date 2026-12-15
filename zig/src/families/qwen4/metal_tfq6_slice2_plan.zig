//! Slice 2 is deliberately unqualified and opt-in until exact M5 device comparisons pass.
const std = @import("std");
pub const default_on = false;
pub const max_rows = 16;
pub const max_layers = 64;
pub const tiles_bytes = 256 * 16;
pub const slots_bytes = max_rows * 8 * 4;
pub const counts_bytes = max_layers * 4;
pub const indirect_bytes = max_layers * 256;
pub const work_bytes = @import("metal_tfq6_plan.zig").blockBytes(max_rows, 2048, 512);
pub const scratch_bytes = tiles_bytes + slots_bytes + counts_bytes + indirect_bytes + work_bytes[0] + work_bytes[1] + work_bytes[2];

pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN4_GODMODE_S2", default_on);
}

pub fn admit(on: bool, blocks: bool, tensor_units: bool, hidden: usize, inter: usize) !usize {
    if (!on) return 0;
    if (blocks or !tensor_units or hidden != 2048 or inter != 512) return error.Qwen4Slice2Unsupported;
    return scratch_bytes;
}

pub fn serves(rows: usize) bool {
    return rows >= 2 and rows <= max_rows;
}

pub fn scaleOffset(rows: usize) usize {
    return std.mem.alignForward(usize, rows * 9 * 1024, 256);
}

test "Qwen4 TFP6 load: Slice 2: admission is opt-in, exact geometry and charged before allocation" {
    const t = std.testing;
    try t.expect(!default_on);
    for ([_]bool{ false, true }) |chip| {
        try t.expectEqual(@as(usize, 0), try admit(false, true, chip, 128, 128));
    }
    try t.expectError(error.Qwen4Slice2Unsupported, admit(true, false, false, 2048, 512));
    try t.expectError(error.Qwen4Slice2Unsupported, admit(true, true, true, 2048, 512));
    try t.expectError(error.Qwen4Slice2Unsupported, admit(true, false, true, 4096, 512));
    try t.expectError(error.Qwen4Slice2Unsupported, admit(true, false, true, 2048, 1024));
    try t.expectEqual(scratch_bytes, try admit(true, false, true, 2048, 512));
    for (1..129) |rows| {
        try t.expectEqual(rows >= 2 and rows <= 16, serves(rows));
        if (!serves(rows)) continue;
        const units = rows * 9;
        try t.expect(scaleOffset(rows) >= units * 512);
        try t.expect(scaleOffset(rows) + units * 4 * 4 <= work_bytes[0]);
        try t.expect(units * 2 * 16 * 4 <= work_bytes[1]);
        try t.expect(units * 2 * 16 * 512 * 4 <= work_bytes[2]);
        try t.expect(units * 4 * 2048 * 4 <= work_bytes[2]);
    }
}
