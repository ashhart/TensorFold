//! TF_QWEN_MLP_SEG: a decode window's dense MLP gate and up projections share one segmented launch off GB10.
const std = @import("std");
const A = @import("cuda").qlinear.Affine4Kernels;

var flag: ?bool = null;

pub fn on() bool {
    if (flag == null) {
        const env = @import("sys").environment;
        flag = env.value(bool, "TF_QWEN_MLP_SEG", @import("profile").lookup("TF_QWEN_MLP_SEG"), false) catch false;
    }
    return flag.?;
}

/// Whether gate and up of `rows` decode rows share a launch: always with `pdl`, else the split form's 16 rows when set.
pub fn takes(set: bool, pdl: bool, split: bool, rows: usize) bool {
    return pdl or (set and split and rows <= A.max_rows);
}

test "Qwen MLP one launch: the split form's windows of 16 rows or fewer, only when set" {
    try std.testing.expect(takes(false, true, false, 64));
    for ([_]usize{ 1, 2, 16 }) |rows| {
        try std.testing.expect(takes(true, false, true, rows));
        try std.testing.expect(!takes(false, false, true, rows));
        try std.testing.expect(!takes(true, false, false, rows));
    }
    for ([_]usize{ 17, 32, 64 }) |rows| try std.testing.expect(!takes(true, false, true, rows));
}
