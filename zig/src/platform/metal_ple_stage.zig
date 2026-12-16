//! TF_METAL_ASYNC_PLE_STAGE's startup gate at the Metal boundary: unset or 0 serves as before, 1 is refused.
const std = @import("std");

pub const name = "TF_METAL_ASYNC_PLE_STAGE";
pub const unwired = "TF_METAL_ASYNC_PLE_STAGE=1: async PLE row staging is not yet wired into Metal serving, " ++
    "so this build refuses it; unset it or set 0";
pub const malformed = "TF_METAL_ASYNC_PLE_STAGE: expected 0 or 1";

/// The Metal boundary's verdict before any checkpoint or device work: null keeps the synchronous PLE path.
pub fn refusal(raw: ?[]const u8) ?[]const u8 {
    const text = raw orelse return null;
    if (std.mem.eql(u8, text, "0")) return null;
    return if (std.mem.eql(u8, text, "1")) unwired else malformed;
}
