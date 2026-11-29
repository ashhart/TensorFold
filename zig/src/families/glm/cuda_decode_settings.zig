//! The exact decode paths' strict, default-on switches, read before ranks agree and graphs capture.
const std = @import("std");
pub fn gatherPost(get: *const fn ([:0]const u8) ?[]const u8, problem: *[]const u8) !bool {
    const v = get("TF_GLM_GATHER_POST") orelse return true;
    if (std.mem.eql(u8, v, "0")) return false;
    if (std.mem.eql(u8, v, "1")) return true;
    problem.* = "TF_GLM_GATHER_POST: 0 or 1";
    return error.BadSetting;
}
