//! Valid parse cases for GLM Metal routed expert NAX wide dispatch setting.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_GLM_ROUTED_NAX_WIDE", .raw = "0", .n = 0 },
        .{ .name = "TF_GLM_ROUTED_NAX_WIDE", .raw = "1", .n = 1 },
    };
}
