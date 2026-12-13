//! Registration fails before a Qwen lane or model is opened.
const std = @import("std");
const e = @import("sys").environment;

test "NVFP4 prefill: registered flag is present before model open" {
    const name = "TF_QWEN35_CUDA_NVFP4_PREFILL_V2";
    var found = false;
    for (e.rules) |rule| if (std.mem.eql(u8, name, rule.name)) {
        found = true;
    };
    try std.testing.expect(found);
}

test "NVFP4 prefill: strict flag defaults off" {
    const name = "TF_QWEN35_CUDA_NVFP4_PREFILL_V2";
    try std.testing.expectEqual(false, try e.value(bool, name, null, false));
    try std.testing.expectEqual(false, try e.value(bool, name, "0", false));
    try std.testing.expectEqual(true, try e.value(bool, name, "1", false));
    for ([_][]const u8{ "2", "true", "on", "01", "-1", "", " 1", "1 " }) |raw| try std.testing.expectError(error.InvalidEnvironment, e.parse(name, raw));
}
