//! Optional shared-weight row tiles; the legacy pipeline set stays untouched while disabled.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const name = "tf_exl3_matmul_rows4x8";

pub fn enabled(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    const text = raw orelse return false;
    if (std.mem.eql(u8, text, "0")) return false;
    if (std.mem.eql(u8, text, "1")) return true;
    return error.InvalidEnvironment;
}

pub fn fromEnvironment() !bool {
    return enabled(@import("sys").environment.rawText("TF_EXL3_METAL_SMALL_M"));
}

pub fn load(device: mtl.Device) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, sources.core_exl3_small_m, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const pipe = try mtl.Pipeline.init(device, lib, name, false);
    errdefer pipe.deinit();
    if (pipe.simdWidth() != 32 or pipe.maxThreads() < 32) return error.UnsupportedExl3SmallM;
    return pipe;
}

test "EXL3 small-M option is strict and disabled unless explicitly enabled" {
    try std.testing.expect(!try enabled(null));
    try std.testing.expect(!try enabled("0"));
    try std.testing.expect(try enabled("1"));
    for ([_][]const u8{ "", " ", "\t", "true", "2", " 1", "1 " }) |text|
        try std.testing.expectError(error.InvalidEnvironment, enabled(text));
}
