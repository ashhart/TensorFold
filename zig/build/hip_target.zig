//! All HIP compiler entry points use the same native width and primitive capabilities.
const std = @import("std");
const Caps = @import("../src/hip/caps.zig").Caps;

// Object export targets include bringup images; resource qualification still requires independent receipts.
pub const object_arches = @import("hip_audit_scope.zig").bringup;

pub fn waveFlag(wave: u8) error{UnsupportedWave}![]const u8 {
    return switch (wave) {
        32 => "-mno-wavefrontsize64",
        64 => "-mwavefrontsize64",
        else => error.UnsupportedWave,
    };
}

pub fn add(b: *std.Build, run: *std.Build.Step.Run, c: Caps) void {
    run.addArg(waveFlag(c.wave) catch @panic("unsupported HIP native wave"));
    run.addArg(b.fmt("-DTF_WAVE={d}", .{c.wave}));
    run.addArg(b.fmt("-DTF_DOT2_F16={d}", .{@intFromBool(c.dot2_f16)}));
    // Historical name: this selects storage aliases; native BF16 dot2 remains a separate device guard.
    run.addArg(b.fmt("-DTF_DOT2_BF16={d}", .{@intFromBool(c.act == .bf16)}));
    run.addArg(b.fmt("-DTF_SDOT4={d}", .{@intFromBool(c.sdot4)}));
    run.addArg(b.fmt("-DTF_SDOT8={d}", .{@intFromBool(c.sdot8)}));
    run.addArg(b.fmt("-DTF_MATRIX={d}", .{@intFromBool(c.matrix == .wmma11 or c.matrix == .wmma12)}));
    run.addArg(b.fmt("-DTF_DOT2_SIGNED_ZERO={d}", .{@intFromBool(c.dot2_signed_zero)}));
}

test "native width flags distinguish wave32, wave64 and invalid widths" {
    try std.testing.expectEqualStrings("-mno-wavefrontsize64", try waveFlag(32));
    try std.testing.expectEqualStrings("-mwavefrontsize64", try waveFlag(64));
    for ([_]u8{ 0, 16, 128 }) |wave| try std.testing.expectError(error.UnsupportedWave, waveFlag(wave));
}
