//! Opt-in Volta (sm_70) FP16 Tensor Core (mma.m8n8k4) fatbin selector behind TF_CUDA_VOLTA_FP16=1.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const environment = @import("sys").environment;

/// Whether TF_CUDA_VOLTA_FP16=1 is set in the environment (default false).
pub fn requested() !bool {
    return environment.read(bool, "TF_CUDA_VOLTA_FP16", false);
}

/// Pure capability + opt-in decision for selection owners and host tests (true only on sm_70 when requested).
pub fn enabledFor(capability_major: u32, capability_minor: u32, requested_flag: bool) bool {
    return capability_major == 7 and capability_minor == 0 and requested_flag;
}

/// True only on sm_70 when TF_CUDA_VOLTA_FP16=1 is set; always false on sm_80+ or when unset/0.
pub fn activeFor(capability_major: u32, capability_minor: u32) !bool {
    if (capability_major != 7 or capability_minor != 0) return false;
    return enabledFor(capability_major, capability_minor, try requested());
}

/// Query the current CUDA context capability and return whether Volta FP16 Tensor Core fatbins apply.
pub fn active(d: *const Driver) !bool {
    var dev: abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
    var major: c_int = 0;
    var minor: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev), "cuDeviceGetAttribute");
    try d.check(d.api.cuDeviceGetAttribute(&minor, .compute_capability_minor, dev), "cuDeviceGetAttribute");
    if (major < 0 or minor < 0) return false;
    return activeFor(@intCast(major), @intCast(minor));
}

/// Choose `vtc` over `base` when `use_vtc` is true and the Volta Tensor Core fatbin is present in this build.
pub fn pick(base: []const u8, vtc: []const u8, use_vtc: bool) []const u8 {
    return if (use_vtc and vtc.len > 0) vtc else base;
}

test "Volta FP16 Tensor Core selection is opt-in on sm_70 only and falls back when image is empty" {
    try std.testing.expect(!try activeFor(8, 0));
    try std.testing.expect(!try activeFor(9, 0));
    try std.testing.expect(!try activeFor(12, 0));
    try std.testing.expect(!try activeFor(7, 5));
    try std.testing.expectEqualStrings("base", pick("base", "vtc", false));
    try std.testing.expectEqualStrings("vtc", pick("base", "vtc", true));
    try std.testing.expectEqualStrings("base", pick("base", "", true));
}
