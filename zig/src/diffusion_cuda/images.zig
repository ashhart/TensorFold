//! Embedded diffusion CUDA fatbins forwarded from the build module without editing cuda/kernels.zig.
const cuda = @import("cuda");

fn Blob(comptime import_name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(import_name).*;
    };
}

pub const available = cuda.kernels.available;

pub const qwen_image: []const u8 = if (available) &Blob("fatbin_qwen_image").bytes else &.{};
pub const qwen_image_vae: []const u8 = if (available) &Blob("fatbin_qwen_image_vae").bytes else &.{};
pub const qwen_image_nvfp4: []const u8 = if (available) &Blob("fatbin_qwen_image_nvfp4").bytes else &.{};
pub const ideogram46: []const u8 = if (available) &Blob("fatbin_ideogram46").bytes else &.{};
pub const ideogram46_vae: []const u8 = if (available) &Blob("fatbin_ideogram46_vae").bytes else &.{};
pub const ideogram46_nvfp4: []const u8 = if (available) &Blob("fatbin_ideogram46_nvfp4").bytes else &.{};
pub const ltx2_dit: []const u8 = if (available) &Blob("fatbin_ltx2_dit").bytes else &.{};
pub const ltx2_vae: []const u8 = if (available) &Blob("fatbin_ltx2_vae").bytes else &.{};
pub const ltx2_audio: []const u8 = if (available) &Blob("fatbin_ltx2_audio").bytes else &.{};

/// Return true when declared target_sms (if any) include at least one sm_120+ profile.
pub fn hasDeclaredBlackwellTarget(sms: []const u32, built_sm: ?u32) bool {
    if (built_sm) |sm| return sm >= 120;
    if (sms.len == 0) return true;
    for (sms) |sm| if (sm >= 120) return true;
    return false;
}

/// Gate Blackwell-only NVFP4/MXFP8 startup on both device capability and embedded fatbin targets.
pub const BlackwellError = error{ BuiltWithoutKernels, BlackwellRequired } || cuda.Error;

/// Query compute capability (10 * major + minor) for an already-resolved CUdevice handle.
pub fn deviceCapability(d: *const cuda.Driver, dev: cuda.abi.Device) cuda.Error!u32 {
    var major: c_int = 0;
    var minor: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev), "cuDeviceGetAttribute");
    try d.check(d.api.cuDeviceGetAttribute(&minor, .compute_capability_minor, dev), "cuDeviceGetAttribute");
    return @intCast(10 * major + minor);
}

pub fn requireBlackwell(d: *const cuda.Driver, dev: cuda.abi.Device) BlackwellError!void {
    if (!available) return error.BuiltWithoutKernels;
    const cap = try deviceCapability(d, dev);
    if (cap < 120) return error.BlackwellRequired;
    if (!hasDeclaredBlackwellTarget(cuda.kernels.target_sms, cuda.kernels.built_sm)) return error.BlackwellRequired;
}
