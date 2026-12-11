//! NVFP4 round trip on Metal (kernels/metal/core/nvfp4_round.metal): bf16 rows in place, as core/nvfp4_round.zig.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");

pub const Ref = @import("block_rows.zig").Ref;

/// The library's text: `ctl` plants a contract control (0: none).
pub fn source(a: std.mem.Allocator, ctl: u8) ![]u8 {
    return std.fmt.allocPrint(a, "#define TF_CTL {d}\n{s}", .{ ctl, ks.core_nvfp4_round });
}

/// Refuses what the kernel cannot take: whole groups of 16, at least one, a u32 count of groups.
pub fn check(values: usize) !void {
    if (values == 0 or values % 16 != 0 or values / 16 > std.math.maxInt(u32)) return error.Nvfp4Width;
}

pub const Pipe = struct {
    pipe: mtl.Pipeline,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, ctl: u8) !Pipe {
        const text = try source(a, ctl);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();
        return .{ .pipe = try mtl.Pipeline.init(device, lib, "tf_nvfp4_round", false) };
    }

    pub fn deinit(p: Pipe) void {
        p.pipe.deinit();
    }

    /// `values` bf16 at x (groups of 16 in a row) rounded to NVFP4 in place.
    pub fn rows(p: Pipe, e: mtl.ComputeEncoder, x: Ref, values: usize) !void {
        try check(values);
        const groups: u32 = @intCast(values / 16);
        e.setPipeline(p.pipe);
        e.setBuffer(x.buf, x.off, 0);
        e.setValue(groups, 1);
        e.dispatchThreads(mtl.Size.of(groups, 1, 1), mtl.Size.of(64, 1, 1));
    }
};

test "nvfp4 round on Metal: whole groups of 16 only" {
    try check(512);
    try check(16);
    try std.testing.expectError(error.Nvfp4Width, check(0));
    try std.testing.expectError(error.Nvfp4Width, check(24));
}
