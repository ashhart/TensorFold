//! DeepSeek V4.1 M5+ lossless vectorized decode hcmix_part kernel.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fused = @import("fused.zig");

const HcArgs = extern struct { dim: u32, rows: u32, iters: u32, eps: f32, hc_eps: f32, alpha: f32 };

pub fn available(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

pub fn eligible(m: fused.Mix) bool {
    return m.h.dim > 0 and m.h.dim % 8 == 0 and m.x.off % 16 == 0 and m.w[0].off % 16 == 0;
}

pub const Pipelines = struct {
    hc_part: mtl.Pipeline,

    pub fn load(device: mtl.Device) !?Pipelines {
        if (!available(device)) return null;
        const lib = try mtl.Library.fromSource(device, sources.dsv41.decode_turbo, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return .{ .hc_part = try mtl.Pipeline.init(device, lib, "tf_dsv41_hcmix_part_turbo", false) };
    }

    pub fn deinit(p: *Pipelines) void {
        p.hc_part.deinit();
    }
};

pub fn hcPart(p: *const Pipelines, e: mtl.ComputeEncoder, m: fused.Mix, rows: u32) void {
    if (rows == 0) return;
    std.debug.assert(eligible(m));
    e.setPipeline(p.hc_part);
    e.setBuffer(m.x.buf, m.x.off, 0);
    e.setBuffer(m.w[0].buf, m.w[0].off, 1);
    e.setBuffer(m.part.buf, m.part.off, 2);
    e.setValue(HcArgs{ .dim = m.h.dim, .rows = rows, .iters = m.h.iters, .eps = m.h.eps, .hc_eps = m.h.hc_eps, .alpha = m.h.alpha }, 3);
    e.dispatchGroups(mtl.Size.of(7, 8, rows), mtl.Size.of(128, 1, 1));
}

test "decode_turbo eligible enforces 8-element width and 16-byte buffer alignment" {
    const z: fused.Ref = .{ .buf = undefined, .off = 0 };
    const mis: fused.Ref = .{ .buf = undefined, .off = 8 };
    const base: fused.Mix = .{ .x = z, .w = .{ z, z, z }, .out = .{ z, z, z }, .part = z, .h = .{ .dim = 20480, .iters = 20, .eps = 1e-6, .hc_eps = 1e-4, .alpha = 2.0 } };
    try std.testing.expect(eligible(base));
    var bad_dim = base;
    bad_dim.h.dim = 20484;
    try std.testing.expect(!eligible(bad_dim));
    var bad_x = base;
    bad_x.x = mis;
    try std.testing.expect(!eligible(bad_x));
    var bad_w = base;
    bad_w.w[0] = mis;
    try std.testing.expect(!eligible(bad_w));
}
