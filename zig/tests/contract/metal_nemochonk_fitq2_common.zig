//! Shared NemoChonk FITQ 2.0 contract pipelines and guarded scratch allocation.
const std = @import("std");
const mtl = @import("metal");
const rig = @import("rig.zig");
const nc = @import("nc_fitq2");

pub const kf = nc.kf;
pub const kex = nc.kex;
pub const Ref = nc.abi.Ref;

pub fn ref(r: rig.Ref) Ref {
    return .{ .buf = r.buf, .off = r.off };
}

pub const Shared = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    exact: kex.ExactPipelines,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library) !Shared {
        const exact = try kex.ExactPipelines.init(device, lib);
        return .{ .a = a, .device = device, .queue = queue, .exact = exact };
    }

    pub fn deinit(s: *Shared) void {
        s.exact.deinit();
    }

    pub fn hasTensor(s: *const Shared) bool {
        return s.device.tensorUnits();
    }
};

fn scr(r: *rig.Rig, len: usize) !Ref {
    return ref(try r.scratch(len));
}

/// Generous guarded working memory for the exact pipelines on small contract shapes.
pub fn exactScratch(r: *rig.Rig) !kex.ExactScratch {
    return .{
        .x_fb = try scr(r, 1 << 20),
        .xs = try scr(r, 2 << 20),
        .xi = try scr(r, 1 << 20),
        .xlo = try scr(r, 1 << 20),
        .xmid = try scr(r, 1 << 20),
        .xhi = try scr(r, 1 << 20),
        .meta = try scr(r, 1 << 20),
        .partial = try scr(r, 1 << 20),
        .tmp_gu = try scr(r, 2 << 20),
        .boff = try scr(r, 1 << 12),
        .bcnt = try scr(r, 1 << 12),
        .rids = try scr(r, 1 << 12),
        .cur = try scr(r, 1 << 12),
        .dummy = try scr(r, 1 << 12),
        .y_raw = try scr(r, 2 << 20),
        .y_i64 = try scr(r, 4 << 20),
        .peel_list = try scr(r, 4 << 20),
        .peel_rows = try scr(r, 1 << 16),
        .peel_meta = try scr(r, 1 << 16),
        .ind = try scr(r, 1 << 12),
    };
}
