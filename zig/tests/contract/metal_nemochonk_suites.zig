//! Grouped NemoChonk Metal contract suites (wide residual, GDP decode, and EXL3 dense/MoE).
const std = @import("std");
const mtl = @import("metal");
const g = @import("contract").gates;

pub const Suites = struct {
    wide: *@import("metal_nemochonk_wide.zig").Suite,
    gdp: *@import("metal_nemochonk_gdp.zig").Suite,
    exl3: *@import("metal_nemochonk_exl3.zig").Suite,
    fitq2: *@import("metal_nemochonk_fitq2.zig").Suite,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !Suites {
        const wide = try @import("metal_nemochonk_wide.zig").Suite.create(a, device, queue, kernels, only);
        errdefer wide.destroy();
        const gdp = try @import("metal_nemochonk_gdp.zig").Suite.create(a, device, queue, kernels, only);
        errdefer gdp.destroy();
        const exl3 = try @import("metal_nemochonk_exl3.zig").Suite.create(a, device, queue, kernels, only);
        errdefer exl3.destroy();
        const fitq2 = try @import("metal_nemochonk_fitq2.zig").Suite.create(a, device, queue, kernels, only);
        return .{ .wide = wide, .gdp = gdp, .exl3 = exl3, .fitq2 = fitq2 };
    }

    pub fn checkPost(s: *Suites, seed: u64) !usize {
        var bad = try s.wide.checkLayouts(seed);
        bad += try s.exl3.checkInvariance(seed);
        bad += try s.fitq2.checkPost(seed);
        bad += try s.fitq2.checkInvariance(seed);
        return bad;
    }

    pub fn destroy(s: *Suites) void {
        s.fitq2.destroy();
        s.exl3.destroy();
        s.gdp.destroy();
        s.wide.destroy();
    }
};
