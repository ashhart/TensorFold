//! Ling's MLA extras, sparse attention, TFQ6 kernels and drafter, collected for the contract's runner.
const std = @import("std");
const mtl = @import("metal");
const g = @import("contract").gates;
const mla = @import("metal_ling_mla.zig");
const sparse = @import("metal_ling_sparse.zig");
const tfq6 = @import("metal_ling_tfq6.zig");
const experts = @import("metal_ling_tfq6_experts.zig");
const dspark = @import("metal_ling_dspark.zig");

pub const Suites = struct {
    mla: mla.Suite,
    sparse: sparse.Suite,
    tfq6: tfq6.Suite,
    experts: experts.Suite,
    dspark: dspark.Suite,

    pub fn of(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue) Suites {
        return .{
            .mla = .{ .a = a, .device = device, .queue = queue },
            .sparse = .{ .a = a, .device = device, .queue = queue },
            .tfq6 = .{ .a = a, .device = device, .queue = queue },
            .experts = .{ .a = a, .device = device, .queue = queue },
            .dspark = .{ .a = a, .device = device, .queue = queue },
        };
    }

    pub fn collect(s: *Suites, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
        try s.mla.collect(kernels, only);
        try s.sparse.collect(kernels, only);
        try s.tfq6.collect(kernels, only);
        try s.experts.collect(kernels, only);
        try s.dspark.collect(kernels, only);
    }

    pub fn deinit(s: *Suites) void {
        s.dspark.deinit();
        s.experts.deinit();
        s.tfq6.deinit();
        s.sparse.deinit();
        s.mla.deinit();
    }
};
