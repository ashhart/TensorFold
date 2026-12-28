//! Hyperconnection activation and pointwise suites in the full Metal kernel-contract runner.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const g = contract.gates;
const hc = @import("metal_hc_activation.zig");
const pointwise = @import("metal_hc_pointwise.zig");

/// Owns the HC activation and pointwise Metal kernel libraries, sources, and contract cases.
pub const Suites = struct {
    a: std.mem.Allocator,
    hc_source: []u8,
    hc_kernels: hc.Kernels,
    hc_cases: [hc.count]hc.Case,
    pointwise_source: []u8,
    pointwise_kernels: pointwise.Kernels,
    pointwise_cases: [pointwise.count]pointwise.Case,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suites {
        const s = try a.create(Suites);
        errdefer a.destroy(s);
        s.a = a;
        s.hc_source = try hc.text(a);
        errdefer a.free(s.hc_source);
        s.hc_kernels = try hc.Kernels.load(device, s.hc_source, true);
        errdefer s.hc_kernels.deinit();
        try hc.collect(a, device, queue, &s.hc_kernels, &s.hc_cases, kernels, only);
        errdefer for (&s.hc_cases) |*case| case.deinit();
        s.pointwise_source = try pointwise.text(a);
        errdefer a.free(s.pointwise_source);
        s.pointwise_kernels = try pointwise.Kernels.load(device, s.pointwise_source, true);
        errdefer s.pointwise_kernels.deinit();
        try pointwise.collect(a, device, queue, &s.pointwise_kernels, &s.pointwise_cases, kernels, only);
        return s;
    }

    pub fn destroy(s: *Suites) void {
        const a = s.a;
        for (&s.pointwise_cases) |*case| case.deinit();
        s.pointwise_kernels.deinit();
        a.free(s.pointwise_source);
        for (&s.hc_cases) |*case| case.deinit();
        s.hc_kernels.deinit();
        a.free(s.hc_source);
        a.destroy(s);
    }
};
