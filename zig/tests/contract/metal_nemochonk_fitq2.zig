//! Five-gate NemoChonk FITQ 2.0 contract suite: exact decode, FP16 NAX prefill, routed MoE, controls and invariance.
const std = @import("std");
const metal = @import("metal");
const contract = @import("contract");
const nc_lib = @import("nemochonk_metallib");
const common = @import("metal_nemochonk_fitq2_common.zig");
const dense = @import("metal_nemochonk_fitq2_dense.zig");
const moe = @import("metal_nemochonk_fitq2_moe.zig");
const exact_moe = @import("metal_nemochonk_fitq2_exact_moe.zig");
const controls = @import("metal_nemochonk_fitq2_controls.zig");
const invariance = @import("metal_nemochonk_fitq2_invariance.zig");

const g = contract.gates;

pub const Suite = struct {
    a: std.mem.Allocator,
    device: metal.Device,
    queue: metal.Queue,
    only: ?[]const u8,
    shared: ?common.Shared = null,
    probes: std.ArrayList(*dense.DenseProbe) = .empty,
    moe_probe: ?*moe.MoeProbe = null,

    pub fn create(a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue, .only = only };
        errdefer s.destroy();
        if (only) |needle| if (std.mem.indexOf(u8, needle, "nemochonk fitq2") == null) return s;
        const lib = try metal.Library.fromBytes(device, nc_lib.bytes);
        defer lib.deinit();
        s.shared = try common.Shared.init(a, device, queue, lib);
        errdefer {
            s.shared.?.deinit();
            s.shared = null;
        }
        for (dense.variants) |v| {
            if (!device.tensorUnits() and v.kind != .exact) continue;
            const p = try a.create(dense.DenseProbe);
            errdefer a.destroy(p);
            p.* = .{ .a = a, .shared = &s.shared.?, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v };
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        if (device.tensorUnits()) {
            const p = try a.create(moe.MoeProbe);
            errdefer a.destroy(p);
            p.* = .{ .a = a, .shared = &s.shared.?, .rig = .{ .a = a, .device = device, .queue = queue } };
            errdefer p.deinit();
            s.moe_probe = p;
            try kernels.append(a, p.kernel());
        }
        return s;
    }

    pub fn checkPost(s: *Suite, seed: u64) !usize {
        if (s.shared == null) return 0;
        _ = seed;
        var bad: usize = 0;
        bad += try exact_moe.run(s.a, &s.shared.?, s.only);
        if (s.shared.?.hasTensor()) bad += try controls.run(s.a, &s.shared.?, s.only);
        return bad;
    }

    pub fn checkInvariance(s: *Suite, seed: u64) !usize {
        if (s.shared == null) return 0;
        return invariance.run(s.a, &s.shared.?, s.only, seed);
    }

    pub fn destroy(s: *Suite) void {
        if (s.moe_probe) |p| {
            p.deinit();
            s.a.destroy(p);
            s.moe_probe = null;
        }
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        if (s.shared) |*sh| {
            sh.deinit();
            s.shared = null;
        }
        s.a.destroy(s);
    }
};
