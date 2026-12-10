//! GLM-5.3's single-Mac Metal kernels in tf-kernel-contract: DFlash2 tap capture everywhere, M5 NAX on tensor units.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const g = contract.gates;
const tap = @import("metal_glm_dsa_tap.zig");
const dense = @import("metal_glm_dsa_dense.zig");
const exl3 = @import("metal_glm_dsa_exl3.zig");
const mla = @import("metal_glm_dsa_mla.zig");

pub const Suite = struct {
    a: std.mem.Allocator,
    taps: std.ArrayList(*tap.Tap) = .empty,
    dense: std.ArrayList(*dense.Probe) = .empty,
    exl3: std.ArrayList(*exl3.Probe) = .empty,
    mla: std.ArrayList(*mla.Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        try s.add(tap.Tap, &s.taps, &tap.list, device, queue, kernels, only);
        var m5 = false;
        inline for (.{ &dense.list, &exl3.list, &mla.list }) |entries| for (entries) |entry| {
            if (wanted(only, entry.name)) m5 = true;
        };
        if (!m5 or !@import("metal_support.zig").tensor(device.tensorUnits(), "metal glm dsa m5 kernels")) return s;
        try s.add(dense.Probe, &s.dense, &dense.list, device, queue, kernels, only);
        try s.add(exl3.Probe, &s.exl3, &exl3.list, device, queue, kernels, only);
        try s.add(mla.Probe, &s.mla, &mla.list, device, queue, kernels, only);
        return s;
    }

    fn wanted(only: ?[]const u8, name: []const u8) bool {
        const text = only orelse return true;
        return std.mem.indexOf(u8, name, text) != null;
    }

    fn add(s: *Suite, comptime P: type, probes: *std.ArrayList(*P), entries: anytype, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
        for (entries) |entry| {
            if (!wanted(only, entry.name)) continue;
            const p = try s.a.create(P);
            errdefer s.a.destroy(p);
            p.* = try P.init(s.a, device, queue, entry.control);
            errdefer p.deinit();
            try contract.register(s.a, probes, kernels, p, p.kernel(entry.name));
        }
    }

    fn drop(s: *Suite, comptime P: type, probes: *std.ArrayList(*P)) void {
        for (probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        probes.deinit(s.a);
    }

    pub fn destroy(s: *Suite) void {
        s.drop(tap.Tap, &s.taps);
        s.drop(dense.Probe, &s.dense);
        s.drop(exl3.Probe, &s.exl3);
        s.drop(mla.Probe, &s.mla);
        s.a.destroy(s);
    }
};
