//! Qwen4-35B-A3B Flash Next Metal kernels at 35B geometry under gates 1-4 with planted controls.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const P = @import("metal_flashnext_35b_probe.zig");
const embed = @import("metal_flashnext_35b_embed.zig");
const hc = @import("metal_flashnext_35b_hc.zig");
const hcproj = @import("metal_flashnext_35b_hcproj.zig");
const gdn = @import("metal_flashnext_35b_gdn.zig");
const gdnpf = @import("metal_flashnext_35b_gdnpf.zig");
const attn = @import("metal_flashnext_35b_attn.zig");
const parts = @import("metal_flashnext_35b_parts.zig");
const moe = @import("metal_flashnext_35b_moe.zig");
const route = @import("metal_flashnext_35b_route.zig");
const pfrows = @import("metal_flashnext_35b_pfrows.zig");
const nax = @import("metal_flashnext_35b_nax.zig");
const g = contract.gates;

pub const Suite = struct {
    inner: P.Suite,
    nax: nax.Suite,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .inner = .{ .a = a, .device = device, .queue = queue, .kernels = kernels }, .nax = .{ .a = a, .device = device, .queue = queue, .kernels = kernels } };
        errdefer s.destroy();
        try s.inner.add(embed.Lookup(.embed), only);
        try s.inner.add(embed.Lookup(.ple), only);
        try s.inner.add(embed.PleGate, only);
        try s.inner.add(embed.PleConv, only);
        try s.inner.add(hc.Norm(.none), only);
        try s.inner.add(hc.Norm(.plain), only);
        try s.inner.add(hc.Norm(.grouped), only);
        try s.inner.add(hcproj.Down(.row), only);
        try s.inner.add(hcproj.Down(.mma), only);
        try s.inner.add(hcproj.Up(.row), only);
        try s.inner.add(hcproj.Up(.mma34), only);
        try s.inner.add(hcproj.Up(.mma516), only);
        try s.inner.add(gdn.Step(.step), only);
        try s.inner.add(gdn.Step(.fz), only);
        try s.inner.add(gdnpf.Pre, only);
        try s.inner.add(gdnpf.Recurrence(.rows32), only);
        try s.inner.add(gdnpf.Recurrence(.rows4), only);
        try s.inner.add(gdnpf.Recurrence(.rows8), only);
        try s.inner.add(gdnpf.Post, only);
        try s.inner.add(attn.Prep(.yarn), only);
        try s.inner.add(attn.Prep(.plain), only);
        try s.inner.add(parts.Parts, only);
        try s.inner.add(attn.Merge, only);
        try s.inner.add(attn.KvWrite, only);
        try s.inner.add(attn.BcastAdd, only);
        try s.inner.add(moe.Router(.decode), only);
        try s.inner.add(moe.GateUp(.act), only);
        try s.inner.add(moe.GateUp(.pick), only);
        try s.inner.add(moe.GateUp(.wts), only);
        try s.inner.add(moe.DownY, only);
        try s.inner.add(moe.Router(.prompt), only);
        try s.inner.add(route.Route(.pick), only);
        try s.inner.add(route.Route(.wts), only);
        try s.inner.add(route.Route(.cnt), only);
        try s.inner.add(route.Offsets, only);
        try s.inner.add(pfrows.Gather, only);
        try s.inner.add(pfrows.Scatter, only);
        try s.inner.add(pfrows.HcNormed, only);
        try s.inner.add(pfrows.HcAct, only);
        try s.inner.add(pfrows.HcMix, only);
        try s.nax.collect(only);
        return s;
    }

    pub fn destroy(s: *Suite) void {
        const a = s.inner.a;
        s.nax.deinit();
        s.inner.deinit();
        a.destroy(s);
    }
};
