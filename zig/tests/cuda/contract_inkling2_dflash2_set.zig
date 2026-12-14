//! Keep the Inkling2 DFlash2 probes and their kernels alive through the CUDA contract gates.
const std = @import("std");
const cuda = @import("cuda");
const ink = @import("inkling2");
const check = @import("check.zig");
const probes = @import("contract_inkling2_dflash2.zig");
const g = @import("core").contract.gates;

pub const Set = struct {
    kernels: ink.cuda_dflash2_ops.Kernels,
    items: [probes.entries.len]probes.Probe,

    pub fn init(self: *Set, gpu: check.Gpu, s: cuda.Stream, controls: *cuda.Module, list: *std.ArrayList(g.Kernel)) !void {
        self.kernels = try ink.cuda_dflash2_ops.Kernels.load(gpu.d);
        for (&self.items, probes.entries) |*probe, entry| probe.* = .{
            .a = gpu.gpa,
            .arena = .init(gpu.gpa),
            .rig = .{ .gpu = gpu, .s = s },
            .kernels = &self.kernels,
            .controls = controls,
            .entry = entry,
        };
        errdefer self.deinit();
        for (&self.items) |*probe| try list.append(gpu.gpa, probe.kernel());
    }

    pub fn deinit(self: *Set) void {
        for (&self.items) |*probe| probe.deinit();
        self.kernels.unload();
    }
};
