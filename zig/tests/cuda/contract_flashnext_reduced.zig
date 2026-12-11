//! Registered count-zero replacements and missing-+0 controls, alongside the unchanged positive-count cases.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const check = @import("check.zig");
const Sum = @import("contract_utility.zig").Sum;
const Writeback = @import("contract_flashnext_writeback.zig").Writeback;
const WbNorm = @import("contract_flashnext_wbnorm.zig").WbNorm;
const g = core.contract.gates;

pub const Set = struct {
    sums: [4]Sum = undefined,
    writebacks: [2]Writeback = undefined,
    norms: [2]WbNorm = undefined,
    initialized: bool = false,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, batch: cuda.Module, glue: *const flash.Glue, kernels: *std.ArrayList(g.Kernel)) !void {
        const sum = try batch.function("fn_sum_slices");
        const wb = try glue.hc.function("fn_hc_writeback_slices");
        for (&self.sums, 0..) |*item, i| item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = sum, .bf16 = i % 2 == 1, .sentinel = true, .missing_zero = i >= 2 };
        for (&self.writebacks, 0..) |*item, i| item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = wb, .mode = .slices, .sentinel = true, .missing_zero = i == 1 };
        for (&self.norms, 0..) |*item, i| item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .glue = glue, .mode = .slices, .sentinel = true, .missing_zero = i == 1 };
        self.initialized = true;
        for (&self.sums) |*item| try kernels.append(gpu.gpa, item.kernel());
        for (&self.writebacks) |*item| try kernels.append(gpu.gpa, item.kernel());
        for (&self.norms) |*item| try kernels.append(gpu.gpa, item.kernel());
    }

    pub fn deinit(self: *Set) void {
        if (!self.initialized) return;
        for (&self.sums) |*item| item.deinit();
        for (&self.writebacks) |*item| item.deinit();
        for (&self.norms) |*item| item.deinit();
    }
};
