//! The SM121 full-record Clef-2 kernels share one image and a stable case per launch and control.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const g = @import("core").contract.gates;

fn Cases(comptime T: type) type {
    return struct {
        items: [2 * std.enums.values(T.Which).len]T = undefined,
        used: usize = 0,

        fn append(self: *@This(), gpu: check.Gpu, s: cuda.Stream, module: cuda.Module, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !void {
            for (std.enums.values(T.Which)) |which| for ([_]bool{ false, true }) |control| {
                const item = &self.items[self.used];
                item.* = try T.init(gpu, s, module, which, control);
                self.used += 1;
                try list.append(a, item.kernel());
            };
        }

        fn deinit(self: *@This()) void {
            for (self.items[0..self.used]) |*item| item.deinit();
        }
    };
}

pub const Set = struct {
    gpa: std.mem.Allocator,
    module: cuda.Module,
    residual: Cases(@import("contract_clef_residual.zig").Case) = .{},
    ple: Cases(@import("contract_clef_ple.zig").Case) = .{},
    attention: Cases(@import("contract_clef_attention.zig").Case) = .{},
    delta: Cases(@import("contract_clef_delta.zig").Case) = .{},
    experts: Cases(@import("contract_clef_experts.zig").Case) = .{},
    inject: Cases(@import("contract_clef_inject.zig").Case) = .{},
    dense: Cases(@import("contract_clef_dense.zig").Case) = .{},
    mx8: Cases(@import("contract_clef_mx8.zig").Case) = .{},
    mx8_gemm: Cases(@import("contract_clef_mx8_gemm.zig").Case) = .{},
    flash: Cases(@import("contract_clef_flash.zig").Case) = .{},
    fused_delta: Cases(@import("contract_clef_delta_fused.zig").Case) = .{},
    mix_down: Cases(@import("contract_clef_mix_down.zig").Case) = .{},
    mix_up: Cases(@import("contract_clef_mix_up.zig").Case) = .{},

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const image = try @import("contract_limits.zig").image("clef_cuda");
        var module = try cuda.Module.load(gpu.d, image);
        errdefer module.unload();
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.* = .{ .gpa = gpu.gpa, .module = module };
        const start = list.items.len;
        errdefer {
            list.shrinkRetainingCapacity(start);
            set.freeCases();
        }
        try set.residual.append(gpu, s, module, a, list);
        try set.ple.append(gpu, s, module, a, list);
        try set.attention.append(gpu, s, module, a, list);
        try set.delta.append(gpu, s, module, a, list);
        try set.experts.append(gpu, s, module, a, list);
        try set.inject.append(gpu, s, module, a, list);
        try set.dense.append(gpu, s, module, a, list);
        try set.mx8.append(gpu, s, module, a, list);
        try set.mx8_gemm.append(gpu, s, module, a, list);
        try set.flash.append(gpu, s, module, a, list);
        try set.fused_delta.append(gpu, s, module, a, list);
        try set.mix_down.append(gpu, s, module, a, list);
        try set.mix_up.append(gpu, s, module, a, list);
        return set;
    }

    fn freeCases(set: *Set) void {
        set.mix_up.deinit();
        set.mix_down.deinit();
        set.fused_delta.deinit();
        set.flash.deinit();
        set.mx8_gemm.deinit();
        set.mx8.deinit();
        set.dense.deinit();
        set.inject.deinit();
        set.experts.deinit();
        set.delta.deinit();
        set.attention.deinit();
        set.ple.deinit();
        set.residual.deinit();
    }

    pub fn deinit(set: *Set) void {
        set.freeCases();
        set.module.unload();
        set.gpa.destroy(set);
    }
};
