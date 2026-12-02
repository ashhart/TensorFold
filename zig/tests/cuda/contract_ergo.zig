//! Ergo's numerical and row-invariance contracts, with independent planted launch faults.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const relu = @import("contract_ergo_relu.zig");
const qk = @import("contract_ergo_qk.zig");
const g = core.contract.gates;
const router = @import("contract_ergo_router.zig");
const expert = @import("contract_ergo_expert.zig");
const residual = @import("contract_ergo_residual.zig");
const tfq = @import("contract_ergo_tfq.zig");

pub const Set = struct {
    module: ?cuda.ergo.ErgoKernels = null,
    tfq_module: ?cuda.tfq5.Kernels = null,
    routers: [2]router.Router = undefined,
    n_routers: usize = 0,
    experts: [4]expert.Expert = undefined,
    n_experts: usize = 0,
    boundaries: [3]residual.Residual = undefined,
    n_boundaries: usize = 0,
    projections: [20]tfq.Projection = undefined,
    n_projections: usize = 0,
    names: std.ArrayList([]u8) = .empty,
    gpa: std.mem.Allocator = std.heap.page_allocator,
    activation: [2]relu.Relu = undefined,
    n_activation: usize = 0,
    heads: [6]qk.Qk = undefined,
    n_heads: usize = 0,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, list: *std.ArrayList(g.Kernel)) !void {
        try self.addImages(gpu, s, list, cuda.kernels.ergo, cuda.kernels.tfq5);
    }

    pub fn addImages(self: *Set, gpu: check.Gpu, s: cuda.Stream, list: *std.ArrayList(g.Kernel), ergo_image: []const u8, tfq_image: []const u8) !void {
        self.gpa = gpu.gpa;
        var ergo_mod = try cuda.Module.load(gpu.d, ergo_image);
        self.module = cuda.ergo.ErgoKernels.fromModule(gpu.d, ergo_mod) catch |err| {
            ergo_mod.unload();
            return err;
        };
        var tfq_mod = try cuda.Module.load(gpu.d, tfq_image);
        self.tfq_module = cuda.tfq5.Kernels.fromModule(gpu.d, tfq_mod) catch |err| {
            tfq_mod.unload();
            return err;
        };
        for (&self.activation, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &self.module.?, .control = i == 1, .arena = std.heap.ArenaAllocator.init(gpu.gpa) };
            self.n_activation += 1;
            try list.append(gpu.gpa, x.kernel());
        }
        for (&self.heads, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &self.module.?, .rope = i >= 3, .bf16w = i % 3 == 1, .control = i % 3 == 2, .arena = std.heap.ArenaAllocator.init(gpu.gpa) };
            self.n_heads += 1;
            var kernel = x.kernel();
            if (x.bf16w) kernel.spec.name = if (x.rope) "ergo qk interleaved rope BF16 weights" else "ergo qk global BF16 weights";
            try list.append(gpu.gpa, kernel);
        }
        for (&self.routers, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &self.module.?, .arena = std.heap.ArenaAllocator.init(gpu.gpa), .control = i == 1 };
            self.n_routers += 1;
            try list.append(gpu.gpa, x.kernel());
        }
        for (&self.experts, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &self.module.?, .arena = std.heap.ArenaAllocator.init(gpu.gpa), .in_f32 = i != 1, .out_f32 = i == 1 or i == 2, .bf16w = i == 1, .control = i == 3 };
            self.n_experts += 1;
            var kernel = x.kernel();
            if (i == 1) kernel.spec.name = "ergo expert norm sum BF16 inputs F32 output";
            try list.append(gpu.gpa, kernel);
        }
        for (&self.boundaries, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &self.module.?, .arena = std.heap.ArenaAllocator.init(gpu.gpa), .shared = i > 0, .control = i == 2 };
            self.n_boundaries += 1;
            try list.append(gpu.gpa, x.kernel());
        }
        for (&self.projections, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &self.tfq_module.?, .arena = std.heap.ArenaAllocator.init(gpu.gpa), .down = i % 2 == 1, .control = i >= 18, .input_f32 = i >= 16, .rate = if (i < 16) @intCast(3 + i / 2) else 4 };
            self.n_projections += 1;
            var kernel = x.kernel();
            const name = try std.fmt.allocPrint(gpu.gpa, "{s} rate {d} {s} input", .{ kernel.spec.name, x.rate, if (x.input_f32) "F32" else "BF16" });
            try self.names.append(gpu.gpa, name);
            kernel.spec.name = name;
            try list.append(gpu.gpa, kernel);
        }
    }

    pub fn deinit(self: *Set) void {
        for (self.projections[0..self.n_projections]) |*x| x.deinit();
        for (self.boundaries[0..self.n_boundaries]) |*x| x.deinit();
        for (self.experts[0..self.n_experts]) |*x| x.deinit();
        for (self.routers[0..self.n_routers]) |*x| x.deinit();
        for (self.names.items) |n| self.gpa.free(n);
        self.names.deinit(self.gpa);
        if (self.tfq_module) |*m| m.unload();
        for (self.heads[0..self.n_heads]) |*x| x.deinit();
        for (self.activation[0..self.n_activation]) |*x| x.deinit();
        if (self.module) |*m| m.unload();
    }
};
