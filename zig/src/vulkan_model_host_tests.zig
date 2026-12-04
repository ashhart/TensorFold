const std = @import("std");
const weights = @import("families/qwen3_5/backend/vulkan/weights.zig");
const state = @import("families/qwen3_5/backend/vulkan/state.zig");

test {
    std.testing.refAllDecls(@import("families/qwen4/vulkan_storage.zig").Backend);
    _ = @import("families/qwen4/vulkan_project.zig");
    std.testing.refAllDecls(@import("families/qwen4/vulkan_hc.zig").Kernels);
    std.testing.refAllDecls(@import("families/qwen4/vulkan_ple.zig").Kernels);
    std.testing.refAllDecls(@import("families/qwen4/vulkan_gdn.zig").Kernels);
    std.testing.refAllDecls(@import("families/qwen4/vulkan_qsa.zig").Kernels);
    const gpu = @import("families/qwen4/vulkan_gpu.zig").Gpu;
    std.testing.refAllDecls(gpu);
    std.testing.refAllDecls(gpu.Loader);
    std.testing.refAllDecls(Qwen4CompileBodies);

    std.testing.refAllDecls(@import("families/qwen4/vulkan_experts.zig").Experts);
    const tfp6 = @import("families/qwen4/vulkan_tfp6.zig");
    std.testing.refAllDecls(tfp6.Provider);
    std.testing.refAllDecls(weights);
    std.testing.refAllDecls(weights.Model);
    std.testing.refAllDecls(state);
    std.testing.refAllDecls(state.State);
}

const Gpu = @import("families/qwen4/vulkan_gpu.zig").Gpu;
const Qwen4CompileBodies = struct {
    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, storage: *Gpu.Storage, options: @import("families/qwen4/native_admission.zig").Options, p: *@import("families/qwen4/config.zig").Problem, loader: Gpu.Loader) !*Gpu.Engine {
        return Gpu.Engine.open(a, io, dir, storage, options, p, loader);
    }

    pub fn forward(engine: *Gpu.Engine, segment: Gpu.Engine.Segment, problem: *@import("families/qwen4/config.zig").Problem) !void {
        try engine.forward(&.{segment}, Gpu.Engine.NoDraw{}, problem);
    }
};
