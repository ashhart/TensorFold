//! The Vulkan backend as one module: the loader and instance, device selection, buffers, submission and dispatch.

/// The Vulkan C API's types and constants (vulkan_core.h without prototypes).
pub const c = @import("vk");
pub const runtime = @import("runtime.zig");
pub const Runtime = runtime.Runtime;
pub const Error = runtime.Error;
pub const check = runtime.check;
pub const device = @import("device.zig");
pub const Device = device.Device;
pub const Features = device.Features;
pub const memory = @import("memory.zig");
pub const Buffer = memory.Buffer;
pub const commands = @import("commands.zig");
pub const Commands = commands.Commands;
pub const barrier = commands.barrier;
pub const upload = commands.upload;
pub const download = commands.download;
pub const fill = commands.fill;
pub const zero = commands.zero;
pub const recordFill = commands.recordFill;
pub const orExit = commands.orExit;
pub const dispatch = @import("dispatch.zig");
pub const subgroup = @import("subgroup.zig");
pub const ple_path = @import("ple_path.zig");
pub const argreduce_sg = @import("argreduce_sg.zig");
pub const finite_control_sg = @import("finite_control_sg.zig");
pub const params = @import("stage1_params");
pub const tensor = @import("tensor.zig");
pub const arena = @import("arena.zig");
pub const ops = @import("ops.zig");
pub const ops_q4 = @import("ops_q4.zig");
pub const tfq6_a8 = @import("tfq6_a8.zig");
pub const qwen4_dense = @import("qwen4_dense.zig");
pub const qwen4_nvfp4 = @import("qwen4_nvfp4.zig");
pub const tile = @import("tile.zig");
pub const norm_mlp = @import("norm_mlp.zig");
pub const attention = @import("attention.zig");
pub const Attention = attention.Attention;
pub const gdn = @import("gdn.zig");
pub const Gdn = gdn.Gdn;
pub const greedy = @import("greedy.zig");
pub const Greedy = greedy.Greedy;
pub const vkprobe = @import("vkprobe.zig");

test {
    const std = @import("std");
    inline for (.{ runtime, Runtime, device, Device, memory, Buffer, commands, Commands, dispatch, dispatch.Pipeline, params, tensor, tensor.View, arena, ops, ops_q4, tile, norm_mlp, norm_mlp.NormMlp, attention, Attention, gdn, Gdn, greedy, Greedy }) |T|
        std.testing.refAllDecls(T);
    std.testing.refAllDecls(tfq6_a8.Ops);
    std.testing.refAllDecls(qwen4_dense.Projection);
    _ = qwen4_dense;
    std.testing.refAllDecls(qwen4_nvfp4.Experts);
    _ = qwen4_nvfp4;
    _ = qwen4_nvfp4.abi;
    _ = @import("tfq6_abi.zig");
    _ = @import("hazard.zig");
    _ = @import("commands_test.zig");
    _ = @import("dispatch_cache.zig");
    _ = @import("subgroup.zig");
    _ = @import("ple_path.zig");
    _ = @import("argreduce_sg.zig");
    _ = @import("finite_control_sg.zig");
    _ = vkprobe;
}
